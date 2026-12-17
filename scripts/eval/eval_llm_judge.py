#!/usr/bin/env python3
"""Run the unified post-hoc LLM judge on prediction files.

The command reads prediction JSONL and writes per-item scores and a summary.
All supported benchmarks use the unified 1–5 answer-quality rubric.

"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


BENCHMARKS = {
    name: {"evaluator": "unified_llm_score_v1", "kind": "unified_llm_score",
           "categories": {"1", "2", "3", "4"} if name == "locomo" else None}
    for name in ("locomo", "mab_lme", "hotpotqa", "twowikimultihopqa",
                 "nq_rear", "msrs_story", "graphrag_bench_medical", "graphrag_bench_novel")
}


def benchmark_config(benchmark: str, protocol: str | None = None) -> dict[str, Any]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    if protocol not in (None, "unified_llm_score"):
        raise ValueError(f"Only unified_llm_score is supported, got {protocol!r}")
    return {**BENCHMARKS[benchmark], "judge_protocol": "unified_llm_score"}


UNIFIED_LLM_SCORE_PROMPT = """You are evaluating the quality of a generated answer against a question and reference answer(s).

Assess the answer using the following four considerations:
1. Factual correctness: are the claims that answer the question supported by the reference answer(s)?
2. Coverage: does the answer include the essential facts needed to answer the question?
3. Contradiction: does it contain a material claim that conflicts with the reference answer(s)?
4. Unsupported additions: does it add extra claims that materially change or undermine the answer?

Do not judge lexical overlap. Accept paraphrases, aliases, different wording, and a concise answer when it contains the required information. Do not penalize harmless non-contradictory wording or extra explanation. Do not use outside knowledge to repair a missing or incorrect answer.

Reference handling:
- If the references are marked as alternative candidates, compare the answer with the best matching complete candidate; do not require it to match all alternatives.
- If the references are marked as complementary, use them collectively as the reference summary and judge coverage of the important content without requiring every wording detail.

Score exactly as follows:
5 = Fully correct and complete for the question; no material contradiction or unsupported claim. Concise is acceptable.
4 = Core answer is correct and almost complete; only a minor omission, imprecision, or harmless issue.
3 = Partially correct, but has a substantial omission, mixed correctness, or limited unsupported content.
2 = Some relevant overlap, but mostly incorrect, substantially incomplete, or contains a major error.
1 = Incorrect, irrelevant, empty, refuses an answer that is available, or materially contradicts the reference.

Return JSON only with exactly these keys:
{{"score": 1, "reason": "one short explanation"}}

Question:
{question}

Reference mode: {reference_mode}
Reference answer(s):
{references}

Generated answer:
{prediction}
"""

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(value)
    return rows


def _cache_key(
    index: int,
    row: dict[str, Any],
    *,
    benchmark: str,
    protocol: str | None,
    model: str,
) -> str:
    payload = {
        "index": index,
        "benchmark": benchmark,
        "protocol": protocol,
        # Include the evaluator/prompt revision so --resume cannot reuse
        # results produced with an older judge prompt under the same protocol
        # name.
        "evaluator": benchmark_config(benchmark, protocol)["evaluator"],
        "model": model,
        "question": row.get("question"),
        "gold_answers": row.get("gold_answers", row.get("gold_answer")),
        "prediction": row.get("prediction"),
        "sample_id": row.get("sample_id"),
        "qid": row.get("qid"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_cached_results(
    path: Path,
    rows: list[tuple[int, dict[str, Any]]],
    *,
    benchmark: str,
    protocol: str | None,
    model: str,
) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    cached: dict[int, dict[str, Any]] = {}
    for result in _read_jsonl(path):
        index = result.get("index")
        if not isinstance(index, int):
            continue
        if not isinstance(result.get("judge", {}).get("score"), (int, float)):
            continue
        expected = next((row for row_index, row in rows if row_index == index), None)
        if expected is None:
            continue
        if result.get("cache_key") != _cache_key(
            index, expected, benchmark=benchmark, protocol=protocol, model=model
        ):
            continue
        cached[index] = result
    return cached


def _request_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("LLM_JUDGE_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Judge endpoint returned a non-object JSON response")
    return value


def _chat_completion(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
    retries: int,
    max_tokens: int,
    json_mode: bool = False,
    logprobs: bool = False,
    top_logprobs: int | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            response = _request_json(url, payload, timeout)
            choices = response.get("choices") or []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            content = str((choice.get("message") or {}).get("content", ""))
            if not content.strip():
                raise ValueError("Judge endpoint returned empty content")
            return content, response.get("usage") or {}, choice, None
        except Exception as exc:
            last_error = repr(exc)
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    return "", {}, {}, last_error


def _chat_text(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
    retries: int,
    max_tokens: int,
    json_mode: bool = False,
) -> tuple[str, dict[str, Any], str | None]:
    content, usage, _, error = _chat_completion(
        url=url,
        model=model,
        messages=messages,
        timeout=timeout,
        retries=retries,
        max_tokens=max_tokens,
        json_mode=json_mode,
    )
    return content, usage, error




def _json_candidates(text: str) -> list[Any]:
    values: list[Any] = []
    stripped = text.strip()
    decoder = json.JSONDecoder()
    try:
        values.append(json.loads(stripped))
    except json.JSONDecodeError:
        pass
    # Also accept JSON wrapped in markdown fences or explanatory text. Using
    # raw_decode rather than a non-greedy regex preserves nested objects such as
    # the official GraphRAG TP/FP/FN response.
    for index, char in enumerate(stripped):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        values.append(value)
    return values




def _parse_unified_score(text: str) -> dict[str, Any]:
    """Parse the fixed 1-5 answer-quality score.

    The preferred contract is JSON, but the fallback accepts a lone score from
    local instruct models that ignore the JSON-only instruction.
    """
    for value in reversed(_json_candidates(text)):
        if not isinstance(value, dict):
            continue
        raw_score = value.get("score", value.get("rating"))
        try:
            score = int(raw_score)
        except (TypeError, ValueError):
            continue
        if score in {1, 2, 3, 4, 5}:
            return {
                "score": (score - 1) / 4.0,
                "raw_score_1_5": score,
                "score_percent": (score - 1) * 25.0,
                "label": "SCORE",
                "metric": "unified_llm_score",
                "reason": str(value.get("reason", value.get("explanation", ""))),
            }

    # Prefer a standalone digit, avoiding digits embedded in dates or prose.
    matches = re.findall(r"(?<!\d)([1-5])(?!\d)", text)
    if matches:
        score = int(matches[-1])
        return {
            "score": (score - 1) / 4.0,
            "raw_score_1_5": score,
            "score_percent": (score - 1) * 25.0,
            "label": "SCORE",
            "metric": "unified_llm_score",
            "reason": text.strip(),
        }
    return {
        "score": None,
        "raw_score_1_5": None,
        "score_percent": None,
        "label": "INVALID",
        "metric": "unified_llm_score",
        "reason": text.strip(),
    }


def _reference_answers(row: dict[str, Any]) -> list[str]:
    value = row.get("gold_answers", row.get("gold_answer", []))
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)] if value else []


def _question(row: dict[str, Any]) -> str:
    return str(row.get("question") or "")


def _prediction(row: dict[str, Any]) -> str:
    return str(row.get("prediction") or "")


def _base_result(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "index": index,
        "sample_id": row.get("sample_id"),
        "qid": row.get("qid"),
        "prediction_id": row.get("prediction_id"),
        "artifact_id": row.get("artifact_id"),
        "category": row.get("category", row.get("type")),
        "question": row.get("question"),
        "gold_answers": row.get("gold_answers", row.get("gold_answer")),
        "prediction": row.get("prediction"),
    }




















def _unified_reference_mode(benchmark: str) -> str:
    # MSRS references are jointly supplied human summaries of the same story.
    # The unified judge treats them as collective evidence of salient content;
    # other QA/memory benchmarks use alternative acceptable answers.
    return "complementary" if benchmark == "msrs_story" else "alternative candidates"


def _unified_prompt(benchmark: str, row: dict[str, Any]) -> list[dict[str, str]]:
    references = _reference_answers(row)
    reference_text = json.dumps(references, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": "You are a careful and consistent benchmark evaluator."},
        {
            "role": "user",
            "content": UNIFIED_LLM_SCORE_PROMPT.format(
                question=_question(row),
                reference_mode=_unified_reference_mode(benchmark),
                references=reference_text,
                prediction=_prediction(row),
            ),
        },
    ]












def _judge_one(
    index: int, row: dict[str, Any], *, benchmark: str, url: str, model: str,
    timeout: float, retries: int, max_tokens: int,
    protocol: str | None = None,
) -> dict[str, Any]:
    result = _base_result(row, index)
    config = benchmark_config(benchmark, protocol)
    result.update({"evaluator": config["evaluator"], "prompt_version": config["evaluator"],
                   "judge_protocol": config["judge_protocol"],
                   "cache_key": _cache_key(index, row, benchmark=benchmark,
                                           protocol=config["judge_protocol"], model=model),
                   "error": None})
    try:
        text, usage, error = _chat_text(
            url=url, model=model, messages=_unified_prompt(benchmark, row),
            timeout=timeout, retries=retries, max_tokens=min(max_tokens, 128), json_mode=True,
        )
        if error:
            raise RuntimeError(error)
        result.update({"judge": _parse_unified_score(text), "raw_response": text, "usage": usage})
    except Exception as exc:
        result.update({"judge": {"score": None, "label": "ERROR"}, "raw_response": "",
                       "usage": None, "error": repr(exc)})
    return result


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8009/v1")
    parser.add_argument("--model", default="/raid5/zhiyangli/model/Qwen2.5-32B-Instruct")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--categories", default=None)
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid scored rows already present in --output.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        config = benchmark_config(args.benchmark)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    rows = _read_jsonl(args.predictions)
    categories = (
        {item.strip() for item in args.categories.split(",") if item.strip()}
        if args.categories is not None else config["categories"]
    )
    protocol_rows = (
        [row for row in rows if str(row.get("category", row.get("type"))) in categories]
        if categories is not None else rows
    )
    eligible = [
        row for row in protocol_rows
        if args.include_errors or (not row.get("error") and _prediction(row).strip())
    ]
    if args.limit is not None:
        eligible = eligible[:args.limit]
    if not eligible:
        raise SystemExit("No eligible prediction rows found")

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    indexed_rows = list(enumerate(eligible))
    cached = (
        _load_cached_results(
            args.output,
            indexed_rows,
            benchmark=args.benchmark,
            protocol=config["judge_protocol"],
            model=args.model,
        )
        if args.resume
        else {}
    )
    judge_items = [item for item in indexed_rows if item[0] not in cached]
    results: list[dict[str, Any]] = list(cached.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(
            _judge_one, index, row, benchmark=args.benchmark, url=endpoint,
            model=args.model, timeout=args.timeout, retries=args.retries,
            max_tokens=args.max_tokens,
            protocol=config["judge_protocol"],
        ) for index, row in judge_items]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            results.append(future.result())
            if done % 20 == 0 or done == len(futures):
                print(
                    f"judged {done}/{len(futures)} "
                    f"(reused {len(cached)})",
                    flush=True,
                )
    results.sort(key=lambda item: item["index"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    scores = [
        float(result["judge"]["score"])
        for result in results
        if isinstance(result.get("judge", {}).get("score"), (int, float))
        and math.isfinite(float(result["judge"]["score"]))
    ]
    raw_scores = [
        float(result["judge"]["raw_score_1_5"])
        for result in results
        if isinstance(result.get("judge", {}).get("raw_score_1_5"), (int, float))
        and math.isfinite(float(result["judge"]["raw_score_1_5"]))
    ]
    labels = Counter(result.get("judge", {}).get("label", "ERROR") for result in results)
    by_category: dict[str, list[float]] = defaultdict(list)
    for result in results:
        score = result.get("judge", {}).get("score")
        if isinstance(score, (int, float)) and math.isfinite(float(score)):
            by_category[str(result.get("judge_category", result.get("category")))].append(float(score))

    summary = {
        "benchmark": args.benchmark,
        "evaluator": config["evaluator"],
        "prompt_version": config["evaluator"],
        "judge_protocol": config["judge_protocol"],
        "predictions": str(args.predictions),
        "model": args.model,
        "endpoint": endpoint,
        "n_input": len(rows), "n_protocol": len(protocol_rows),
        "n_eligible": len(eligible), "n_scored": len(scores),
        "n_reused": len(cached),
        "n_errors": len(results) - len(scores),
        "score": _mean(scores),
        "score_percent": 100 * _mean(scores) if scores else None,
        "raw_score_1_5": _mean(raw_scores) if raw_scores else None,
        "labels": dict(labels),
        "by_category": {
            key: {"n": len(values), "score": _mean(values), "score_percent": 100 * _mean(values)}
            for key, values in sorted(by_category.items())
        },
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
