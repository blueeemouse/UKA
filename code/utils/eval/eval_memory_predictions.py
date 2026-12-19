#!/usr/bin/env python
"""Evaluate memory benchmark predictions with unified EM/F1 metrics.

Supports optional LLM-based answer simplification (--simplify) before scoring
with ``utils.metrics.em_f1.best_score``. LLM-as-judge evaluation lives in
``utils/eval/eval_llm_judge.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from utils.metrics.answer_simplify import AnswerSimplifier
from utils.metrics.em_f1 import best_score


BENCHMARK_CONFIGS = {
    "locomo": {
        "display_name": "LOCOMO",
        "categories": {"1", "2", "3", "4"},
    },
    "longmemeval": {
        "display_name": "LongMemEval",
        "categories": {
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
        },
    },
    "mab_lme": {
        "display_name": "MemoryAgentBench LongMemEval-S",
        "categories": {"longmemeval_s"},
    },
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _git_info(path: Path) -> dict[str, Any]:
    def git(args: list[str]) -> str:
        return subprocess.check_output(
            ["git", "-C", str(path), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        status = git(["status", "--short"])
        return {
            "path": str(path),
            "branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "commit": git(["rev-parse", "HEAD"]),
            "dirty": bool(status),
            "status_short": status,
        }
    except Exception as exc:
        return {"path": str(path), "error": repr(exc)}


def _invocation() -> dict[str, Any]:
    return {
        "command": " ".join([sys.executable, *sys.argv]),
        "argv": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "python_executable": sys.executable,
    }


def _run_id_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".jsonl"):
        return name[:-6]
    return path.stem


def _average_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        for key, value in item.items():
            totals[key] += float(value)
            counts[key] += 1
    return {key: totals[key] / counts[key] for key in sorted(totals)}


def _aggregate(records: list[dict[str, Any]], *, simplified: bool = False) -> dict[str, Any]:
    metric_key = "metrics_simplified" if simplified else "metrics"
    lexical_items = []
    for record in records:
        metrics = record.get(metric_key)
        if not metrics:
            continue
        lex = metrics.get("lexical", {})
        if lex:
            lexical_items.append({key: float(value) for key, value in lex.items()})
    return {
        "n": len(records),
        "lexical": _average_dicts(lexical_items),
    }


def _build_statistics(records: list[dict[str, Any]], *, has_simplified: bool = False) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[str(record["category"])].append(record)
        by_sample[str(record["sample_id"])].append(record)

    def _sample_stats(sample_records: list[dict[str, Any]]) -> dict[str, Any]:
        sample_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sample_records:
            sample_by_category[str(r["category"])].append(r)
        result: dict[str, Any] = {
            "total_questions": len(sample_records),
            "overall": _aggregate(sample_records),
            "categories": {
                cat: _aggregate(cat_records)
                for cat, cat_records in sorted(sample_by_category.items())
            },
        }
        if has_simplified:
            result["overall_simplified"] = _aggregate(sample_records, simplified=True)
            result["categories_simplified"] = {
                cat: _aggregate(cat_records, simplified=True)
                for cat, cat_records in sorted(sample_by_category.items())
            }
        return result

    sample_statistics = {
        sid: _sample_stats(s_records)
        for sid, s_records in sorted(by_sample.items())
    }

    overall: dict[str, Any] = {
        "summary": {
            "total_samples": len(by_sample),
            "total_questions": len(records),
            "category_totals": {
                cat: len(cat_records)
                for cat, cat_records in sorted(by_category.items())
            },
        },
        "overall": _aggregate(records),
        "categories": {
            cat: _aggregate(cat_records)
            for cat, cat_records in sorted(by_category.items())
        },
        "samples": sample_statistics,
    }
    if has_simplified:
        overall["overall_simplified"] = _aggregate(records, simplified=True)
        overall["categories_simplified"] = {
            cat: _aggregate(cat_records, simplified=True)
            for cat, cat_records in sorted(by_category.items())
        }
    return overall


def _write_markdown(path: Path, run_id: str, statistics: dict[str, Any], *, has_simplified: bool = False) -> None:
    lines = [
        f"# Memory Evaluation: {run_id}",
        "",
        "## Summary",
        f"- Total samples: {statistics['summary']['total_samples']}",
        f"- Total questions: {statistics['summary']['total_questions']}",
        "",
        "## Overall",
    ]

    def _fmt_lexical(label: str, metrics_dict: dict[str, Any]) -> None:
        metrics = metrics_dict.get("lexical", {})
        if metrics:
            lines.append(f"- {label}lexical: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    _fmt_lexical("", statistics.get("overall", {}))
    if has_simplified:
        _fmt_lexical("simplified_", statistics.get("overall_simplified", {}))

    lines.extend(["", "## By Category"])
    for category, category_stats in statistics["categories"].items():
        lines.append(f"- Category {category}: n={category_stats['n']}")
        _fmt_lexical("  ", category_stats)
        if has_simplified:
            _fmt_lexical("  simplified_", statistics.get("categories_simplified", {}).get(category, {}))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_categories(raw: str | None, benchmark: str) -> set[str] | None:
    if raw is None:
        return set(BENCHMARK_CONFIGS[benchmark]["categories"])
    if raw.strip().lower() in {"all", "none", ""}:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARK_CONFIGS), default="locomo")
    parser.add_argument("--predictions", required=True, help="Prediction JSONL path.")
    parser.add_argument(
        "--output-dir",
        default="./results",
        help="Result root containing reports/.",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Comma-separated categories to evaluate, or 'all'. Defaults are benchmark-specific.",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        default=False,
        help="Run LLM answer simplification before computing EM/F1.",
    )
    parser.add_argument(
        "--simplify-base-url",
        default="http://localhost:8001/v1",
        help="Base URL for the simplification LLM endpoint (used with --simplify).",
    )
    parser.add_argument(
        "--simplify-model",
        default="./models/Qwen2.5-7B-Instruct",
        help="Model name for answer simplification.",
    )
    return parser.parse_args()


def _score_em_f1(prediction: str, gold_answers: list[str]) -> dict[str, float]:
    em, f1 = best_score(prediction, gold_answers)
    return {"exact_match": float(em), "f1": float(f1)}


def main() -> int:
    args = _parse_args()
    predictions_path = Path(args.predictions)
    output_dir = Path(args.output_dir)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    include_categories = _parse_categories(args.categories, args.benchmark)
    run_id = _run_id_from_path(predictions_path)
    predictions = _read_jsonl(predictions_path)

    simplifier: AnswerSimplifier | None = None
    if args.simplify:
        simplifier = AnswerSimplifier(
            base_url=args.simplify_base_url,
            model=args.simplify_model,
        )

    records = []
    for prediction in tqdm(predictions, desc=f"Evaluating {run_id}"):
        category = str(prediction.get("category"))
        if include_categories is not None and category not in include_categories:
            continue
        gold_answers = [str(answer) for answer in prediction.get("gold_answers", []) if str(answer).strip()]
        if not gold_answers:
            continue

        pred_text = str(prediction.get("prediction") or "")
        raw_lexical = _score_em_f1(pred_text, gold_answers)

        simple_lexical: dict[str, float] | None = None
        pred_simple = ""
        simplify_status = ""
        if simplifier is not None:
            pred_simple, simplify_status = simplifier.simplify_with_status(
                str(prediction.get("question") or ""),
                pred_text,
            )
            simple_lexical = _score_em_f1(pred_simple, gold_answers)

        record: dict[str, Any] = {
            "sample_id": prediction.get("sample_id"),
            "qid": prediction.get("qid"),
            "question": prediction.get("question"),
            "category": int(category) if category.isdigit() else category,
            "prediction": pred_text,
            "prediction_simplified": pred_simple,
            "gold_answers": gold_answers,
            "metrics": {"lexical": raw_lexical},
        }
        if simple_lexical is not None:
            record["simplification_status"] = simplify_status
            record["metrics_simplified"] = {"lexical": simple_lexical}
        records.append(record)

    statistics = _build_statistics(records, has_simplified=simplifier is not None)
    payload = {
        "run_id": run_id,
        "benchmark": args.benchmark,
        "predictions": str(predictions_path),
        "simplification": {
            "enabled": simplifier is not None,
            "base_url": args.simplify_base_url if simplifier is not None else None,
            "model": args.simplify_model if simplifier is not None else None,
            "status_counts": {
                status: sum(record.get("simplification_status") == status for record in records)
                for status in ("simplified", "fallback_error", "fallback_empty", "original_empty")
            } if simplifier is not None else {},
        },
        "include_categories": sorted(include_categories) if include_categories is not None else None,
        "eval": {
            "invocation": _invocation(),
            "metrics": {
                "em_f1_protocol": "utils.metrics.em_f1.best_score; per-metric maximum over references",
                "lexical": ["exact_match", "f1"],
                "llm_judge": None,
            },
            "git": {
                "root": _git_info(Path(__file__).resolve().parents[2]),
            },
        },
        "records": records,
        "statistics": statistics,
    }

    json_path = reports_dir / f"{run_id}.memory_eval.json"
    md_path = reports_dir / f"{run_id}.memory_eval.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown(md_path, run_id, statistics, has_simplified=simplifier is not None)

    print(f"Saved detailed memory eval to {json_path}")
    print(f"Saved memory eval summary to {md_path}")
    print(json.dumps(statistics["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
