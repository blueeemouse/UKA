#!/usr/bin/env python3
"""Re-score registered 7B MSRS-Story predictions against every gold answer.

EM/F1 use the main-branch QA scorer. ROUGE-L follows the main-branch
long-form token/LCS implementation, with each metric maximized independently
over all acceptable gold answers.
"""
from __future__ import annotations

import os

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path
from statistics import mean

DEFAULT_ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
MAIN_METRICS = Path(__file__).resolve().parents[1] / "src/ragbench/metrics/em_f1.py"
REGISTRY = "msrs_story_7b_artifacts.md"
LINK = re.compile(r"\[([^]]+)\]\(([^)]+)\)")
METHODS = {
    "Naive RAG": "naive_rag", "SubQuery RAG": "subquery_rag",
    "Rerank RAG": "rerank_rag", "GraphRAG": "graphrag",
    "RAPTOR": "raptor", "InstructRAG-ICL": "instructrag",
    "RAT": "rat", "Adaptive-RAG": "adaptive_rag",
    "ReasonRAG": "reasonrag", "DRAG": "drag",
    "Search-R1": "search_r1", "StepSearch": "stepsearch",
    "Mem0": "mem0", "Mem0_g": "mem0_g", "MemGPT": "memgpt",
    "MemoChat": "memochat", "Zep": "zep", "MemoryBank": "memorybank",
    "MemoryOS": "memoryos", "A-Mem": "a_mem", "MAGMA": "magma",
    "Memory-R2": "memory_r2",
}


def qa_best_score_path():
    spec = importlib.util.spec_from_file_location("main_em_f1", MAIN_METRICS)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module.best_score


def metric_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(prediction: str, gold: str) -> float:
    pred, ref = metric_tokens(prediction), metric_tokens(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = lcs_len(pred, ref)
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def resolve(root: Path, href: str) -> Path:
    path = Path(href)
    return path if path.is_absolute() else root / path


def parse_registry(root: Path) -> dict[str, Path]:
    registry = (root / REGISTRY).read_text(encoding="utf-8")
    result: dict[str, Path] = {}
    for line in registry.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells:
            continue
        label = cells[0].split("~", 1)[0].strip()
        if label not in METHODS:
            continue
        links = {name.strip().lower(): href for name, href in LINK.findall(line)}
        href = links.get("prediction")
        if href:
            result[METHODS[label]] = resolve(root, href)
    # These two 7B main-table rows are recorded in separate sections.
    result["magma"] = root / "predictions/magma_docqa__msrs_story__qwen25-7b-instruct__async-causal-20261030.jsonl"
    for line in registry.splitlines():
        if "memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxfix20261024-8009.jsonl" in line:
            href = LINK.findall(line)[0][1]
            result["memory_r2"] = resolve(root, href)
            break
    return result


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_file(method: str, path: Path, best_score) -> dict:
    rows = read_jsonl(path)
    details = []
    for index, row in enumerate(rows):
        prediction = str(row.get("prediction") or "")
        golds = row.get("gold_answers") or [""]
        golds = [str(g) for g in golds]
        em, f1 = best_score(prediction, golds)
        rouge = max((rouge_l(prediction, gold) for gold in golds), default=0.0)
        details.append({
            "sample_id": row.get("sample_id"), "qid": row.get("qid"),
            "prediction": prediction, "gold_answers": golds,
            "em": em, "f1": f1, "rouge_l": rouge,
        })
    if len(rows) != 260:
        raise ValueError(f"{method}: expected 260 predictions, found {len(rows)} at {path}")
    return {
        "method": method, "n": len(rows),
        "em": mean(x["em"] for x in details),
        "f1": mean(x["f1"] for x in details),
        "rouge_l": mean(x["rouge_l"] for x in details),
        "prediction_artifact": str(path), "records": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = parse_registry(args.results_root)
    # The main-table Memory-R2 run is the dedicated formal answer-agent run,
    # not the older ctxfix diagnostic artifact kept in the registry appendix.
    paths["memory_r2"] = args.results_root / "predictions/memory_r2_docqa__msrs-story__answer-agent__n1000__seed42__top5__formal_cachebuild_v1.jsonl"
    missing = sorted(set(METHODS.values()) - set(paths))
    if missing:
        raise ValueError(f"No registered prediction paths: {missing}")
    not_found = {method: str(path) for method, path in paths.items() if not path.is_file()}
    if not_found:
        raise FileNotFoundError(json.dumps(not_found, indent=2))
    best_score = qa_best_score_path()
    results = [score_file(method, paths[method], best_score) for method in METHODS.values()]
    summary = {
        "benchmark": "MSRS-Story", "n_expected_per_method": 260,
        "prediction_field": "prediction (registered model output; no answer rewriting)",
        "em_f1_scorer": str(MAIN_METRICS),
        "rouge_l_scorer": "main-branch long-form tokenization + LCS F1; per-item max over gold_answers",
        "gold_aggregation": "EM, F1, and ROUGE-L are each computed against every gold answer; take each metric's maximum independently",
        "methods": [{k: v for k, v in row.items() if k != "records"} for row in results],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    output_dir = args.output_dir or args.results_root / "reports/msrs_story_rescore_20261201"
    output_dir.mkdir(parents=True, exist_ok=True)
    full_path = output_dir / "msrs_story_7b_all_gold_rescore.json"
    summary_path = output_dir / "msrs_story_7b_all_gold_rescore_summary.json"
    csv_path = output_dir / "msrs_story_7b_all_gold_rescore.csv"
    full_path.write_text(json.dumps({**summary, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["method", "n", "em", "f1", "rouge_l", "prediction_artifact"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)
    print(f"Wrote {full_path}, {summary_path}, {csv_path}")


if __name__ == "__main__":
    main()
