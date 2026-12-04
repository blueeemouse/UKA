#!/usr/bin/env python3
"""Re-score registered Qwen3.5-27B MSRS-Story outputs against all references."""
from __future__ import annotations

import os

import argparse
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from statistics import mean

DEFAULT_ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
MAIN_METRICS = Path(__file__).resolve().parents[1] / "src/ragbench/metrics/em_f1.py"
RAG_REGISTRY = "rag_27b_artifacts.md"
MEMORY_REGISTRY = "memory_27b_artifacts.md"
LINK = re.compile(r"\[([^]]+)\]\(([^)]+)\)")
RAG_METHODS = {
    "Naive RAG": "naive_rag", "Rerank RAG": "rerank_rag",
    "SubQuery RAG": "subquery_rag", "Adaptive-RAG": "adaptive_rag",
    "RAPTOR": "raptor", "GraphRAG": "graphrag", "DRAG": "drag",
    "InstructRAG-ICL": "instructrag", "RAT": "rat",
}
MEMORY_METHODS = {
    "MemoryBank": "memorybank", "MemoChat": "memochat", "Zep": "zep",
    "MemoryOS": "memoryos", "A-MEM": "a_mem",
    "MemGPT/Letta agent-loop": "memgpt", "Mem0": "mem0", "Mem0-G": "mem0_g",
    "MAGMA (async-causal 7B snapshot reuse)": "magma",
}
EXPECTED = {**RAG_METHODS, **MEMORY_METHODS}


def load_best_score():
    spec = importlib.util.spec_from_file_location("main_em_f1", MAIN_METRICS)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.best_score


def metric_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def rouge_l(prediction: str, gold: str) -> float:
    left, right = metric_tokens(prediction), metric_tokens(gold)
    if not left or not right:
        return float(left == right)
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0] * (len(right) + 1)
        for j, other in enumerate(right, 1):
            current[j] = previous[j - 1] + 1 if token == other else max(previous[j], current[j - 1])
        previous = current
    lcs = previous[-1]
    precision, recall = lcs / len(left), lcs / len(right)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def find_msrs_predictions(root: Path, registry_name: str, mapping: dict[str, str]) -> dict[str, Path]:
    text = (root / registry_name).read_text(encoding="utf-8")
    section = re.search(r"(?ms)^## MSRS-Story\s*\n(.*?)(?=^## |\Z)", text)
    if not section:
        raise ValueError(f"No MSRS-Story section in {registry_name}")
    paths: dict[str, Path] = {}
    for line in section.group(1).splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().split("|")[1:-1]]
        if not cells or cells[0] not in mapping:
            continue
        links = LINK.findall(line)
        if not links:
            continue
        path = Path(links[0][1])
        paths[mapping[cells[0]]] = path if path.is_absolute() else root / path
    return paths


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(method: str, path: Path, best_score) -> dict:
    rows = read_jsonl(path)
    if len(rows) != 260:
        raise ValueError(f"{method}: expected 260 rows; found {len(rows)} at {path}")
    records = []
    for row in rows:
        prediction = str(row.get("prediction") or "")
        golds = [str(item) for item in (row.get("gold_answers") or [""])]
        if len(golds) != 4:
            raise ValueError(f"{method}/{row.get('qid')}: expected 4 references; found {len(golds)}")
        em, f1 = best_score(prediction, golds)
        rl = max(rouge_l(prediction, gold) for gold in golds)
        records.append({
            "sample_id": row.get("sample_id"), "qid": row.get("qid"),
            "prediction": prediction, "gold_answers": golds,
            "em": em, "f1": f1, "rouge_l": rl,
        })
    return {
        "method": method, "n": len(records),
        "em": mean(x["em"] for x in records),
        "f1": mean(x["f1"] for x in records),
        "rouge_l": mean(x["rouge_l"] for x in records),
        "prediction_artifact": str(path), "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = find_msrs_predictions(args.results_root, RAG_REGISTRY, RAG_METHODS)
    memory = find_msrs_predictions(args.results_root, MEMORY_REGISTRY, MEMORY_METHODS)
    overlap = set(paths) & set(memory)
    if overlap:
        raise ValueError(f"Duplicate method entries: {sorted(overlap)}")
    paths.update(memory)
    if set(paths) != set(EXPECTED.values()):
        raise ValueError(f"Registry coverage mismatch: missing={sorted(set(EXPECTED.values()) - set(paths))}, extra={sorted(set(paths) - set(EXPECTED.values()))}")
    missing = {key: str(path) for key, path in paths.items() if not path.is_file()}
    if missing:
        raise FileNotFoundError(json.dumps(missing, indent=2))
    best_score = load_best_score()
    results = [score(method, path, best_score) for method, path in paths.items()]
    summary = {
        "benchmark": "MSRS-Story", "model": "Qwen3.5-27B",
        "n_expected_per_method": 260, "references_per_question": 4,
        "prediction_field": "prediction (registered model output; no answer rewriting)",
        "em_f1_scorer": str(MAIN_METRICS),
        "rouge_l_scorer": "main-branch long-form token/LCS F1; each question's max over all four gold_answers",
        "results": [{key: val for key, val in row.items() if key != "records"} for row in results],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    out = args.output_dir or args.results_root / "reports/msrs_story_rescore_20261201"
    out.mkdir(parents=True, exist_ok=True)
    stem = "msrs_story_27b_all_gold_rescore"
    (out / f"{stem}.json").write_text(json.dumps({**summary, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / f"{stem}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["method", "n", "em", "f1", "rouge_l", "prediction_artifact"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)
    print(f"Wrote reports under {out}")


if __name__ == "__main__":
    main()
