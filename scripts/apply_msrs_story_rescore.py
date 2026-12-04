#!/usr/bin/env python3
"""Apply a completed MSRS-Story rescore to Table 2 and its artifact registry."""
from __future__ import annotations

import os

import json
import re
from pathlib import Path

ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
REPORT = ROOT / "reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json"
TABLE = ROOT / "latex-ustc/tables/main_result.tex"
REGISTRY = ROOT / "msrs_story_7b_artifacts.md"
LABELS = {
    "naive_rag": "Naive RAG", "subquery_rag": "SubQuery RAG",
    "rerank_rag": "Rerank RAG", "graphrag": "GraphRAG", "raptor": "RAPTOR",
    "instructrag": "InstructRAG", "rat": "RAT", "adaptive_rag": "Adaptive-RAG",
    "reasonrag": "ReasonRAG", "drag": "DRAG", "search_r1": "Search-R1",
    "stepsearch": "StepSearch", "mem0": "Mem0", "mem0_g": "Mem0$^{g}$",
    "memgpt": "MemGPT", "memochat": "MemoChat", "zep": "Zep",
    "memorybank": "MemoryBank", "memoryos": "MemoryOS", "a_mem": "A-Mem",
    "magma": "MAGMA", "memory_r2": "Memory-R2",
}
REGISTRY_LABELS = {
    "naive_rag": "Naive RAG", "subquery_rag": "SubQuery RAG",
    "rerank_rag": "Rerank RAG", "graphrag": "GraphRAG", "raptor": "RAPTOR",
    "instructrag": "InstructRAG-ICL", "rat": "RAT", "adaptive_rag": "Adaptive-RAG",
    "reasonrag": "ReasonRAG", "drag": "DRAG", "search_r1": "Search-R1",
    "stepsearch": "StepSearch", "mem0": "Mem0", "mem0_g": "Mem0_g",
    "memgpt": "MemGPT", "memochat": "MemoChat", "zep": "Zep",
    "memorybank": "MemoryBank", "memoryos": "MemoryOS", "a_mem": "A-Mem",
}


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    rows = {row["method"]: row for row in report["results"]}

    table = TABLE.read_text(encoding="utf-8")
    changed = set()
    lines = []
    for line in table.splitlines(keepends=True):
        if "&" not in line or not line.rstrip().endswith(r"\\"):
            lines.append(line)
            continue
        matched = next((method for method, label in sorted(LABELS.items(), key=lambda item: -len(item[1])) if f"& {label}" in line), None)
        if matched is None:
            lines.append(line)
            continue
        cells = line.rstrip("\n").split("&")
        if len(cells) < 20:
            raise ValueError(f"Unexpected table row shape for {matched}: {len(cells)} cells")
        rouge_value = f"{rows[matched]['rouge_l'] * 100:.2f}"
        if matched == "graphrag":
            rouge_value = rf"\textbf{{{rouge_value}}}"
        elif matched == "a_mem":
            rouge_value = rf"\underline{{{rouge_value}}}"
        cells[18] = f" {rouge_value} "
        lines.append("&".join(cells) + ("\n" if line.endswith("\n") else ""))
        changed.add(matched)
    if changed != set(LABELS):
        raise ValueError(f"Table rows not matched: {sorted(set(LABELS) - changed)}")
    TABLE.write_text("".join(lines), encoding="utf-8")

    registry = REGISTRY.read_text(encoding="utf-8")
    updated = set()
    lines = []
    for line in registry.splitlines(keepends=True):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().split("|")[1:-1]]
            label = cells[0] if cells else ""
            method = next((k for k, v in REGISTRY_LABELS.items() if v == label), None)
            if method and len(cells) > 1 and re.fullmatch(r"\d+\.\d+ / \d+\.\d+", cells[1]):
                cells[1] = f"{rows[method]['f1'] * 100:.2f} / {rows[method]['rouge_l'] * 100:.2f}"
                line = "| " + " | ".join(cells) + " |" + ("\n" if line.endswith("\n") else "")
                updated.add(method)
        lines.append(line)
    registry = "".join(lines)
    if updated != set(REGISTRY_LABELS):
        raise ValueError(f"Registry rows not matched: {sorted(set(REGISTRY_LABELS) - updated)}")
    heading = "## 2026-12-01 all-gold lexical rescore"
    if heading not in registry:
        registry += "\n" + heading + "\n\n"
        registry += "Main-table MSRS-Story F1 and ROUGE-L were recomputed from the registered model `prediction` outputs. For each question, each metric is scored independently against every `gold_answers` entry and the maximum is retained. EM/F1 use the main-branch `ragbench.metrics.em_f1.best_score`; ROUGE-L uses the main-branch long-form token/LCS F1 implementation. Each method has 260/260 predictions. Detailed per-question scores: [JSON report](reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json); [summary](reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore_summary.json); [CSV](reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.csv).\n\n"
    REGISTRY.write_text(registry, encoding="utf-8")
    print(f"Updated Table 2 ({len(changed)} rows), registry ({len(updated)} entries).")


if __name__ == "__main__":
    main()
