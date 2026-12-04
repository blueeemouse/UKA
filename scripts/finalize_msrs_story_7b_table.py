#!/usr/bin/env python3
"""Reconcile all Qwen2.5-7B MSRS cells and rank marks to the all-gold report."""
import os
import json
from pathlib import Path

ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
TABLE = ROOT / "latex-ustc/tables/main_result.tex"
REPORT = ROOT / "reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json"
LABELS = {
    "naive_rag": "Naive RAG", "subquery_rag": "SubQuery RAG", "rerank_rag": "Rerank RAG",
    "graphrag": "GraphRAG", "raptor": "RAPTOR", "instructrag": "InstructRAG",
    "rat": "RAT", "adaptive_rag": "Adaptive-RAG", "reasonrag": "ReasonRAG",
    "drag": "DRAG", "search_r1": "Search-R1", "stepsearch": "StepSearch",
    "mem0": "Mem0", "mem0_g": "Mem0$^{g}$", "memgpt": "MemGPT",
    "memochat": "MemoChat", "zep": "Zep", "memorybank": "MemoryBank",
    "memoryos": "MemoryOS", "a_mem": "A-Mem", "magma": "MAGMA",
    "memory_r2": "Memory-R2",
}

def tex_value(value: float, position: int) -> str:
    rendered = f"{value * 100:.2f}"
    if position == 0:
        return rf"\textbf{{{rendered}}}"
    if position == 1:
        return rf"\underline{{{rendered}}}"
    return rendered

def main():
    rows = json.loads(REPORT.read_text(encoding="utf-8"))["results"]
    scores = {r["method"]: r for r in rows}
    if set(scores) != set(LABELS):
        raise ValueError("7B report methods do not match the table inventory")
    f1_order = sorted(scores, key=lambda k: scores[k]["f1"], reverse=True)
    rouge_order = sorted(scores, key=lambda k: scores[k]["rouge_l"], reverse=True)
    f1_rank = {key: f1_order.index(key) for key in scores}
    rouge_rank = {key: rouge_order.index(key) for key in scores}
    lines = TABLE.read_text(encoding="utf-8").splitlines(keepends=True)
    in_7b = False
    changed = set()
    output = []
    for line in lines:
        if "Qwen2.5-7B-Instruct" in line:
            in_7b = True
        if in_7b and "&" in line and line.rstrip().endswith(r"\\"):
            key = next((k for k, label in sorted(LABELS.items(), key=lambda item: -len(item[1])) if f"& {label}" in line), None)
            if key:
                cells = line.rstrip("\n").split("&")
                cells[17] = f" {tex_value(scores[key]['f1'], f1_rank[key])} "
                cells[18] = f" {tex_value(scores[key]['rouge_l'], rouge_rank[key])} "
                line = "&".join(cells) + ("\n" if line.endswith("\n") else "")
                changed.add(key)
        output.append(line)
        if in_7b and "Qwen3.5-27B" in line:
            in_7b = False
    if changed != set(LABELS):
        raise ValueError(f"7B rows not matched: {sorted(set(LABELS) - changed)}")
    TABLE.write_text("".join(output), encoding="utf-8")
    print(f"Updated and rank-checked all {len(changed)} Qwen2.5-7B MSRS rows.")
    print(f"F1: first={f1_order[0]} ({scores[f1_order[0]]['f1']*100:.2f}), second={f1_order[1]} ({scores[f1_order[1]]['f1']*100:.2f})")
    print(f"ROUGE-L: first={rouge_order[0]} ({scores[rouge_order[0]]['rouge_l']*100:.2f}), second={rouge_order[1]} ({scores[rouge_order[1]]['rouge_l']*100:.2f})")

if __name__ == "__main__":
    main()
