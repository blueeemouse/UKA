#!/usr/bin/env python3
"""Update the manuscript table and source ledgers from the 27B MSRS rescore."""
from __future__ import annotations

import os

import json
import re
from pathlib import Path

ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
LATEX = ROOT / "latex-ustc"
REPORT = ROOT / "reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.json"
TABLE = LATEX / "tables/main_result.tex"
SOURCES = LATEX / "docs/qwen35_27b_result_sources.json"
RAG_REG = ROOT / "rag_27b_artifacts.md"
MEMORY_REG = ROOT / "memory_27b_artifacts.md"
ARTIFACT_7B = ROOT / "msrs_story_7b_artifacts.md"

TEX_LABELS = {
    "naive_rag": "Naive RAG", "subquery_rag": "SubQuery RAG", "rerank_rag": "Rerank RAG",
    "graphrag": "GraphRAG", "raptor": "RAPTOR", "instructrag": "InstructRAG",
    "rat": "RAT", "adaptive_rag": "Adaptive-RAG", "drag": "DRAG",
    "memorybank": "MemoryBank", "memochat": "MemoChat", "zep": "Zep",
    "memoryos": "MemoryOS", "a_mem": "A-Mem", "memgpt": "MemGPT",
    "mem0": "Mem0", "mem0_g": "Mem0$^{g}$", "magma": "MAGMA",
}
JSON_LABELS = {
    "naive_rag": "Naive RAG", "subquery_rag": "SubQuery RAG", "rerank_rag": "Rerank RAG",
    "graphrag": "GraphRAG", "raptor": "RAPTOR", "instructrag": "InstructRAG",
    "rat": "RAT", "adaptive_rag": "Adaptive-RAG", "drag": "DRAG",
    "memorybank": "MemoryBank", "memochat": "MemoChat", "zep": "Zep",
    "memoryos": "MemoryOS", "a_mem": "A-Mem", "memgpt": "MemGPT",
    "mem0": "Mem0", "mem0_g": "Mem0\\_g", "magma": "MAGMA",
}


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    scores = {x["method"]: x for x in report["results"]}
    if set(scores) != set(TEX_LABELS):
        raise ValueError(f"Unexpected report methods: {sorted(scores)}")

    # Patch only the Qwen3.5 block. The preceding 7B block has its own rescore.
    lines = TABLE.read_text(encoding="utf-8").splitlines(keepends=True)
    in_27b = False
    changed = set()
    output = []
    for line in lines:
        if "Qwen3.5-27B" in line:
            in_27b = True
        if in_27b and "&" in line and line.rstrip().endswith(r"\\"):
            method = next((key for key, label in sorted(TEX_LABELS.items(), key=lambda item: -len(item[1])) if f"& {label}" in line), None)
            if method:
                cells = line.rstrip("\n").split("&")
                if len(cells) < 20:
                    raise ValueError(f"Unexpected Qwen3.5 row shape for {method}")
                f1_value = f"{scores[method]['f1'] * 100:.2f}"
                rouge_value = f"{scores[method]['rouge_l'] * 100:.2f}"
                if method == "a_mem":
                    f1_value = rf"\textbf{{{f1_value}}}"
                    rouge_value = rf"\underline{{{rouge_value}}}"
                elif method == "rat":
                    f1_value = rf"\underline{{{f1_value}}}"
                    rouge_value = rf"\textbf{{{rouge_value}}}"
                cells[17] = f" {f1_value} "
                cells[18] = f" {rouge_value} "
                line = "&".join(cells) + ("\n" if line.endswith("\n") else "")
                changed.add(method)
        output.append(line)
        if in_27b and r"\bottomrule" in line:
            in_27b = False
    if changed != set(TEX_LABELS):
        raise ValueError(f"Qwen3.5 table rows unmatched: {sorted(set(TEX_LABELS) - changed)}")

    source = json.loads(SOURCES.read_text(encoding="utf-8"))
    records = source.get("sources", [])
    existing = {(str(row.get("method")), str(row.get("dataset"))): row for row in records}
    for key, score in scores.items():
        method_label = JSON_LABELS[key]
        row = existing.get((method_label, "msrs-story"))
        if row is None:
            metric_path = Path(score["prediction_artifact"]).parent.parent / "metrics" / (Path(score["prediction_artifact"]).stem + ".json")
            row = {
                "method": method_label, "dataset": "msrs-story", "n": 260,
                "protocol": "raw-answer EM/token-F1; maximum ROUGE-L over four references",
                "second_metric": "rouge_l", "prediction_file": score["prediction_artifact"],
                "metric_file": str(metric_path) if metric_path.is_file() else None,
                "report_file": None, "errors": 0, "answer_format_failures": 0,
            }
            records.append(row)
        row["n"] = 260
        row["protocol"] = "raw-answer EM/token-F1; per-question ROUGE-L maximum over four gold answers"
        row["f1"] = score["f1"]
        row["second_metric"] = "rouge_l"
        row["second_score"] = score["rouge_l"]
        row["rescore_file"] = "../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.json"
        row["rescore_method"] = "each metric scored independently against all gold_answers; take the maximum"
    source["updated"] = "2026-12-01"
    source["msrs_story_lexical_rescore"] = {
        "report": "../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.json",
        "summary": "../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore_summary.json",
        "csv": "../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.csv",
        "policy": "Raw prediction; EM/F1 use main-branch best_score; ROUGE-L uses main-branch token/LCS F1, per-question maximum over all four references.",
        "coverage": "18 methods x 260 predictions; every question has four references.",
    }

    # Add method-level rescored values and report links to both 27B registries.
    def update_registry(path: Path, methods: dict[str, str]) -> None:
        content = path.read_text(encoding="utf-8")
        heading = "## 2026-12-01 MSRS-Story all-gold lexical rescore"
        block = [heading, "", "| Method | F1 / ROUGE-L (%) | Rescore report |", "|---|---:|---|"]
        for label, key in methods.items():
            row = scores[key]
            block.append(f"| {label} | {row['f1'] * 100:.2f} / {row['rouge_l'] * 100:.2f} | [JSON](reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.json) |")
        new_block = "\n".join(block) + "\n"
        if heading in content:
            content = content.split(heading, 1)[0].rstrip() + "\n\n" + new_block
        else:
            content = content.rstrip() + "\n\n" + new_block
        path.write_text(content, encoding="utf-8")

    update_registry(RAG_REG, {
        "Naive RAG": "naive_rag", "Rerank RAG": "rerank_rag", "SubQuery RAG": "subquery_rag",
        "Adaptive-RAG": "adaptive_rag", "RAPTOR": "raptor", "GraphRAG": "graphrag",
        "DRAG": "drag", "InstructRAG-ICL": "instructrag", "RAT": "rat",
    })
    update_registry(MEMORY_REG, {
        "MemoryBank": "memorybank", "MemoChat": "memochat", "Zep": "zep",
        "MemoryOS": "memoryos", "A-MEM": "a_mem", "MemGPT/Letta agent-loop": "memgpt",
        "Mem0": "mem0", "Mem0-G": "mem0_g", "MAGMA (async-causal 7B snapshot reuse)": "magma",
    })

    # Keep the 7B registry's rescore section method-indexed, not just a single generic link.
    rows7 = json.loads((ROOT / "reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json").read_text(encoding="utf-8"))["results"]
    registry7 = ARTIFACT_7B.read_text(encoding="utf-8")
    heading7 = "## 2026-12-01 all-gold lexical rescore"
    block7 = [heading7, "", "Main-table MSRS-Story values use the registered `prediction` output; no answer rewriting is applied. Each lexical metric is independently scored against every reference answer, and the maximum is retained. EM/F1 use the main-branch `best_score`; ROUGE-L uses the main-branch token/LCS F1 implementation. Every method has 260/260 predictions.", "", "| Method | F1 / ROUGE-L (%) | Rescore report |", "|---|---:|---|"]
    for row in rows7:
        block7.append(f"| {row['method']} | {row['f1'] * 100:.2f} / {row['rouge_l'] * 100:.2f} | [JSON](reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json) |")
    block_text7 = "\n".join(block7) + "\n"
    if heading7 in registry7:
        registry7 = registry7.split(heading7, 1)[0].rstrip() + "\n\n" + block_text7
    else:
        registry7 = registry7.rstrip() + "\n\n" + block_text7

    doc = LATEX / "docs/msrs_story_lexical_rescore_20261201.md"
    doc.write_text(
        "# MSRS-Story all-reference lexical rescore (2026-12-01)\n\n"
        "MSRS-Story has one model output per question and four gold reference answers; no simplified-output field is used. For each question, EM, token F1, and ROUGE-L are calculated independently against all four references, and the maximum for each metric is retained. EM/F1 use the main-branch `ragbench.metrics.em_f1.best_score`. ROUGE-L uses the main-branch long-form tokenization and LCS F1 implementation.\n\n"
        "## Qwen2.5-7B-Instruct\n\n"
        "Coverage: 22 methods x 260 questions. Full report: [details](../../reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json), [summary](../../reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore_summary.json), [CSV](../../reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.csv). Source inventory: [MSRS-Story 7B artifacts](../../msrs_story_7b_artifacts.md).\n\n"
        "## Qwen3.5-27B\n\n"
        "Coverage: 18 registered methods x 260 questions. Full report: [details](../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.json), [summary](../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore_summary.json), [CSV](../../reports/msrs_story_rescore_20261201/msrs_story_27b_all_gold_rescore.csv). Source inventories: [RAG 27B artifacts](../../rag_27b_artifacts.md), [memory 27B artifacts](../../memory_27b_artifacts.md). The Qwen3.5-27B result-source JSON is updated with the rescored values and report links.\n\n"
        "For the other seven benchmarks, QA EM/F1 continue to use the shared best-over-gold implementation where a dataset provides multiple gold strings. GraphRAG-Bench Medical/Novel have one gold answer per item, so the multi-reference ROUGE-L maximum changes only MSRS-Story among the eight benchmarks.\n",
        encoding="utf-8",
    )

    # Write data only after validating all inputs and constructing each output.
    TABLE.write_text("".join(output), encoding="utf-8")
    SOURCES.write_text(json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    RAG_REG.write_text((RAG_REG.read_text(encoding="utf-8").rstrip() + "\n"), encoding="utf-8")
    MEMORY_REG.write_text((MEMORY_REG.read_text(encoding="utf-8").rstrip() + "\n"), encoding="utf-8")
    ARTIFACT_7B.write_text(registry7, encoding="utf-8")
    print(f"Updated Qwen3.5 Table 2 rows: {len(changed)}; source summary: {sum(1 for x in records if x.get('dataset') == 'msrs-story')} MSRS entries.")


if __name__ == "__main__":
    main()
