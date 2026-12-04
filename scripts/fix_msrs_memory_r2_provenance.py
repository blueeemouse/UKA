#!/usr/bin/env python3
"""Correct MSRS-Story Memory-R2 provenance and synchronize the 7B ledger."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
REGISTRY = ROOT / "msrs_story_7b_artifacts.md"
LATEX_TABLE = ROOT / "latex-ustc/tables/main_result.tex"
DOC = ROOT / "latex-ustc/docs/msrs_story_lexical_rescore_20261201.md"

FORMAL = "memory_r2_docqa__msrs-story__answer-agent__n1000__seed42__top5__formal_cachebuild_v1"
MAGMA = "magma_docqa__msrs_story__qwen25-7b-instruct__async-causal-20261030"


def main() -> None:
    text = REGISTRY.read_text(encoding="utf-8")
    text = text.replace(
        "收录其中实际出现的 21 个 Qwen2.5-7B-based systems：13 个 RAG systems 和 8 个\nMemory systems。",
        "收录其中实际出现的 22 个 Qwen2.5-7B-based systems：12 个 RAG systems 和 10 个\nMemory systems（包含正式的 MAGMA async-causal 与 Memory-R2 answer-agent runs）。",
    )
    # ETC is a valid experiment but is not one of the current Table 2 rows.
    etc_line = None
    kept = []
    for line in text.splitlines():
        if line.startswith("| ETC |"):
            etc_line = line
        else:
            kept.append(line)
    text = "\n".join(kept) + "\n"
    text = text.replace(
        "主表中没有列出的 ReAct、IRCoT，以及 100 题 GraphRAG 对照/索引修复实验不纳入本清单。",
        "主表中没有列出的 ETC、ReAct、IRCoT，以及 100 题 GraphRAG 对照/索引修复实验不纳入主表方法清单。",
    )
    text = text.replace(
        "## Memory-R2 成功 artifact（尚未纳入主表）",
        "## Historical Memory-R2 ctxfix run（非主表 artifact）",
    )
    text = text.replace(
        "## MAGMA 本轮运行（当前未纳入主表）",
        "## MAGMA 历史 QA-policy 对照（非主表 artifact）",
    )
    insert = (
        f"| MAGMA | 21.94 / 15.64 | [prediction](predictions/{MAGMA}.jsonl) | "
        f"[metrics](metrics/{MAGMA}.json) | [trace](traces/{MAGMA}.jsonl) | "
        f"[config](logs/{MAGMA}.config.json) |\n"
        f"| Memory-R2 | 18.60 / 15.02 | [prediction](predictions/{FORMAL}.jsonl) | "
        f"[metrics](metrics/{FORMAL}.json) | [trace](traces/{FORMAL}.jsonl) | "
        f"[config](logs/{FORMAL}.config.json) |\n"
    )
    anchor = "| A-Mem | 28.90 / 18.51 |"
    index = text.find(anchor)
    if index < 0:
        raise ValueError("Could not find the end of the main 7B memory-system table")
    newline = text.find("\n", index)
    text = text[:newline + 1] + insert + text[newline + 1:]
    if etc_line:
        text += "\n## ETC result (not in current Table 2)\n\n"
        text += "This registered run is retained for audit, but it is not one of the 22 current Table 2 methods.\n\n"
        text += "| Method | Historical F1 / ROUGE-L (%) | Prediction | Metrics | Trace |\n|---|---:|---|---|---|\n"
        text += etc_line.replace("25.88 / 15.49", "25.88 / 15.49") + "\n"

    rescore_table = "| memory_r2 | 23.20 / 16.71 |"
    if rescore_table not in text:
        raise ValueError("Expected previous rescore row not found")
    text = text.replace(rescore_table, "| memory_r2 (formal answer-agent) | 18.60 / 15.02 |")
    latex = LATEX_TABLE.read_text(encoding="utf-8")
    old = "% Memory-R2 MSRS-Story 2026-10-24: metrics/memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxfix20261024-8009.json (qa.f1=0.231988..., long_form.rouge_l=0.143066...)."
    new = f"% Memory-R2 MSRS-Story main-table source: predictions/{FORMAL}.jsonl; model /raid5/lhz/models/Memory-R2-answer-agent (port 8015), manager /raid5/lhz/models/Memory-R2 (port 8006). Main-branch QA F1=0.185978; all-four-reference ROUGE-L=0.150157. The older ctxfix run remains historical only."
    if old not in latex:
        raise ValueError("Old Memory-R2 provenance comment not found in main_result.tex")
    latex = latex.replace(old, new)
    doc = DOC.read_text(encoding="utf-8")
    note = "Memory-R2 uses the registered formal `answer-agent` prediction (`memory_r2_docqa__msrs-story__answer-agent__n1000__seed42__top5__formal_cachebuild_v1`), with the separately trained answer agent at port 8015. The earlier `ctxfix20261024` output is historical and is not used for Table 2."
    if note not in doc:
        doc = doc.replace("## Qwen2.5-7B-Instruct\n\n", "## Qwen2.5-7B-Instruct\n\n" + note + "\n\n")

    # Validate all destinations before writing any of them.
    for path, content in ((REGISTRY, text), (LATEX_TABLE, latex), (DOC, doc)):
        if not content:
            raise ValueError(f"Refusing to write empty content to {path}")

    REGISTRY.write_text(text, encoding="utf-8")
    LATEX_TABLE.write_text(latex, encoding="utf-8")
    DOC.write_text(doc, encoding="utf-8")

    print("Updated the 7B MSRS Memory-R2 main artifact to the formal answer-agent run.")


if __name__ == "__main__":
    main()
