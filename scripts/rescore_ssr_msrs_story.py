#!/usr/bin/env python3
"""Re-score the saved 7B SSR MSRS-Story outputs against all four references."""
from __future__ import annotations

import os

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
PREDICTION = "predictions/memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_8010_20261010.jsonl"
CONFIG = "logs/memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_8010_20261010.config.json"
METRICS = "metrics/memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_8010_20261010.json"
TRACE = "traces/memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_8010_20261010.jsonl"
QA_SCORER = Path(__file__).resolve().parents[1] / "src/ragbench/metrics/em_f1.py"
BASELINE_REPORT = Path("reports/msrs_story_rescore_20261201/msrs_story_7b_all_gold_rescore.json")
OUT = Path("reports/msrs_story_rescore_20261201/ssr_memorybank_score_pruning_msrs_all_gold_rescore.json")


def load_best_score():
    spec = importlib.util.spec_from_file_location("main_em_f1", QA_SCORER)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module.best_score


def tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip().split()


def lcs_length(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for left in a:
        current = [0] * (len(b) + 1)
        for j, right in enumerate(b, 1):
            current[j] = previous[j - 1] + 1 if left == right else max(previous[j], current[j - 1])
        previous = current
    return previous[-1]


def rouge_l(prediction: str, gold: str) -> float:
    pred_tokens, gold_tokens = tokens(prediction), tokens(gold)
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = lcs_length(pred_tokens, gold_tokens)
    precision, recall = common / len(pred_tokens), common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    prediction_path = args.results_root / PREDICTION
    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 260:
        raise ValueError(f"Expected 260 predictions; found {len(rows)}")

    best_score = load_best_score()
    details = []
    for row in rows:
        prediction = str(row.get("prediction") or "")
        golds = [str(gold) for gold in (row.get("gold_answers") or [])]
        if len(golds) != 4:
            raise ValueError(f"Expected four references for {row.get('qid')}; found {len(golds)}")
        em, f1 = best_score(prediction, golds)
        rouge = max(rouge_l(prediction, gold) for gold in golds)
        details.append({
            "sample_id": row.get("sample_id"), "qid": row.get("qid"),
            "prediction": prediction, "gold_answers": golds,
            "em": em, "f1": f1, "rouge_l": rouge,
        })

    summary = {
        "benchmark": "MSRS-Story",
        "method": "SSR (MemoryBank score pruning)",
        "run_id": Path(PREDICTION).stem,
        "n": len(details),
        "prediction_field": "prediction (original answer; no rewriting or simplification)",
        "references_per_question": 4,
        "gold_aggregation": "Compute EM, F1, and ROUGE-L against every gold answer and take each metric's maximum independently per question.",
        "em_f1_scorer": str(QA_SCORER),
        "rouge_l_scorer": "MSRS all-reference scorer: lowercase Unicode word tokens, punctuation removed, LCS F1; per-item maximum over four references.",
        "prediction_artifact": str(prediction_path),
        "metrics_artifact": str(args.results_root / METRICS),
        "trace_artifact": str(args.results_root / TRACE),
        "config_artifact": str(args.results_root / CONFIG),
        "em": mean(record["em"] for record in details),
        "f1": mean(record["f1"] for record in details),
        "rouge_l": mean(record["rouge_l"] for record in details),
        "records": details,
    }

    baseline_file = args.results_root / BASELINE_REPORT
    baseline = next(
        item for item in json.loads(baseline_file.read_text(encoding="utf-8"))["methods"]
        if item["method"] == "memorybank"
    )
    summary["memorybank_fixed_top5_all_gold_comparison"] = {
        "prediction_artifact": baseline["prediction_artifact"],
        "f1": baseline["f1"], "rouge_l": baseline["rouge_l"],
        "ssr_minus_memorybank_f1": summary["f1"] - baseline["f1"],
        "ssr_minus_memorybank_rouge_l": summary["rouge_l"] - baseline["rouge_l"],
    }
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    out_path = args.results_root / OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["sample_id", "qid", "em", "f1", "rouge_l"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in details)
    print(f"Wrote {out_path} and {csv_path}")


if __name__ == "__main__":
    main()
