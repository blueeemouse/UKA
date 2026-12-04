#!/usr/bin/env python3
"""Rescore every MSRS-Story instance prediction in INSTANCE_ARTIFACT_REGISTRY."""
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
SCORER_PATH = Path(__file__).resolve().parents[1] / "src/ragbench/metrics/em_f1.py"
REPORT_DIR = Path("reports/rescored_20261201/msrs_story_instances")
SUMMARY_JSON = Path("reports/rescored_20261201/msrs_story_instances_summary_20261201.json")
SUMMARY_CSV = Path("reports/rescored_20261201/msrs_story_instances_summary_20261201.csv")
LINK = re.compile(r"\[pred\]\(([^)]+)\)")


def load_best_score():
    spec = importlib.util.spec_from_file_location("main_em_f1", SCORER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module.best_score


def metric_tokens(text: str) -> list[str]:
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
    pred, ref = metric_tokens(prediction), metric_tokens(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = lcs_length(pred, ref)
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def registry_rows(root: Path) -> list[dict[str, str]]:
    registry = root / "INSTANCE_ARTIFACT_REGISTRY.md"
    results = []
    for line in registry.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 8 or cells[2] != "MSRS-Story":
            continue
        match = LINK.search(cells[4])
        if not match:
            raise ValueError(f"Missing prediction link for MSRS registry row: {cells[3]}")
        prediction = Path(match.group(1))
        if not prediction.is_absolute():
            prediction = root / prediction
        results.append({
            "instance": cells[0], "variant": cells[1], "benchmark": cells[2],
            "run_id": cells[3].strip("`"), "prediction": str(prediction),
        })
    if len(results) != 5:
        raise ValueError(f"Expected all 5 registered MSRS instance runs; found {len(results)}")
    return results


def score_run(run: dict[str, str], best_score) -> dict:
    path = Path(run["prediction"])
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 260:
        raise ValueError(f"{run['run_id']}: expected 260 rows, got {len(rows)}")
    detail = []
    for row in rows:
        prediction = str(row.get("prediction") or "")
        golds = [str(gold) for gold in (row.get("gold_answers") or [])]
        if len(golds) != 4:
            raise ValueError(f"{run['run_id']} {row.get('qid')}: expected 4 gold answers, got {len(golds)}")
        em, f1 = best_score(prediction, golds)
        rouge = max(rouge_l(prediction, gold) for gold in golds)
        detail.append({
            "sample_id": row.get("sample_id"), "qid": row.get("qid"),
            "prediction": prediction, "gold_answers": golds,
            "em": em, "f1": f1, "rouge_l": rouge,
        })
    return {
        **run,
        "n": len(detail), "references_per_question": 4,
        "prediction_field": "prediction (original output; no simplification)",
        "gold_aggregation": "For each question, score each metric against all four gold answers and independently retain that metric's maximum.",
        "em_f1_scorer": str(SCORER_PATH),
        "rouge_l_scorer": "lowercase Unicode word tokens, punctuation removed, LCS F1; maximum over four references",
        "em": mean(record["em"] for record in detail),
        "f1": mean(record["f1"] for record in detail),
        "rouge_l": mean(record["rouge_l"] for record in detail),
        "records": detail,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.results_root
    runs = registry_rows(root)
    results = [score_run(run, load_best_score()) for run in runs]

    registry_path = root / "INSTANCE_ARTIFACT_REGISTRY.md"
    registry_text = registry_path.read_text(encoding="utf-8")
    registry_text = registry_text.replace(
        "- `Evaluation report` points to the unified 2026-12-01 EM/F1 rescore when one exists; the superseded original scoring report is omitted from this registry.",
        "- `Evaluation report` points to the current standardized score report when available: unified EM/F1 for memory QA and all-reference EM/F1/ROUGE-L for MSRS-Story.",
    )
    report_paths = {
        result["run_id"]: REPORT_DIR / f"{result['run_id']}__all_gold_rescore_20261201.json"
        for result in results
    }
    updated_lines = []
    updated_count = 0
    for line in registry_text.splitlines(keepends=True):
        if not line.startswith("|"):
            updated_lines.append(line)
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        run_id = cells[3].strip("`") if len(cells) > 3 else ""
        if len(cells) > 5 and cells[2] == "MSRS-Story" and run_id in report_paths:
            href = report_paths[run_id].as_posix()
            cells[5] = f"[all-gold EM/F1/ROUGE-L report]({href})"
            if len(cells) > 7 and "no separate report file found" in cells[7]:
                cells[7] = "Original runner metrics retained in Metrics; current all-gold lexical scores are in Evaluation report."
            line = "| " + " | ".join(cells) + " |\n"
            updated_count += 1
        updated_lines.append(line)
    if updated_count != len(results):
        raise ValueError(f"Expected to update {len(results)} registry report links; updated {updated_count}")

    summary = {
        "benchmark": "MSRS-Story", "n_registered_instance_runs": len(results),
        "protocol": results[0]["gold_aggregation"],
        "em_f1_scorer": str(SCORER_PATH),
        "results": [{key: value for key, value in result.items() if key != "records"} for result in results],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return

    report_dir = root / REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        report_path = root / report_paths[result["run_id"]]
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / SUMMARY_JSON).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (root / SUMMARY_CSV).open("w", newline="", encoding="utf-8") as handle:
        fields = ["instance", "variant", "benchmark", "run_id", "n", "em", "f1", "rouge_l", "prediction"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: result[key] for key in fields} for result in results)
    registry_path.write_text("".join(updated_lines), encoding="utf-8")
    print(f"Wrote {len(results)} reports under {report_dir} and updated {updated_count} registry links.")


if __name__ == "__main__":
    main()
