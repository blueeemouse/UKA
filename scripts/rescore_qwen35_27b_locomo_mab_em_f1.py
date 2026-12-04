#!/usr/bin/env python3
"""Re-score registered Qwen3.5-27B LoCoMo/MAB-LME simplified answers."""
from __future__ import annotations

import os

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean

CODE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
SNAPSHOT = RESULTS / "code-results-snapshot-20261130/llm_judge_inputs_qwen35_27b_simplified"
RAG_REGISTRY = RESULTS / "rag_27b_artifacts.md"
MEMORY_REGISTRY = RESULTS / "memory_27b_artifacts.md"
LINK = re.compile(r"\[([^]]+)\]\(([^)]+)\)")
sys.path.insert(0, str(CODE_ROOT))
from src.ragbench.metrics.em_f1 import best_score  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def registry_rows(path: Path, benchmark: str) -> list[tuple[str, Path]]:
    active = False
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            active = line[3:].strip().lower() == benchmark.lower()
        if not active or not line.startswith("|") or line.strip().startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        matches = LINK.findall(line)
        if cells and cells[0].lower() != "method" and matches:
            result.append((cells[0], Path(matches[0][1])))
    return result


def metrics_for(prediction: str, golds: list[str]) -> tuple[float, float]:
    return best_score(prediction, [str(gold) for gold in golds])


def rescore_rag(benchmark: str, method: str, prediction_path: Path) -> tuple[Path, list[dict]]:
    raw = read_jsonl(prediction_path)
    rawmap = {(str(row.get("sample_id", "")), str(row.get("qid", ""))): row for row in raw}
    if len(rawmap) != len(raw):
        raise ValueError(f"Duplicate (sample_id, qid) in {prediction_path}")

    if method.lower() == "raptor":
        simplified_path = RESULTS / "reports" / f"{prediction_path.stem}__simplify7b_7010.memory.json"
        records = json.loads(simplified_path.read_text(encoding="utf-8"))["records"]
        details = []
        for record in records:
            matches = [row for (_, qid), row in rawmap.items() if qid == str(record["qid"])]
            if len(matches) != 1 or matches[0].get("prediction") != record.get("original_prediction"):
                raise ValueError(f"RAPTOR source mismatch for qid={record['qid']}")
            source = matches[0]
            simple = str(record["prediction_simplified"])
            golds = source.get("gold_answers", [])
            em, f1 = metrics_for(simple, golds)
            details.append({"sample_id": source.get("sample_id"), "qid": record["qid"], "category": source.get("category"),
                            "prediction_raw": record.get("original_prediction"), "prediction_simplified": simple,
                            "gold_answers": golds, "em": em, "f1": f1})
        return simplified_path, details

    subdir = "locomo" if benchmark == "locomo" else "mab_lme"
    candidates = list(SNAPSHOT.glob(f"rag/{subdir}/*{prediction_path.stem}.simplified.jsonl"))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one simplified RAG artifact for {prediction_path}, found {candidates}")
    simplified_path = candidates[0]
    details = []
    for record in read_jsonl(simplified_path):
        if Path(record["source_prediction"]).resolve() != prediction_path.resolve():
            raise ValueError(f"Simplified artifact points to a different prediction file: {simplified_path}")
        qid = str(record["qid"])
        sample_id = qid.split(":", 1)[0] if benchmark == "mab-lme" else ""
        if benchmark == "locomo":
            matches = [row for (_, raw_qid), row in rawmap.items() if raw_qid == qid]
            source = matches[0] if len(matches) == 1 else None
        else:
            source = rawmap.get((sample_id, qid))
        if source is None or str(source.get("prediction") or "") != str(record.get("prediction_raw", record["prediction"]) or ""):
            raise ValueError(f"Raw/simplified answer mismatch: {simplified_path} qid={qid}")
        simple = str(record["prediction"])
        golds = record.get("gold_answers", [])
        em, f1 = metrics_for(simple, golds)
        details.append({"sample_id": source.get("sample_id"), "qid": source.get("qid"), "category": record.get("category"),
                        "prediction_raw": record.get("prediction_raw"), "prediction_simplified": simple,
                        "gold_answers": golds, "em": em, "f1": f1})
    return simplified_path, details


def rescore_memory(benchmark: str, prediction_path: Path) -> tuple[Path, list[dict]]:
    report_path = RESULTS / "reports" / f"{prediction_path.stem}.memory_eval.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if Path(report.get("predictions", "")).resolve() != prediction_path.resolve():
        raise ValueError(f"Memory evaluation report references a different prediction file: {report_path}")
    raw = read_jsonl(prediction_path)
    rawmap = {(str(row.get("sample_id", "")), str(row.get("qid", ""))): row for row in raw}
    if len(rawmap) != len(raw):
        raise ValueError(f"Duplicate (sample_id, qid) in {prediction_path}")
    details = []
    for record in report.get("records", []):
        if benchmark == "locomo" and str(record.get("category")) not in {"1", "2", "3", "4"}:
            continue
        key = (str(record.get("sample_id", "")), str(record.get("qid", "")))
        source = rawmap.get(key)
        if source is None or source.get("prediction") != record.get("prediction"):
            raise ValueError(f"Raw/report answer mismatch: {report_path} {key}")
        if record.get("prediction_simplified") is None:
            raise ValueError(f"No saved simplified answer in {report_path} {key}")
        simple = str(record["prediction_simplified"])
        golds = record.get("gold_answers", [])
        em, f1 = metrics_for(simple, golds)
        details.append({"sample_id": key[0], "qid": key[1], "category": record.get("category"),
                        "prediction_raw": record.get("prediction"), "prediction_simplified": simple,
                        "gold_answers": golds, "em": em, "f1": f1})
    return report_path, details


def run() -> tuple[list[dict], list[dict]]:
    summaries, all_details = [], []
    for benchmark in ("locomo", "mab-lme"):
        expected = 1540 if benchmark == "locomo" else 300
        for group, registry in (("rag", RAG_REGISTRY), ("memory", MEMORY_REGISTRY)):
            for method, prediction_path in registry_rows(registry, benchmark):
                if not prediction_path.is_absolute():
                    prediction_path = RESULTS / prediction_path
                simplified_path, details = (rescore_rag(benchmark, method, prediction_path) if group == "rag"
                                            else rescore_memory(benchmark, prediction_path))
                if len(details) != expected:
                    raise ValueError(f"{benchmark}/{method}: expected {expected} rows, got {len(details)}")
                em = mean(row["em"] for row in details)
                f1 = mean(row["f1"] for row in details)
                summaries.append({"group": group, "benchmark": benchmark, "method": method, "n": len(details),
                                  "em": em, "f1": f1, "em_percent": 100 * em, "f1_percent": 100 * f1,
                                  "prediction_artifact": str(prediction_path), "simplified_source": str(simplified_path)})
                all_details.append({"group": group, "benchmark": benchmark, "method": method,
                                    "prediction_artifact": str(prediction_path), "simplified_source": str(simplified_path),
                                    "records": details})
    return summaries, all_details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Write new result files; refuses to overwrite existing files")
    args = parser.parse_args()
    summaries, details = run()
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    if not args.write:
        return
    stem = "qwen35_27b_locomo_mab_lme_unified_qa_em_f1_rescore_20261201"
    metrics_path = RESULTS / "metrics" / f"{stem}.json"
    report_path = RESULTS / "reports" / f"{stem}.json"
    csv_path = RESULTS / "reports" / f"{stem}.csv"
    outputs = (metrics_path, report_path, csv_path)
    if any(path.exists() for path in outputs):
        raise FileExistsError("Refusing to overwrite: " + ", ".join(str(p) for p in outputs if p.exists()))
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"scorer": str(CODE_ROOT / "src/ragbench/metrics/em_f1.py"),
                "scorer_function": "best_score", "simplification": "Reused registered/saved simplified answers; no model calls",
                "eval_environment": sys.executable,
                "results": summaries}
    metrics_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps({"metadata": metadata, "results": details}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["group", "benchmark", "method", "n", "em_percent", "f1_percent", "prediction_artifact", "simplified_source"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in summaries)
    print(f"Wrote {metrics_path}, {report_path}, and {csv_path}")


if __name__ == "__main__":
    main()
