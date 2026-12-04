#!/usr/bin/env python3
"""Re-score saved simplified answers for TCR, RSR, and SSR memory runs."""
from __future__ import annotations

import os

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import mean

ROOT = Path(os.environ.get("UKA_RESULTS_ROOT", Path(__file__).resolve().parents[1] / "results"))
CODE_ROOT = Path(__file__).resolve().parents[1]
SCORER_PATH = CODE_ROOT / "src/ragbench/metrics/em_f1.py"

RUNS = {
    ("TCR (linked A-MEM temporal reader)", "locomo"): "amem_temporal_snapshot_load__locomo__qwen25-7b__llm8008__seed42__top10__20261008",
    ("TCR (linked A-MEM temporal reader)", "mab_lme"): "amem_temporal_snapshot_load__mab_lme__qwen25-7b__llm8008__seed42__top10__20261008",
    ("TCR average-direct (No-Link calibrated)", "locomo"): "amem_no_link_temporal_snapshot_build__locomo__qwen25-7b__llm8008__seed42__top10__20260929",
    ("TCR average-direct (No-Link calibrated)", "mab_lme"): "amem_no_link_temporal_snapshot_build__mab_lme__qwen25-7b__llm8008__seed42__top10__20260930",
    ("TCR + A-Mem prompt", "locomo"): "tcr_amem_prompt__locomo__qwen25-7b__llm8005__seed42__top10__20261121",
    ("TCR per-query direct", "locomo"): "tcr_per_query__locomo__qwen25-7b__llm8005__seed42__top10__20261121",
    ("TCR + A-Mem prompt", "mab_lme"): "tcr_amem_prompt__mab_lme__qwen25-7b__llm8005__seed42__top10__20261121",
    ("TCR per-query direct", "mab_lme"): "tcr_per_query__mab_lme__qwen25-7b__llm8005__seed42__top10__20261121",
    ("RSR (Mem0 rerank)", "locomo"): "mem0_rerank__locomo__qwen25-7b__snapshot-build__8008__20261008",
    ("RSR (Mem0 rerank)", "mab_lme"): "mem0_rerank__mab_lme__qwen2.5-7b-instruct__seed42__top10__20261009-2228",
    ("RSR direct truncation", "locomo"): "mem0_rerank_truncate__locomo__qwen25-7b__snapshot-load__8006__20261120",
    ("RSR direct truncation", "mab_lme"): "mem0_rerank_truncate__mab_lme__qwen25-7b__snapshot-load__8006__20261120",
    ("Rerank RAG reference", "locomo"): "rerank_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260614-1444",
    ("Rerank RAG reference", "mab_lme"): "rerank_rag__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1044",
    ("SSR (MemoryBank score pruning)", "locomo"): "memorybank_score_pruning__locomo__qwen25-7b-instruct__artifact_save_8008_20261008",
    ("SSR (MemoryBank score pruning)", "mab_lme"): "memorybank_score_pruning__mab_lme__qwen25-7b-instruct__top10_rho85_save_8010_20261010",
}


def load_scorer():
    spec = importlib.util.spec_from_file_location("arena_em_f1", SCORER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.best_score


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rescore(best_score):
    results = []
    expected = {"locomo": 1540, "mab_lme": 300}
    for (method, bench), run_id in RUNS.items():
        pred_path = ROOT / "predictions" / f"{run_id}.jsonl"
        source_report = ROOT / "reports" / f"{run_id}.memory_eval.json"
        if not pred_path.is_file() or not source_report.is_file():
            raise FileNotFoundError(f"missing artifact for {method}/{bench}: {pred_path} / {source_report}")
        raw = read_jsonl(pred_path)
        rawmap = {(str(x.get("sample_id")), str(x.get("qid"))): x for x in raw}
        if len(rawmap) != len(raw):
            raise ValueError(f"duplicate sample_id/qid in {pred_path}")
        report = json.loads(source_report.read_text(encoding="utf-8"))
        records = report.get("records")
        if not isinstance(records, list):
            raise ValueError(f"missing records[] in {source_report}")
        details = []
        for rec in records:
            if bench == "locomo" and str(rec.get("category")) not in {"1", "2", "3", "4"}:
                continue
            simple = rec.get("prediction_simplified")
            if simple is None:
                raise ValueError(f"missing saved simplified answer: {source_report} qid={rec.get('qid')}")
            key = (str(rec.get("sample_id")), str(rec.get("qid")))
            src = rawmap.get(key)
            if src is None or str(src.get("prediction") or "") != str(rec.get("prediction") or ""):
                raise ValueError(f"prediction/report mismatch: {pred_path} key={key}")
            gold = rec.get("gold_answers") or src.get("gold_answers") or []
            em, f1 = best_score(str(simple), [str(g) for g in gold])
            details.append({"sample_id": key[0], "qid": key[1], "category": rec.get("category"),
                            "prediction_simplified": simple, "gold_answers": gold, "em": em, "f1": f1})
        if len(details) != expected[bench]:
            raise ValueError(f"{method}/{bench}: expected {expected[bench]} records, got {len(details)}")
        em, f1 = mean(x["em"] for x in details), mean(x["f1"] for x in details)
        results.append({"method": method, "benchmark": bench, "run_id": run_id, "n": len(details),
                        "em": em, "f1": f1, "em_percent": em * 100, "f1_percent": f1 * 100,
                        "source_simplified_report": str(source_report),
                        "prediction_artifact": str(pred_path), "records": details})
    return results


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    ROOT = args.results_root
    results = rescore(load_scorer())
    summary = {"scorer": str(SCORER_PATH),
               "protocol": "best_score over saved prediction_simplified; no answer generation or simplification",
               "results": [{k: v for k, v in r.items() if k != "records"} for r in results]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    outdir = ROOT / "reports" / "rescored_20261201" / "memory_instances"
    outdir.mkdir(parents=True, exist_ok=True)
    for result in results:
        (outdir / f"{result['run_id']}__qa_em_f1_rescore_20261201.json").write_text(
            json.dumps({"scorer": str(SCORER_PATH), **result}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
    metrics_dir = ROOT / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "tcr_rsr_ssr_simplified_qa_em_f1_rescore_20261201_complete_v2.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Detailed reports: {outdir}")
    print(f"Summary: {metrics_dir / 'tcr_rsr_ssr_simplified_qa_em_f1_rescore_20261201_complete_v2.json'}")


if __name__ == "__main__":
    main()
