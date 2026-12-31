#!/usr/bin/env python3
"""Portable online-inference latency benchmark runner and aggregator.

Runs selected methods across benchmarks on a locked stratified subset (default:
``benchmark/latency_subset_100/manifest.json``) for ``--reps`` independent
serial repeats (default: 3), using round-robin scheduling within each method
(rep 1 across all benchmarks -> rep 2 -> rep 3) to avoid prefix-cache bias and
smooth short-term system variance.

Usage (from ``code/``):
    python utils/eval/run_latency_benchmark.py \\
        --methods naive_rag rerank_rag \\
        --benchmarks hotpotqa twowikimultihopqa \\
        --user-config configs/user.yaml \\
        --output-dir ./results/latency_100_3x

To only regenerate ``summary.csv`` and ``summary.md`` from existing runs:
    python utils/eval/run_latency_benchmark.py \\
        --output-dir ./results/latency_100_3x --summarize-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BENCHMARKS = [
    "hotpotqa",
    "twowikimultihopqa",
    "nq_rear",
    "graphrag_bench_medical",
    "graphrag_bench_novel",
    "msrs_story",
    "locomo",
    "mab_lme",
]

DEFAULT_METHODS = [
    "naive_rag", "subquery_rag", "rerank_rag", "graphrag", "raptor", "instructrag", "rat",
    "adaptive_rag", "reasonrag", "drag", "search_r1", "stepsearch",
    "memochat", "zep", "memorybank", "memoryos",
    "mem0", "mem0_g", "memgpt", "amem", "magma", "memory_r2",
]


def extract_latency_s(metrics_path: Path) -> float | None:
    """Extract mean per-query online inference latency (seconds) from metrics JSON."""
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    for key in (
        "inference_latency_avg_ms",
        "avg_latency_ms",
        "mean_latency_ms",
        "latency_ms_mean",
        "online_latency_ms_mean",
        "avg_query_latency_ms",
    ):
        if data.get(key) is not None:
            return float(data[key]) / 1000.0
    for key in ("avg_latency_s", "mean_latency_s", "latency_s_mean"):
        if data.get(key) is not None:
            return float(data[key])
    if data.get("latency_ms_total") is not None and data.get("n_samples"):
        return float(data["latency_ms_total"]) / float(data["n_samples"]) / 1000.0
    return None


def summarize_results(out_root: Path, methods: list[str], benchmarks: list[str], reps: int) -> None:
    runs_root = out_root / "runs"
    rows: list[dict[str, object]] = []
    rep_fields = [f"rep{r}_s" for r in range(1, reps + 1)]

    for method in methods:
        for bench in benchmarks:
            vals: list[float | None] = []
            for rep in range(1, reps + 1):
                mdir = runs_root / method / bench / f"rep{rep}" / "metrics"
                if not mdir.is_dir():
                    vals.append(None)
                    continue
                files = sorted(mdir.glob("*.json"))
                vals.append(extract_latency_s(files[-1]) if files else None)
            valid = [v for v in vals if v is not None]
            mean_v = statistics.mean(valid) if valid else None
            std_v = statistics.stdev(valid) if len(valid) >= 2 else (0.0 if len(valid) == 1 else None)
            row: dict[str, object] = {"method": method, "benchmark": bench}
            for idx, field in enumerate(rep_fields):
                row[field] = vals[idx]
            row["mean_s"] = mean_v
            row["std_s"] = std_v
            row["n_reps"] = len(valid)
            rows.append(row)

    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(
            fout, fieldnames=["method", "benchmark", *rep_fields, "mean_s", "std_s", "n_reps"]
        )
        writer.writeheader()
        writer.writerows(rows)

    by_key = {(r["method"], r["benchmark"]): r for r in rows}
    md_lines = [
        f"# Online Inference Latency Summary ({reps} Repeats)",
        "",
        "Unit: seconds/query (`mean ± std` across independent serial repeats).",
        "",
        "| Method | " + " | ".join(benchmarks) + " |",
        "|---|" + "|".join(["---:"] * len(benchmarks)) + "|",
    ]
    for method in methods:
        cells = []
        for bench in benchmarks:
            r = by_key[(method, bench)]
            if r["mean_s"] is None:
                cells.append("—")
            else:
                cells.append(f"{r['mean_s']:.3f} ± {r['std_s']:.3f}")
        md_lines.append(f"| `{method}` | " + " | ".join(cells) + " |")

    md_path = out_root / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument(
        "--subset",
        default="benchmark/latency_subset_100/manifest.json",
        help="Path to subset manifest JSON (relative to code/ or absolute).",
    )
    parser.add_argument("--user-config", default="configs/user.yaml")
    parser.add_argument("--output-dir", default="./results/latency_100_3x")
    parser.add_argument("--python", default=sys.executable, help="Python executable for invoking run.py")
    parser.add_argument("--snapshot-mode", choices=["off", "save", "load", "save_or_load"], default="off")
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = (CODE_ROOT / out_root).resolve()

    if args.summarize_only:
        summarize_results(out_root, args.methods, args.benchmarks, args.reps)
        return

    env = os.environ.copy()
    env["UKA_SUBSET_MANIFEST"] = args.subset
    if args.snapshot_mode != "off":
        env["UKA_SNAPSHOT_MODE"] = args.snapshot_mode
        if args.snapshot_dir:
            env["UKA_SNAPSHOT_DIR"] = args.snapshot_dir

    for method in args.methods:
        for rep in range(1, args.reps + 1):
            for benchmark in args.benchmarks:
                run_dir = out_root / "runs" / method / benchmark / f"rep{rep}"
                metrics_dir = run_dir / "metrics"
                if metrics_dir.is_dir() and any(metrics_dir.glob("*.json")):
                    print(f"[SKIP] {method} / {benchmark} / rep{rep} already completed", flush=True)
                    continue
                run_id = f"lat__{method}__{benchmark}__rep{rep}"
                cmd = [
                    args.python,
                    "run.py",
                    "--method", method,
                    "--benchmark", benchmark,
                    "--user-config", args.user_config,
                    "--output-dir", str(run_dir),
                    *([] if method == "instructrag" else ["--run-id", run_id]),
                ]
                if args.dry_run:
                    print(f"[DRY-RUN] {' '.join(cmd)}", flush=True)
                    continue
                print(f"[START] rep{rep} {method} / {benchmark}", flush=True)
                t0 = time.perf_counter()
                res = subprocess.run(cmd, cwd=str(CODE_ROOT), env=env)
                dt = time.perf_counter() - t0
                if res.returncode != 0:
                    print(f"[ERROR] rep{rep} {method} / {benchmark} failed (rc={res.returncode}, {dt:.1f}s)", flush=True)
                else:
                    print(f"[DONE]  rep{rep} {method} / {benchmark} ({dt:.1f}s)", flush=True)

    if not args.dry_run:
        summarize_results(out_root, args.methods, args.benchmarks, args.reps)


if __name__ == "__main__":
    main()
