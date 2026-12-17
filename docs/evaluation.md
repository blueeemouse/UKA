# Evaluation, Re-scoring, and Metrics Schema

This document describes the post-hoc LLM-judge evaluation and common trace/metrics fields produced by the runners.

## Unified LLM Judge

All eight benchmarks use the same `unified_llm_score_v1` rubric. The judge assigns an integer from 1 to 5; each score is normalized as `(raw_score - 1) / 4` and reported on a 0–100 scale. MSRS reference summaries are treated as complementary; other benchmark references are alternative answers. LoCoMo defaults to categories 1–4.

For a single prediction file:

```bash
python scripts/eval/eval_llm_judge.py \
  --benchmark graphrag_bench_medical \
  --predictions /path/to/predictions.jsonl \
  --output results/llm_judge/graphrag_medical.jsonl \
  --base-url http://127.0.0.1:8014/v1
```

For multiple methods or benchmarks, use `scripts/eval/run_llm_judge_suite.py --manifest configs/llm_judge_suite.example.yaml` after setting prediction paths in the manifest. Both commands accept the judge model and endpoint as arguments.

## Trace and Overhead Metrics Schema

Each run separates overhead into two wall-clock stages:

- **prepare**: building or loading indexes, memory stores, graphs, or other state.
- **inference**: per-query retrieval and answer generation.

### Per-Query Trace

Each completed query writes a JSONL trace record containing at least:

```json
{
  "sample_id": "...",
  "qid": "...",
  "token_usage": {
    "prompt_tokens": 123,
    "completion_tokens": 45
  },
  "latency_ms": 678.9
}
```

- `token_usage` aggregates all LLM tokens attributed to the query during inference (including internal retrieval, rewriting, or planning calls).
- `latency_ms` is end-to-end wall-clock query latency.
- Method-specific diagnostics (e.g., graph search timings or node/edge counts) are stored under `extra` without replacing common fields.

### Run-Level Metrics

Benchmark runners report aggregated prepare and inference overhead in the run metrics JSON:

```json
{
  "prepare_latency_total_ms": 1000.0,
  "prepare_latency_avg_ms": 1000.0,
  "prepare_prompt_tokens_total": 10000,
  "prepare_completion_tokens_total": 3000,
  "prepare_total_tokens": 13000,
  "inference_latency_total_ms": 5000.0,
  "inference_latency_avg_ms": 500.0,
  "inference_prompt_tokens_total": 4000,
  "inference_completion_tokens_total": 500,
  "inference_total_tokens": 4500
}
```

Methods that perform no LLM calls during `prepare` (e.g., pure dense/BM25 indexing) record `prepare_token_usage_available: true`, `prepare_token_usage_source: "not_applicable"`, and zero prepare tokens—distinct from `prepare_token_usage_available: false`, which indicates unavailable accounting. When loading a prebuilt graph/index state, load time is counted under `prepare_latency_ms`, while query-time graph search LLM calls are counted under `inference`.
