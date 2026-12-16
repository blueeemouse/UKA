# Evaluation, Re-scoring, and Metrics Schema

This document describes the post-hoc LLM-judge evaluation protocols, lexical re-scoring scripts, and common trace/metrics fields produced by the runners.

## LLM-Judge Protocols

LLM-judge evaluation runs as post-processing over saved prediction JSONL files; it does not alter generation, retrieval, or deterministic EM/F1/ROUGE-L scoring.

| Benchmark | Default Evaluator | Output Range |
| --- | --- | --- |
| Original LoCoMo (C1–C4) | LoCoMo-Refined-style binary judge (`locomo_refined_style_judge_v1`); Mem0-style J-score available as diagnostic | `{0, 1}` |
| MAB-LME | MAB/LongMemEval-style binary memory judge | `{0, 1}` |
| HotpotQA / 2WikiMultihopQA / NQ-REAR | Short-QA semantic-match judge | `{0, 1}` |
| MSRS-Story | Reference-based G-Eval relevance judge | raw `1–5`; normalized `[0, 1]` |
| GraphRAG-Bench (Medical / Novel) | Official factuality component (default), or A-RAG-style LLM-Acc | `[0, 1]` |
| Any of the eight benchmarks | `unified_llm_score_v1` (explicit opt-in) | raw `1–5`; normalized `[0, 1]` |

### Cross-Benchmark Unified 1–5 Judge (`unified_llm_score_v1`)

For a common correctness/coverage comparison across all eight benchmark families, `scripts/eval_memory_llm_judge.py` provides `unified_llm_score` (discrete 1–5 rubric, normalized as `(raw_score - 1) / 4`, with raw scores retained per row):

- `5`: fully correct and complete (concise answers allowed)
- `4`: core answer correct and almost complete, minor issue only
- `3`: partially correct, substantial omission or mixed correctness
- `2`: some relevant overlap, mostly incorrect or substantially incomplete
- `1`: incorrect, irrelevant, empty, or materially contradictory

Example invocation against a local OpenAI-compatible judge endpoint (see [`scripts/services/start_qwen25_32b_judge.sh`](../scripts/services/start_qwen25_32b_judge.sh)):

```bash
python scripts/eval_memory_llm_judge.py \
  --benchmark graphrag_bench_medical \
  --predictions /path/to/predictions.jsonl \
  --output results/llm_judge/graphrag_medical_unified.jsonl \
  --judge-protocol unified_llm_score \
  --base-url http://127.0.0.1:8014/v1
```

## Re-scoring Saved Results

The lexical re-scoring scripts under `scripts/` reproduce lexical metrics from saved predictions and answer simplifications without regenerating answers. Set `UKA_RESULTS_ROOT` to your results directory (defaults to `./results`), or pass `--results-root` where supported:

```bash
export UKA_RESULTS_ROOT=/path/to/results
python scripts/rescore_msrs_story_all_gold.py --dry-run
python scripts/rescore_tcr_rsr_ssr.py --dry-run
```

- Inspect `--help` before running without `--dry-run` or with `--write`.
- MSRS-Story re-scoring evaluates each prediction against all available gold references and takes the per-metric maximum.
- LoCoMo and MAB-LME re-scoring uses saved simplified answers with normalized exact match and count-based token F1.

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
