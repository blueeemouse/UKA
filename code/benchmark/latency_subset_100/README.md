# Canonical Stratified Latency Subset (`K = 100`, `seed = 42`)

`manifest.json` defines a locked, reproducible subset of **100 queries per benchmark** (800 queries total across all 8 benchmarks) for fair, low-variance online inference latency evaluation across all 22 methods:

| Benchmark | Total `N` | Selected `K` | Stratification |
|---|---:|---:|---|
| `hotpotqa` | 1,000 | 100 | Uniform random without replacement (`seed=42`) |
| `twowikimultihopqa` | 1,000 | 100 | Uniform random without replacement (`seed=42`) |
| `nq_rear` | 1,000 | 100 | Uniform random without replacement (`seed=42`) |
| `graphrag_bench_medical` | 1,000 | 100 | Uniform random without replacement (`seed=42`) |
| `graphrag_bench_novel` | 1,000 | 100 | Proportional by question type (`Fact Retrieval: 49`, `Complex Reasoning: 30`, `Contextual Summarize: 18`, `Creative Generation: 3`) |
| `msrs_story` | 260 | 100 | Uniform random without replacement (`seed=42`) |
| `locomo` | 1,540 (10 convs) | 100 | 10 Qs/conversation, stratified by category (`C1: 17`, `C2: 20`, `C3: 6`, `C4: 57`) |
| `mab_lme` | 300 (5 sessions) | 100 | 20 uniform random Qs/session |

## Usage

Run the unified latency benchmark script (default: 3 independent serial repeats, round-robin across benchmarks within each method, auto-aggregates `summary.csv` and `summary.md`):

```bash
python utils/eval/run_latency_benchmark.py \
  --methods naive_rag rerank_rag \
  --benchmarks hotpotqa twowikimultihopqa \
  --user-config configs/user.yaml \
  --output-dir ./results/latency_100_3x
```

Or run any single `(method, benchmark)` directly by setting `UKA_SUBSET_MANIFEST`:

```bash
UKA_SUBSET_MANIFEST=benchmark/latency_subset_100/manifest.json \
  python run.py --method naive_rag --benchmark hotpotqa
```

For conversational benchmarks (`locomo`, `mab_lme`), all conversation turns/documents are preserved intact so pre-built memory snapshots remain 100% compatible, while only the selected `qa_items` are evaluated.
