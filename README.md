# LLM-KnowledgeArena

A unified benchmarking framework for evaluating RAG, agentic RAG, and LLM memory methods across document-QA and long-term conversational benchmarks through a single entry point (`code/run.py`).

## Repository Structure

```text
.
├── README.md                     # Top-level overview and usage guide
├── technical_report.pdf          # [Reserved] Technical report (placed at root)
└── code/
    ├── run.py                    # Unified CLI entry point
    ├── pyproject.toml            # Package metadata and editable install config
    ├── envs/                     # Per-method environment setup guide and lock files
    ├── benchmark/                # Dataset loaders and preparation helpers
    ├── methods/                  # Per-method implementations, runners, and vendored upstream `src/`
    │   ├── <method>/             # Method adapter and `run_*.py` entry points
    │   │   └── src/              # Vendored upstream source code (when required)
    │   └── common/               # Shared helpers across method families
    ├── configs/                  # Dataset, experiment, method, model, and user configs
    ├── utils/                    # Shared core types, LLM clients, retrievers, pipelines, metrics, runners, eval, services
    └── models/                   # Placeholder directory for local model weights (not committed)
        ├── 7b/
        └── 27b/
```

## Supported Benchmarks & Methods

- **Document QA (6):** `hotpotqa`, `nq_rear`, `twowikimultihopqa`, `graphrag_bench_medical`, `graphrag_bench_novel`, `msrs_story`
- **Conversational Memory (2):** `locomo`, `mab_lme`
- **Methods (32):**
  - *Non-Agentic RAG (7):* `naive_rag`, `subquery_rag`, `rerank_rag`, `graphrag`, `raptor`, `instructrag`, `rat`
  - *Agentic RAG (5):* `adaptive_rag`, `reasonrag`, `drag`, `search_r1`, `stepsearch`
  - *Non-Agentic LMEM (4):* `memochat`, `zep`, `memorybank`, `memoryos`
  - *Agentic LMEM (6):* `mem0`, `mem0_g`, `memgpt`, `amem`, `magma`, `memory_r2`
  - *Controlled Variants / Instances (10):* `tcr`, `tcr_amem_prompt`, `tcr_no_link`, `tcr_no_link_per_query`, `ssr`, `rsr`, `rsr_truncate`, `ir_pr`, `ir_fr`, `efs`

## Installation

### Requirements

- Python 3.10–3.12 (each method group uses an isolated `uv` virtual environment)
- An OpenAI-compatible LLM endpoint (e.g., vLLM; launch helpers in `code/utils/services/`)
- Neo4j (for `mem0_g` and `zep`)
- PostgreSQL with `pgvector` and Letta server (for `memgpt`)

### Setup

Clone the repository (all third-party method sources are vendored directly under `code/methods/<method>/src/`, so no git submodules are needed):

```bash
git clone https://github.com/blueeemouse/UKA.git
cd UKA/code
```

Follow [`code/envs/README.md`](code/envs/README.md) to create the virtual environment for the method(s) you want to run, download required models/resources (e.g., under `code/models/7b` and `code/models/27b`), and start any external services.

## Configuration

The eight benchmark datasets, including the converted MemoryAgentBench LongMemEval-S JSONL, are included under `code/benchmark`. From `code/`, copy the local machine template and configure your model paths, devices, and service endpoints:

```bash
cp configs/user.example.yaml configs/user.yaml
```

Key fields in `configs/user.yaml` (ignored by Git):
- `paths.data_root`, `paths.model_root`, `paths.output_dir`: base directories for benchmarks, models, and outputs.
- `datasets.<name>`: per-benchmark path overrides (e.g., `twowikimultihopqa`, `nq_rear`, `locomo`, `mab_lme`).
- `models.llm`, `models.memory_llm`, `models.embedding`, `models.reranker`: local model names or paths.
- `services.llm_base_url`, `services.memory_llm_base_url`, `services.graphrag_embedding_base_url`, `services.config_overrides`: OpenAI-compatible LLM/embedding endpoints and Neo4j/Letta service URLs.
- `devices.embedding`: device for local embedding models (e.g., `cuda` or `cpu`).

### Preparing `mab_lme`

The converted `mab_lme` JSONL is included. To convert another locally saved MemoryAgentBench `datasets.Dataset`, use:

```bash
python benchmark/convert_memoryagentbench_longmemeval_s.py \
  --input /path/to/saved_memoryagentbench_dataset \
  --output /path/to/MemoryAgentBench/data/longmemeval_s.jsonl
```

Then set `datasets.mab_lme.path` in `configs/user.yaml`.

## Quick Start

Start your LLM endpoint (and any method-specific service such as Neo4j, Letta, or the local embedding server under `code/utils/services/`), then run from `code/` using the corresponding method's virtual environment:

```bash
python run.py --method <method> --benchmark <benchmark>
```

Example:

```bash
.venv-raptor/bin/python run.py --method naive_rag --benchmark twowikimultihopqa
```

Common `run.py` options:
- `--list`: list all supported `(method, benchmark)` routes.
- `--dry-run`: print the resolved underlying command without executing it.
- `--show-config`: print the merged experiment and `user.yaml` configuration.
- `--user-config /path/to/user.yaml`: override the default `configs/user.yaml` path.
- `--config /path/to/experiment.yaml`: override the default experiment config for the route.
- Any extra flags (such as `--n-samples 50`, `--output-dir ...`, `--run-id ...`, `--device cuda`, `--fresh-memory`) are forwarded directly to the underlying method entry script.

## Outputs & Evaluation

Predictions (`predictions/*.jsonl`), traces (`traces/*.jsonl`), metrics (`metrics/*.json`), and run configs (`logs/*.config.json`) are written under `paths.output_dir` (defaults to `./results`).

- **Document QA metrics**: standard SQuAD/HotpotQA EM & token F1 (`code/utils/metrics/em_f1.py`) and long-form ROUGE-L (`code/utils/metrics/long_form.py`, used for `msrs_story` and `graphrag_bench_*`) are computed automatically during each run.
- **Memory benchmark EM / F1** (with optional LLM answer simplification):
  ```bash
  python utils/eval/eval_memory_predictions.py \
    --benchmark locomo \
    --predictions /path/to/predictions.jsonl \
    --output-dir ./results \
    --simplify --simplify-base-url http://127.0.0.1:8001/v1 --simplify-model /path/to/Qwen2.5-7B-Instruct
  ```
- **LLM-as-a-Judge**:
  ```bash
  python utils/eval/eval_llm_judge.py --help
  ```
