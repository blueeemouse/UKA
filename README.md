# LLM-KnowledgeArena

A unified benchmarking framework for evaluating RAG, agentic RAG, and LLM memory methods across document-QA and long-term conversational benchmarks through a single entry point (`code/run.py`).

## Repository Structure

```text
.
├── README.md                     # Top-level overview
├── technical_report.pdf          # [Reserved] Technical report (placed at root)
└── code/
    ├── run.py                    # Unified CLI entry point
    ├── pyproject.toml            # Package metadata and tool configuration
    ├── envs/                     # Per-method environment setup guide and lock files
    ├── benchmark/                # Dataset loaders and preparation helpers
    ├── methods/                  # Per-method implementations, runners, and vendored upstream `src/`
    │   ├── <method>/             # Method adapter and `run_*.py` entry points
    │   │   └── src/              # Upstream source code (for methods with external source deps)
    │   └── common/               # Shared helpers across method families
    ├── configs/                  # Dataset, experiment, method, model, and user configs
    ├── utils/                    # Shared core types, LLM clients, retrievers, pipelines, metrics, runners, eval, services
    ├── models/                   # Placeholder directory for local model weights (not committed)
    │   ├── 7b/
    │   └── 27b/
    ├── docs/                     # Detailed usage, services, and evaluation guides
    └── tests/                    # Unit and integration tests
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
- An OpenAI-compatible LLM endpoint (e.g., vLLM; see `code/utils/services/`)
- Neo4j (for `mem0_g` and `zep`)
- PostgreSQL with `pgvector` and Letta server (for `memgpt`)

### Setup

Clone the repository (all third-party method sources are vendored directly under `code/methods/<method>/src/`, so no git submodules are needed):

```bash
git clone https://github.com/blueeemouse/UKA.git
cd UKA/code
```

Upstream sources required by individual methods are placed directly inside `code/methods/<method>/src/`. Follow [`code/envs/README.md`](code/envs/README.md) to create the virtual environment for the method(s) you want to run, download required models/resources (e.g. under `code/models/7b` and `code/models/27b`), and start any external services.

## Configuration

Copy the local machine template and fill in your dataset paths, model paths, devices, and service endpoints:

```bash
cp configs/user.example.yaml configs/user.yaml
```

See [`code/docs/portability_and_services.md`](code/docs/portability_and_services.md) for all available fields and override rules.

### Preparing `mab_lme`

If you do not already have the `mab_lme` (MemoryAgentBench LongMemEval-S) JSONL file, convert a locally saved MemoryAgentBench `datasets.Dataset` with:

```bash
python benchmark/convert_memoryagentbench_longmemeval_s.py \
  --input /path/to/saved_memoryagentbench_dataset \
  --output /path/to/MemoryAgentBench/data/longmemeval_s.jsonl
```

Then set `datasets.mab_lme.path` in `configs/user.yaml`.

## Quick Start

Start your LLM endpoint (and any method-specific service such as Neo4j or the embedding server), then run using the corresponding method's virtual environment:

```bash
python run.py --method <method> --benchmark <benchmark>
```

Example:

```bash
.venv-raptor/bin/python run.py --method naive_rag --benchmark twowikimultihopqa
```

- List all supported combinations: `python run.py --list`
- Use a custom local config path: pass `--user-config /path/to/user.yaml`

For optional flags (such as `--config`, `--n-samples`, `--show-config`, `--dry-run`, `--fresh-memory`), see [`code/docs/unified_runner.md`](code/docs/unified_runner.md).

## Outputs & Evaluation

Predictions, metrics, traces, and method artifacts are written to `paths.output_dir` (defaults to `./results`). For lexical, semantic, and LLM-judge evaluation scripts and output schemas, see [`code/docs/evaluation.md`](code/docs/evaluation.md).

## Documentation

- [`code/envs/README.md`](code/envs/README.md): Virtual environment setup, version lock files, and model/resource preparation.
- [`code/docs/unified_runner.md`](code/docs/unified_runner.md): Supported `run.py` options and benchmark/method notes.
- [`code/docs/portability_and_services.md`](code/docs/portability_and_services.md): `configs/user.yaml` fields and external service setup.
- [`code/docs/evaluation.md`](code/docs/evaluation.md): Lexical, semantic, and LLM-judge evaluation protocols and trace/metrics schema.
