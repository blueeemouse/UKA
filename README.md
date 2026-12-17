# LLM-KnowledgeArena

A unified benchmarking framework for evaluating RAG, agentic RAG, and LLM memory methods across document-QA and long-term conversational benchmarks through a single entry point (`run.py`).

## Repository Structure

```text
.
├── run.py                  # Unified CLI entry point
├── pyproject.toml          # Package metadata and tool configuration
├── configs/
│   ├── datasets/           # Benchmark definitions and sample splits
│   ├── experiments/        # Method × benchmark experiment configs
│   ├── methods/            # Method default configs
│   ├── models/             # LLM and embedding model configs
│   ├── retrievers/         # Retriever configs
│   └── user.example.yaml   # Template for local paths, devices, and endpoints
├── envs/                   # Per-method environment setup guide and lock files
├── prompts/                # Shared prompt templates (e.g., GraphRAG)
├── scripts/
│   ├── data/               # Dataset conversion helpers
│   ├── eval/               # Lexical, semantic, and LLM-judge evaluation scripts
│   ├── runners/            # Shared execution helpers
│   └── services/           # Example local LLM and embedding server scripts
├── src/ragbench/           # Core framework, methods, data loaders, and pipelines
├── third_party/            # Pinned or vendored upstream repositories
└── docs/                   # Detailed usage, services, and evaluation guides
```

## Supported Benchmarks & Methods

- **Document QA (6):** `hotpotqa`, `nq_rear`, `twowikimultihopqa`, `graphrag_bench_medical`, `graphrag_bench_novel`, `msrs_story`
- **Conversational Memory (2):** `locomo`, `mab_lme`
- **Methods (32):**
  - *Classic & Iterative RAG:* `naive_rag`, `rerank_rag`, `subquery_rag`, `adaptive_rag`, `rat`
  - *Structured / Tree / Graph RAG:* `raptor`, `graphrag`
  - *Agentic & Training-Based RAG:* `drag`, `instructrag`, `reasonrag`, `stepsearch`, `search_r1`
  - *Memory Systems:* `mem0`, `mem0_g`, `amem`, `magma`, `memory_r2`, `memorybank`, `memochat`, `memoryos`, `memgpt`, `zep`
  - *Controlled Variants / Instances:* `tcr`, `tcr_amem_prompt`, `tcr_no_link`, `tcr_no_link_per_query`, `ssr`, `rsr`, `rsr_truncate`, `ir_pr`, `ir_fr`, `efs`

## Installation

### Requirements

- Python 3.10–3.12 (each method group uses an isolated `uv` virtual environment)
- An OpenAI-compatible LLM endpoint (e.g., vLLM; see `scripts/services/`)
- Neo4j (for `mem0_g` and `zep`)
- PostgreSQL with `pgvector` and Letta server (for `memgpt`)

### Setup

Clone the repository with submodules (required for third-party memory methods):

```bash
git clone --recursive https://github.com/blueeemouse/UKA.git
cd UKA
```

Follow [`envs/README.md`](envs/README.md) to create the virtual environment for the method(s) you want to run, download required models/resources, and start any external services.

## Configuration

Copy the local machine template and fill in your dataset paths, model paths, devices, and service endpoints:

```bash
cp configs/user.example.yaml configs/user.yaml
```

See [`docs/portability_and_services.md`](docs/portability_and_services.md) for all available fields and override rules.

### Preparing `mab_lme`

If you do not already have the `mab_lme` (MemoryAgentBench LongMemEval-S) JSONL file, convert a locally saved MemoryAgentBench `datasets.Dataset` with:

```bash
python scripts/data/convert_memoryagentbench_longmemeval_s.py \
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

For optional flags (such as `--config`, `--n-samples`, `--show-config`, `--dry-run`, `--fresh-memory`), see [`docs/unified_runner.md`](docs/unified_runner.md).

## Outputs & Evaluation

Predictions, metrics, traces, and method artifacts are written to `paths.output_dir` (defaults to `./results`). For lexical, semantic, and LLM-judge evaluation scripts and output schemas, see [`docs/evaluation.md`](docs/evaluation.md).

## Documentation

- [`envs/README.md`](envs/README.md): Virtual environment setup, version lock files, and model/resource preparation.
- [`docs/unified_runner.md`](docs/unified_runner.md): Supported `run.py` options and benchmark/method notes.
- [`docs/portability_and_services.md`](docs/portability_and_services.md): `configs/user.yaml` fields and external service setup.
- [`docs/evaluation.md`](docs/evaluation.md): Lexical, semantic, and LLM-judge evaluation protocols and trace/metrics schema.
