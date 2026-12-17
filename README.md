# LLM-KnowledgeArena

This repository contains a unified experiment entry point for the benchmark and method combinations listed by `run.py`. Use `python run.py --list` as the source of truth for currently registered combinations. A script or configuration file that exists in the repository is not necessarily a supported `run.py` route.

## Repository layout

```text
.
├── run.py                       # unified CLI: list, inspect, dry-run, execute
├── configs/
│   ├── datasets/                # benchmark locations and sample/split settings
│   ├── experiments/             # method × benchmark experiment settings
│   ├── methods/                 # method defaults
│   ├── models/                  # LLM and embedding model defaults
│   ├── retrievers/              # retrieval settings
│   ├── user.example.yaml        # editable machine-specific settings template
│   └── user.yaml                # local settings; ignored by git
├── scripts/
│   ├── runners/                 # shared execution and configuration helpers
│   ├── eval/                    # prediction scoring and evaluation utilities
│   ├── data/                    # data preparation helpers
│   └── services/                # example model/service startup scripts
├── src/ragbench/
│   ├── methods/<method>/        # method implementations and dedicated runners
│   ├── data/                    # benchmark loaders
│   └── pipelines/               # shared benchmark execution
├── third_party/                 # pinned or vendored upstream code
├── docs/                        # runner, configuration, services, and evaluation guides
└── envs/                        # method-specific environment notes and files
```

## Configure and run an experiment

The usual run needs two YAML inputs: the selected experiment YAML, which sets method and benchmark parameters, and `configs/user.yaml`, which supplies machine-specific paths, devices, model endpoints, caches, and checkpoints. Dataset, model, and method defaults referenced by the experiment are also loaded by the framework. See [`docs/portability_and_services.md`](docs/portability_and_services.md) for the override rules.

Create the local settings file once, then fill in paths and devices for your machine:

```bash
cp configs/user.example.yaml configs/user.yaml
```

List supported combinations, inspect the merged configuration, then preview the command:

```bash
python run.py --list
python run.py --method naive_rag --benchmark twowikimultihopqa --show-config
python run.py --method naive_rag --benchmark twowikimultihopqa --dry-run
```

After confirming the endpoint and required services are available, execute the run:

```bash
python run.py --method naive_rag --benchmark twowikimultihopqa
```

Use the benchmark and method names printed by `--list`. The CLI also accepts `--user-config PATH` if the local settings file lives elsewhere. `--show-config` prints the resolved settings and command without running inference; `--dry-run` previews execution without launching the runner.

## Prepare MAB-LME

MAB-LME uses the MemoryAgentBench LongMemEval-S subset in JSONL format. If you already have the converted JSONL, configure its path in `configs/user.yaml`. Otherwise, use a Python environment with Hugging Face `datasets` installed to convert a locally saved MemoryAgentBench dataset (a `datasets.Dataset` saved with `save_to_disk`):

```bash
python scripts/data/convert_memoryagentbench_longmemeval_s.py \
  --input /path/to/saved_memoryagentbench_dataset \
  --output /path/to/MemoryAgentBench/data/longmemeval_s.jsonl
```

The converter selects records whose source is `longmemeval_s*`. Set `datasets.mab_lme.path` in `configs/user.yaml` to the output path; see `configs/user.example.yaml` for the complete settings.

## Models, environments, and external services

`run.py` does not start model servers or databases. Configure the LLM endpoint in `configs/user.yaml`, start it separately, and then run the experiment. Scripts in [`scripts/services/`](scripts/services/) are examples for launching local model servers; their paths, devices, and ports may need adjustment. Method-specific requirements, including Docker and database services, are documented in [`envs/README.md`](envs/README.md) and [`docs/portability_and_services.md`](docs/portability_and_services.md).

The Python package supports Python 3.11. For a basic environment, see `envs/README.md` and `pyproject.toml`; methods with conflicting or specialized dependencies have separate environment instructions. Reranking methods require the configured CrossEncoder model to be available. Keep dataset, model, cache, and checkpoint paths in YAML rather than editing runner source files.

## Outputs

Runs write predictions, metrics, logs, and method-specific artifacts to the configured output location. The example currently defaults to `./results`, which is a local runtime directory ignored by git; set `paths.output_dir` in `configs/user.yaml` to store outputs elsewhere. No `results/` files are tracked in this repository. For LLM-judge evaluation protocols, lexical re-scoring scripts, and the common trace/metrics schema, see [`docs/evaluation.md`](docs/evaluation.md).

## Runner organization

Method implementations and dedicated entry points live under `src/ragbench/methods/<method>/`; legacy top-level `scripts/run_*.py` files have been removed and are no longer maintained as compatibility entry points. RAG document-QA entries (classic RAG, DRAG, GraphRAG, RAPTOR, RAT, ReasonRAG, Search-R1, and StepSearch) load benchmark samples via `ragbench.data.benchmark` and execute directly through shared pipelines in `ragbench.pipelines`. Memory methods and instance variants on document-QA benchmarks (e.g., `amem`, `mem0`, `memorybank`, `ssr`, `rsr`) continue to use `scripts/runners/run_document_qa_memory.py`, while Zep retains its dedicated asynchronous runner.

## Documentation

- [`docs/unified_runner.md`](docs/unified_runner.md): supported `run.py` routes and configuration resolution.
- [`docs/portability_and_services.md`](docs/portability_and_services.md): `configs/user.yaml` fields and external model/database services.
- [`docs/evaluation.md`](docs/evaluation.md): LLM-judge protocols, lexical re-scoring, and trace/metrics schema.
- [`envs/README.md`](envs/README.md): Python virtual environments and method-specific dependencies.
