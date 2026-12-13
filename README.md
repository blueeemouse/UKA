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
│   ├── run_*.py                 # shared runners and compatibility entry points
│   ├── _*.py                    # shared runner/config helpers
│   ├── eval_*.py                # prediction scoring and evaluation utilities
│   ├── prepare_data/            # data preparation helpers
│   └── services/                # example model/service startup scripts
├── src/ragbench/
│   ├── methods/<method>/        # method implementations and dedicated runners
│   ├── data/                    # benchmark loaders
│   └── pipelines/               # shared benchmark execution
├── third_party/                 # pinned or vendored upstream code
├── docs/                        # runner, portability, setup, and method notes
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

## Models, environments, and external services

`run.py` does not start model servers or databases. Configure the LLM endpoint in `configs/user.yaml`, start it separately, and then run the experiment. Scripts in [`scripts/services/`](scripts/services/) are examples for launching local model servers; their paths, devices, and ports may need adjustment. Method-specific requirements, including Docker and database services, are documented in [`envs/README.md`](envs/README.md), [`docs/portability_and_services.md`](docs/portability_and_services.md), and [`docs/method_notes/`](docs/method_notes/).

The Python package supports Python 3.11. For a basic environment, see `envs/README.md` and `pyproject.toml`; methods with conflicting or specialized dependencies have separate environment instructions. Reranking methods require the configured CrossEncoder model to be available. Keep dataset, model, cache, and checkpoint paths in YAML rather than editing runner source files.

## Outputs

Runs write predictions, metrics, logs, and method-specific artifacts to the configured output location. The example currently defaults to `./results`, which is a local runtime directory ignored by git; set `paths.output_dir` in `configs/user.yaml` to store outputs elsewhere. No `results/` files are tracked in this repository. To compare results, use the run ID printed by the CLI and the corresponding metrics file; method notes describe any extra scoring or postprocessing required for a benchmark.

## Runner organization

Method implementations and dedicated runners are grouped under `src/ragbench/methods/<method>/`. Some document-QA routes use the shared adapters `scripts/run_rag.py` or `scripts/run_document_qa_memory.py`; older script and module paths are retained as compatibility entry points. Some standalone utilities and research scripts are not registered by `run.py`; check the method notes and experiment configs before treating one as obsolete. MAGMA and Memory-R2 are registered for LoCoMo, MAB-LME and the six document-QA benchmarks; see their method notes for model and service requirements.

For supported routes and configuration resolution, see [`docs/unified_runner.md`](docs/unified_runner.md). For a concrete method's implementation and service requirements, see its note in [`docs/method_notes/`](docs/method_notes/).
