# Portability, configuration, and external services

This repository has experiment configurations and a `run.py` dispatcher, but it
does not yet have a complete machine-independent configuration layer. Before
running an experiment on a new machine, check the selected dataset YAML, method
YAML, model files, output paths, and any required service endpoints.

## What `configs/user.yaml` currently controls

Copy `configs/user.example.yaml` to `configs/user.yaml` and provide local paths
and endpoints. The dispatcher currently applies only a subset of those values:

| User setting | Applied to | Current limitation |
|---|---|---|
| `paths.output_dir` | all routes that accept `--output-dir` | Does not relocate method artifacts or caches whose paths are embedded in a method config. |
| `paths.data_root` | MemGPT document-QA routes | Other methods and conversation datasets still use their dataset/experiment config or runner arguments. |
| `models.llm`, `services.llm_base_url`, `models.embedding` | four classic RAG methods and advanced RAG methods | Does not override every model or embedding field in every method configuration. |
| `services.drag_embedding_url` | DRAG | DRAG still needs its embedding service running and reachable. |
| MemGPT model/service values | MemGPT routes | `letta_base_url` is for the Letta REST server, not the LLM endpoint. |

Therefore, editing only `configs/user.yaml` is not sufficient for every route
today. Treat the selected `configs/experiments/*.yaml` and `configs/datasets/*.yaml`
as part of the machine setup when they contain local paths. Do not edit shared
experiment parameters just to change a machine path without recording that
change; a future configuration-layer improvement should separate portable
experiment protocol from local paths and endpoints.

Known path-bearing files include:

* `configs/datasets/*.yaml`: dataset parquet/JSON files and shared corpus roots.
* `configs/experiments/rag.yaml`: LLM, embedding, reranker and output paths.
* `configs/experiments/advanced_rag.yaml`: DRAG checkout/embedding model,
  RAPTOR tree cache and optional manifests, GraphRAG workspace/prompt paths,
  model settings and output path.
* Other method experiment YAMLs: model snapshots, memory snapshots and
  method-specific artifacts. Search the selected config for `/raid5/`, `/home/`,
  `/mnt/`, or `127.0.0.1` before running on another host.

## Services and method environments

The model server is external to the benchmark runner. Start it separately and
set the endpoint/model in the runner's supported overrides or selected
experiment YAML. The serving host may be a different machine; in that case,
use its reachable address instead of `127.0.0.1`.

| Method family | Extra runtime requirement | Setup notes |
|---|---|---|
| Naive RAG, Rerank RAG, SubQuery RAG, Adaptive-RAG | Dense embedding model; Rerank additionally loads a local CrossEncoder checkpoint | See `docs/method_notes/naive_rag.md`, `rerank_rag.md`, `subquery_rag.md`, and `adaptive_rag.md`. The reranker is not an HTTP service; its model path and device must be available to the runner. |
| DRAG | E5 embedding HTTP service | See `configs/experiments/advanced_rag.yaml` and `docs/method_notes/drag_hotpotqa_smoke.md`; configure the service endpoint and ensure the service has the expected E5 model. |
| Microsoft GraphRAG | GraphRAG-specific Python environment and reachable embedding endpoint; indexing also calls the configured LLM service | See `docs/method_notes/graphrag_ms.md` and the GraphRAG section in `envs/README.md`. Indexing can be expensive and creates workspaces, so configure storage before launching. |
| RAPTOR | RAPTOR-specific Python environment and embedding/LLM endpoints; tree cache or a compatible manifest for reuse | See `docs/method_notes/raptor.md` and `envs/README.md`. If no compatible tree is available, the runner builds one and writes to the configured cache. |
| RAT | Dense embedding model and LLM endpoint; index lifecycle follows corpus scope | See `docs/method_notes/rat.md` and `configs/experiments/advanced_rag.yaml`. RAT performs iterative retrieval; it does not require a separate retrieval server. |
| MemGPT / Letta-based methods | Letta REST service; PostgreSQL/pgvector Docker container for the documented setup | See the Letta section in `envs/README.md` and the relevant `docs/method_notes/letta*.md`. These services are separate from the LLM server. |
| Other memory methods | Varies: some use Neo4j, FalkorDB, PostgreSQL, or additional model services | Follow the matching `docs/method_notes/*.md`; the setup is method-specific and is not launched by `run.py`. |

`run.py --dry-run` only prints the selected runner command. It does not install
dependencies, validate that models or datasets exist, probe endpoints, start
Docker containers, or build indexes/trees. Before a representative run, prepare
the method environment and services, inspect the dry-run command, then perform
a small-sample execution with the chosen output and cache directories.

## Open-source readiness gaps

The method notes contain historical commands and local-machine evidence, but
some still use paths such as `/raid5/...` and machine-specific ports. The
environment guide also includes legacy machine-specific examples. These are
useful provenance, not copy-paste installation instructions for a fresh host.
Before publishing a reproducibility release, the remaining work is to:

1. Make dataset and output roots configurable consistently across all runners.
2. Move machine-local model, cache, manifest, workspace, and service settings
   out of shared experiment protocol YAMLs, or document their exact override
   mechanism per runner.
3. Replace historical absolute paths in the active setup instructions with
   repository-relative paths, environment variables, or clearly marked local
   placeholders.
4. Provide service startup instructions for each supported method, including
   Docker image/version, ports, persistent data mount, health check, and
   shutdown/cleanup guidance where applicable.
5. State the Python environment and pinned dependency file for every route in
   `run.py --list`.

