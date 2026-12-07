# Machine configuration and method services

Use one local file for machine-specific settings:

```bash
cp configs/user.example.yaml configs/user.yaml
# Edit configs/user.yaml
python run.py --method naive_rag --benchmark hotpotqa --dry-run
python run.py --method naive_rag --benchmark hotpotqa
```

`configs/user.yaml` is ignored by Git. `run.py` detects it automatically; use
`--user-config PATH` to select a different local file. The dispatcher creates a
temporary copy of the repository configs, applies machine settings there, and
passes the resolved experiment config to the selected runner. This keeps local
paths and endpoints out of the shared experiment protocol files. The original
YAMLs remain the source of method parameters, sample ranges, and corpus scope.

## Machine settings

| Setting | Purpose |
|---|---|
| `paths.output_dir` | Predictions, metrics, traces, workspaces, and default fresh-memory state. |
| `paths.data_root`, `paths.model_root` | Root directories for datasets and local model/tokenizer files. Relative dataset/model values are resolved under these roots. |
| `datasets.<benchmark>` | Optional dataset-specific paths relative to `paths.data_root`, or absolute paths; supports `path`, `root`, and `corpus_path` fields. |
| `datasets.instructrag` | InstructRAG's distinct dataset path schema. |
| `models.llm` | Model identifier served by the configured general LLM endpoint. |
| `models.memory_llm` | MemGPT memory/controller model identifier. |
| `models.embedding`, `models.reranker` | Local SentenceTransformer and CrossEncoder paths. Rerank RAG continues to load its CrossEncoder. |
| `models.checkpoints.{reasonrag,search_r1,stepsearch}` | Local policy checkpoint/tokenizer paths used by training-based agentic RAG. |
| `models.methods.{reasonrag,search_r1,stepsearch}` | Model identifiers served by each method-specific remote policy endpoint. |
| `services.llm_base_url` | General OpenAI-compatible LLM endpoint. |
| `services.methods.<method>` | Dedicated endpoint for a separately served ReasonRAG, Search-R1, or StepSearch policy. |
| `services.config_overrides` | Per-method database or service fields, keyed by config path relative to `configs/`. |
| `services.drag_embedding_url`, `memory_embedding_base_url`, `letta_base_url` | DRAG E5, memory embedding, and Letta REST endpoints. |
| `devices.embedding`, `devices.reranker`, `devices.method` | Local compute device for embedding, CrossEncoder, or a method-specific local component (`cpu`, `cuda:0`, etc.). These do not select GPUs on a remote LLM server. |
| `artifacts.raptor_cache_dir`, `raptor_numba_cache_dir`, `raptor_tiktoken_cache_dir`, `raptor_manifests`, `hf_cache_dir`, `graphrag_workspace_root`, `memory_state_dir`, `nltk_data_dir` | Local reusable indexes, trees, workspaces, Hugging Face cache, and memory state. Relative values use the output root, except `hf_cache_dir`, which uses the model root. |
| `paths.method_repos`, `graphrag_prompt_dir` | External method checkout and GraphRAG prompt directory. |

For a less common machine-specific field, `overrides` can patch a value in the
copied config tree without changing the shared file. Keys are relative to
`configs/`, for example:

```yaml
overrides:
  methods/zep.yaml:
    config:
      neo4j_uri: bolt://127.0.0.1:7687
```

Use `services.config_overrides` for per-method service endpoints and keep
`overrides` for other local-only path values.

Dataset entries may be a path string (sets `config.path`) or a mapping. For
example, NQ-REAR needs both its question file and shared corpus:

```yaml
datasets:
  nq_rear:
    path: /data/HippoRAG2/nq_rear.json
    corpus_path: /data/HippoRAG2/nq_rear_corpus.json
```

The InstructRAG suite uses the checked-in
`configs/experiments/instructrag_suite.example.yaml` template by default. Its
model, repository, demonstrations, and dataset paths are overlaid from
`configs/user.yaml`; no separate per-machine experiment file is required. A
custom `--config` remains available for protocol changes.

## External model and method services

The LLM endpoint is started separately and may run on another host. Set its
reachable URL and served model identifier in the machine config. `run.py
--dry-run` prints the resolved command; it does not start services, verify model
availability, or install dependencies.

DRAG requires the E5 embedding HTTP service at `services.drag_embedding_url`.
GraphRAG requires its method environment and reachable LLM/embedding endpoints;
indexing writes to `artifacts.graphrag_workspace_root`. RAPTOR uses embedding
and LLM endpoints and either loads a compatible tree from the configured
manifest/cache or builds a tree under `artifacts.raptor_cache_dir`. RAT uses the
LLM endpoint and local embedding device; its retrieval loop runs inside the
benchmark runner. Setup and protocol details remain in the corresponding
`docs/method_notes/*.md` files and `envs/README.md`.

## MemGPT / Letta and Docker

Letta is a separate REST service, not the LLM endpoint. The setup instructions
in `envs/README.md` document the Letta Python environment, `pgvector/pgvector:pg16`
Docker image, PostgreSQL initialization, the `LETTA_PG_URI`, and the Letta server
command. The embedding HTTP service is documented there as well. Set
`services.letta_base_url` and `services.memory_embedding_base_url` in the
machine config, then start the services separately before running MemGPT.
Historical Docker data mounts in the method notes should be changed to a local
persistent directory on a new host; the benchmark runner does not start or stop
Docker containers.
