# Machine configuration and method services

Use one local file for machine-specific settings:

```bash
cp configs/user.example.yaml configs/user.yaml
# Edit configs/user.yaml
python run.py --method naive_rag --benchmark hotpotqa --show-config
python run.py --method naive_rag --benchmark hotpotqa
```

The copy is a one-time local setup step, not a per-run step. `configs/user.yaml`
is ignored by Git and detected automatically; use `--user-config PATH` if you
keep it elsewhere. Machine settings are now applied to the loaded YAML objects
in memory; the dispatcher does not create a temporary config tree or rewrite
experiment files. `--show-config` prints the experiment and referenced configs
after this overlay and exits before inference.

For a normal run, the two YAML files to edit are the selected experiment YAML
and `user.yaml`. An experiment may reference checked-in method, dataset, and
model defaults; add one-off protocol changes as overrides in that experiment
instead of editing shared defaults. Command-line options remain available for
temporary values such as a small sample count. Keep machine paths, services,
and devices in `user.yaml`, and keep retrieval policy, prompts, sample ranges,
and corpus scope in the experiment.

## Machine settings

| Setting | Purpose |
|---|---|
| `paths.output_dir` | Predictions, metrics, traces, workspaces, and default fresh-memory state. |
| `paths.data_root`, `paths.model_root` | Root directories for datasets and local model/tokenizer files. Relative dataset/model values are resolved under these roots. |
| `datasets.<benchmark>` | Optional dataset-specific paths relative to `paths.data_root`, or absolute paths; supports `path`, `root`, and `corpus_path` fields. |
| `datasets.instructrag` | InstructRAG's distinct dataset path schema. |
| `models.llm` | Model identifier served by the configured general LLM endpoint. |
| `models.memory_llm` | MemGPT memory/controller model identifier. |
| `models.embedding`, `models.drag_embedding`, `models.reranker` | Local SentenceTransformer, DRAG E5, and CrossEncoder paths. Rerank RAG continues to load its CrossEncoder. |
| `models.checkpoints.{reasonrag,search_r1,stepsearch}` | Local policy checkpoint/tokenizer paths used by training-based agentic RAG. |
| `models.methods.{reasonrag,search_r1,stepsearch}` | Model identifiers served by each method-specific remote policy endpoint. |
| `services.llm_base_url` | General OpenAI-compatible LLM endpoint. |
| `services.methods.<method>` | Dedicated endpoint for a separately served ReasonRAG, Search-R1, or StepSearch policy. |
| `services.config_overrides` | Per-method database or service fields, keyed by config path relative to `configs/`. |
| `services.drag_embedding_url`, `graphrag_embedding_base_url`, `memory_embedding_base_url`, `letta_base_url` | DRAG E5, GraphRAG embedding, memory embedding, and Letta REST endpoints. |
| `devices.embedding`, `devices.reranker`, `devices.method` | Local compute device for dense retrieval, MemoryBank embeddings, CrossEncoder, or a method-specific local component (`cpu`, `cuda:0`, etc.). These do not select GPUs on a remote LLM server. |
| `artifacts.tiktoken_cache_dir`, `raptor_cache_dir`, `raptor_numba_cache_dir`, `raptor_manifests`, `hf_cache_dir`, `graphrag_workspace_root`, `memory_state_dir`, `nltk_data_dir` | Local tokenizer downloads, reusable indexes, trees, workspaces, Hugging Face cache, and memory state. Relative values use the output root, except `hf_cache_dir`, which uses the model root. |
| `paths.method_repos`, `graphrag_prompt_dir` | External method checkout and GraphRAG prompt directory. |

For a less common machine-specific field, `overrides` can patch a value in the
loaded config mapping without changing the shared file. Keys are relative to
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
indexing writes to `artifacts.graphrag_workspace_root`. RAPTOR loads its embedding
model locally, uses an LLM endpoint, and either loads a compatible tree from the configured
manifest/cache or builds a tree under `artifacts.raptor_cache_dir`. RAT uses the
LLM endpoint and local embedding device; its retrieval loop runs inside the
benchmark runner. Setup and protocol details remain in the corresponding
`docs/method_notes/*.md` files and `envs/README.md`.

GraphRAG, Zep and Letta can share the local OpenAI-compatible embedding service.
Start it separately with a local SentenceTransformer model, for example:

```bash
python scripts/serve_openai_embeddings.py --model /path/to/all-MiniLM-L6-v2 --host 127.0.0.1 --port 7999 --device cuda:0
```

Set `services.graphrag_embedding_base_url` and
`services.memory_embedding_base_url` to its `/v1` endpoint. GraphRAG also
accepts `--embedding-base-url` through `run.py`. The service exposes `/health`,
`/v1/models`, and `/v1/embeddings`; it does not itself start the benchmark.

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
