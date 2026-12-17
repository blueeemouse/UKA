# Unified experiment entry point

Run from the repository root with the Python environment required by the
selected method:

```bash
python run.py --list
python run.py --method memorybank --benchmark locomo --dry-run
python run.py --method memgpt --benchmark hotpotqa --user-config configs/user.yaml --dry-run
python run.py --method rerank_rag --benchmark hotpotqa --show-config
```

`run.py` selects an existing experiment file and its established runner. It
does not replace evaluation or make historical configurations portable by
itself. Runner options such as `--n-samples` and `--output-dir` pass through.
Use the environment containing that method's dependencies.

Method implementations and dedicated runners are grouped under
`src/ragbench/methods/<method>/`. DRAG, GraphRAG, RAPTOR, RAT, the four
classic RAG methods, and ReasonRAG, Search-R1 and StepSearch (`run_<method>_doc_qa.py`
for document QA and `run_<method>_memory.py` for conversation benchmarks) load
benchmark data via `ragbench.data.benchmark` and call shared pipelines in
`ragbench.pipelines` directly from their method entries. Memory document-QA
methods and instances (`amem`, `mem0`, `mem0_g`, `rsr`, `rsr_truncate`,
`memorybank`, `ssr`, `memgpt`, `memochat`, `memoryos`, `magma` and `memory_r2`)
route through their method-specific `run_<method>_doc_qa.py` entries and continue
to use `scripts/runners/run_document_qa_memory.py`. Zep retains its dedicated
asynchronous document-QA runner. Legacy top-level `scripts/run_*.py` paths have
been removed; use `run.py` or the method entry points under `src/ragbench/methods/`,
and import Python modules from `ragbench.methods`.

Mem0-G, RSR, SSR and TCR have their own method directories and reuse their
parent methods where appropriate. IR-PR, IR-FR and EFS each select their own
entry point while sharing the InstructRAG suite and reader. TCR/RSR and MAGMA have method-specific conversation runners; StepSearch has
a dedicated runner for both conversation benchmarks. Some methods keep
one benchmark-aware runner when it already handles their supported datasets;
others retain separate conversation and document-QA entry points.

TriviaQA is outside the supported benchmark set: its dataset config, loader,
and method-specific experiment configs have been removed. Older method notes
may retain TriviaQA details as historical experiment records.

For normal setup, edit two files: the selected experiment YAML for method and
benchmark protocol, and `configs/user.yaml` for local paths, devices, model
locations, and service endpoints. Referenced method, dataset, and model YAMLs
remain checked-in defaults; machine overrides are applied in memory. See
[`portability_and_services.md`](portability_and_services.md) for the settings
and external-service setup.

`--show-config` prints the selected runner, experiment and referenced YAMLs
after machine-specific overrides, plus the final runner command, then exits
without starting inference. Use it to check paths, model/service settings and
benchmark parameters before a run. Secret-like fields are redacted.

The classic RAG runner writes its resolved configuration and command to
`results/logs/<run_id>.config.json`, alongside predictions and metrics.

## MemGPT

New runs should use `run.py` and its registered MemGPT experiment YAMLs. All eight
experiments use the `agent_loop` answer mode and Qwen3.5-27B. LOCOMO and
MAB-LME use their dedicated conversation runners; the other six use
`run_document_qa_memory.py`. The registry uses the matching
`memgpt_agentloop_*_qwen35_27b.yaml` files. The queue's sample and scope
settings are stored with the experiment/dataset configuration: Medical and
Novel set `corpus_scope: subset`; NQ-REAR gets its `shared` lifecycle from the
loader and its 1000-row default from the dataset YAML; MSRS-Story sets
`corpus_scope: shared` and `n_samples: 260` in the experiment YAML. 2Wiki and
HotpotQA use their dataset defaults. The entry point does not hard-code scope
or sample counts. Omitting `--n-samples` means using every row exposed by the
selected dataset configuration, which may itself be a benchmark sample (for
example, the configured 1000 GraphRAG-Bench questions).

The archived shell queue passed tokenizer flags, but the MemGPT
document-QA config class has no tokenizer fields, so the runner ignored them.
The unified command omits these no-op flags. The Qwen3.5 model configuration
already sets `enable_thinking: false`, so the unified command also omits
`--disable-thinking`.

The Qwen2.5 agent-loop experiment configs remain available for historical runs,
but the default unified mapping follows the verified eight-run Qwen3.5 serial
queue.

## Other registrations and known gaps

MAGMA and Memory-R2 are registered for LOCOMO, MAB-LME and the six document-QA benchmarks. The conversation routes use their dedicated runners, and document QA uses the shared memory runner with method-specific configs. Memory-R2 requires its trained manager and answer-agent checkpoints and corresponding services (see [`scripts/services/start_training_model.sh`](../scripts/services/start_training_model.sh)).

The instance scope here is limited to TCR, SSR, RSR, and EFS with its two
related variants:

| Instance | Registered benchmarks |
|---|---|
| TCR (A-MEM + temporal) | LOCOMO, MAB-LME |
| TCR with original A-MEM answer prompt | LOCOMO, MAB-LME |
| TCR no-link, fixed per-benchmark candidate cap | LOCOMO, MAB-LME |
| TCR no-link, per-question A-MEM candidate count | LOCOMO, MAB-LME |
| SSR (MemoryBank + score pruning) | LOCOMO, MAB-LME, six document-QA benchmarks |
| RSR (Mem0 + reranking) | LOCOMO, MAB-LME, six document-QA benchmarks |
| RSR-Truncate (direct top-k control, no reranking) | LOCOMO, MAB-LME, six document-QA benchmarks |
| InstructRAG I05/I06/I07 | all eight configured suite benchmarks |

These are registered configurations, not claims that every pair has a verified
full historical run. Existing fast configs for TCR/RSR may use saved snapshots.
Pass `--fresh-memory` to bypass TCR snapshot loading or put RSR in build mode.
RSR's new state is written under `paths.memory_state_dir` (or under the repo's
`results/` directory when unset). Without this option, config-selected reuse
behavior is retained. A mapping is a dispatch decision,
not a claim that the unified route has been rerun end-to-end.

TCR no-link has two different candidate budgets. `tcr_no_link` uses one fixed
candidate cap calibrated per benchmark (for example, K=30 on LOCOMO and K=32
on MAB-LME). `tcr_no_link_per_query` reads the normal A-MEM expanded-note count
for each question and uses that as its direct-retrieval cap. The latter is
available only for LOCOMO/MAB-LME and requires the corresponding
`candidate_counts_path` artifact; `--fresh-memory` rebuilds the memory but
does not generate this comparison metadata.

The unified entry point registers the following main-table RAG families across
all eight benchmarks:

| Method | Registered benchmarks | Protocol detail retained |
|---|---|---|
| Naive RAG, Rerank RAG, SubQuery RAG, Adaptive-RAG | all eight | Main-branch no-guess prompts; CrossEncoder for Rerank; HotpotQA executes the method’s own retrieval strategy |
| ReasonRAG | all eight | DPO checkpoint, top-3 retrieval; MSRS long-form; conversation category scope |
| Search-R1 | all eight | v0.3 checkpoint; GraphRAG-Bench obs500; MSRS gen2048 with the standard obs500 budget |
| StepSearch | all eight | StepSearch-7B checkpoint; benchmark-specific service ports; MSRS long-form |
| DRAG, GraphRAG, RAPTOR, RAT | all eight | DRAG uses E5-base-v2; GraphRAG runs Local Search and retains unclustered entities; RAPTOR reuses compatible tree manifests or builds on cache miss; RAT uses top-3 per retrieval step on all document-QA benchmarks and top-10 on LOCOMO/MAB-LME |

The Search-R1 MSRS observation-length diagnostic (`*_obs2048.yaml`) is not the
main-table run and is intentionally not selected by the registry. The
provenance inventory contains eight main-table records for each of these
families. Several original records have no serialized config, so the migrated
YAML keeps parameters recovered from the main-branch runners and artifact
metadata. The common runner uses the configured dataset loaders; LOCOMO and
MAB-LME keep their distinct loaders. DRAG uses its official implementation and
E5 retrieval, RAPTOR uses the vendored upstream tree builder, RAT uses the
local-evidence iterative pipeline, and GraphRAG uses the Microsoft GraphRAG
adapter. These routes still require each method's pinned environment and local
model/data paths. ReAct and ETC implementations have been removed from this integration.

The advanced runner retains the recorded corpus lifecycle: DRAG calls the E5
service at `drag.embedding_url` and keeps a bounded cache keyed by corpus text;
GraphRAG uses one corpus prepare for NQ-REAR, GraphRAG-Bench and MSRS-Story,
and sample-local workspaces for HotpotQA, 2Wiki, LOCOMO and MAB-LME; its main-table
Local query keeps entities without community assignments and allows 1024 answer
tokens. RAT builds one dense index for shared corpora and an index per
question/conversation for local corpora. RAPTOR uses optional
`qa_tree_manifests` when the mapped tree matches both the corpus and recorded
hash. On MSRS-Story, RAT runs its original stages and then a 1024-token summary reader over the retrieved evidence; GraphRAG uses the historical detailed-summary prompt and 1024-token budget. RAT retrieves once per draft part (up to four steps), so top-k is per
step; the unified document-QA route uses top-3 consistently. The original
HotpotQA runner used top-3 while the general benchmark runner defaulted to
top-5; this unified setting intentionally removes that runner-dependent split.
RAPTOR keeps the main-table `You are a helpful assistant.` system prompt and
the short-answer question template; it does not inherit the four classic RAG
no-guess prompt. If the manifest, entry or compatible
tree is absent, RAPTOR checks its configured tree cache and builds the tree
when that cache also misses. Missing-manifest builds key shared corpora by corpus
content and question-local/conversation-local trees by sample. The four classic methods reuse one dense index for
shared-corpus datasets, build per-question indexes for HotpotQA
and 2Wiki, and Rerank loads a CrossEncoder. Each method executes its own strategy without historical prompt or context replay; Adaptive-RAG may intentionally choose its no-retrieval strategy for simple questions.

Document-QA settings are split by method: `naive_rag_docqa.yaml`,
`rerank_rag_docqa.yaml`, `subquery_rag_docqa.yaml`, and
`adaptive_rag_docqa.yaml`. DRAG, GraphRAG, RAPTOR, and RAT likewise use their
own `*_rag.yaml` files. The benchmark loader and sample defaults remain in the
selected `configs/datasets/*.yaml`; machine-specific paths come from
`configs/user.yaml`. This keeps method parameters out of one shared
`rag.yaml` or `advanced_rag.yaml`.

The provenance run IDs record `n=1000` for HotpotQA, NQ-REAR, 2Wiki and both
GraphRAG-Bench subsets, `n=260` for MSRS-Story, `n=1540` for LOCOMO, and
`n=300` for MAB-LME. For the classic RAG records, HotpotQA is marked
`frozen_context`; the other seven are marked `full` (the LOCOMO/MAB-LME runs
also record the shared GPU-5 execution). These labels describe the recorded
runs; they do not specify a reusable corpus snapshot or cache key. The MAB-LME
dataset YAML selects `load_memoryagentbench_longmemeval_s`, while LOCOMO keeps
its own loader. Existing registered MAB-LME routes resolve that dataset YAML
through the configured loader or the shared conversation-loader helper.

InstructRAG baseline and IR-PR/IR-FR/EFS currently run independently through
`run_instructrag.py`; this does not reproduce the historical paired
IR-FR/EFS same-request cache.

## User paths and services

Copy `configs/user.example.yaml` to `configs/user.yaml` and set local datasets,
models/checkpoints, devices, output/cache paths, and service endpoints in that
single file. `run.py` uses it automatically; `--user-config PATH` selects a
different file. Runners apply these values to loaded configs in memory, without
copying or rewriting the config tree. Details and the MemGPT/Docker
service setup are in [`portability_and_services.md`](portability_and_services.md)
and [`envs/README.md`](../envs/README.md).

TCR/RSR configs that load snapshots still require compatible snapshots unless
`--fresh-memory` is selected; use the machine config's artifact settings for
their local state paths.
