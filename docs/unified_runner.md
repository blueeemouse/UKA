# Unified experiment entry point

Run from the repository root with the Python environment required by the
selected method:

```bash
python run.py --list
python run.py --method memorybank --benchmark locomo --dry-run
python run.py --method memgpt --benchmark hotpotqa --user-config configs/user.yaml --dry-run
```

`run.py` selects an existing experiment file and its established runner. It
does not replace evaluation or make historical configurations portable by
itself. Runner options such as `--n-samples` and `--output-dir` pass through.
Use the environment containing that method's dependencies.

## MemGPT

The formal serial queue is `scripts/run_memgpt_qwen35_27b_serial.sh` from the
source workspace. All eight experiments use the `agent_loop` answer mode and
Qwen3.5-27B. LOCOMO and MAB-LME use their dedicated conversation runners; the
other six use `run_document_qa_memory.py`. The registry uses the matching
`memgpt_agentloop_*_qwen35_27b.yaml` files. The queue's sample and scope
settings are stored with the experiment/dataset configuration: Medical and
Novel set `corpus_scope: subset`; NQ-REAR gets its `shared` lifecycle from the
loader and its 1000-row default from the dataset YAML; MSRS-Story sets
`corpus_scope: shared` and `n_samples: 260` in the experiment YAML. 2Wiki and
HotpotQA use their dataset defaults. The entry point does not hard-code scope
or sample counts. Omitting `--n-samples` means using every row exposed by the
selected dataset configuration, which may itself be a benchmark sample (for
example, the configured 1000 GraphRAG-Bench questions).

The historical shell queue passed tokenizer flags, but the MemGPT
document-QA config class has no tokenizer fields, so the runner ignored them.
The unified command omits these no-op flags. The Qwen3.5 model configuration
already sets `enable_thinking: false`, so the unified command also omits
`--disable-thinking`.

Do not substitute the older `memgpt_letta_*` retrieval/workflow configurations:
those are Letta memory baselines, not the formal MemGPT agent loop. The
Qwen2.5 agent-loop experiment configs remain available for historical runs,
but the default unified mapping follows the verified eight-run Qwen3.5 serial
queue.

## Other registrations and known gaps

The instance scope here is limited to TCR, SSR, RSR, and EFS with its two
related variants:

| Instance | Registered benchmarks |
|---|---|
| TCR (A-MEM + temporal) | LOCOMO, MAB-LME, six document-QA benchmarks |
| TCR with original A-MEM answer prompt | LOCOMO, MAB-LME |
| TCR no-link, fixed per-benchmark candidate cap | LOCOMO, MAB-LME, six document-QA benchmarks |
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

The unified entry point currently registers three RAG families with all eight
main-table benchmark records and matching resolved experiment configs:

| Method | Registered benchmarks | Protocol detail retained |
|---|---|---|
| ReasonRAG | all eight | DPO checkpoint, top-3 retrieval; MSRS long-form; conversation category scope |
| Search-R1 | all eight | v0.3 checkpoint; GraphRAG-Bench obs500; MSRS gen2048 with the standard obs500 budget |
| StepSearch | all eight | StepSearch-7B checkpoint; benchmark-specific service ports; MSRS long-form |

The Search-R1 MSRS observation-length diagnostic (`*_obs2048.yaml`) is not the
main-table run and is intentionally not selected by the registry. Other
main-table RAG families have result records, but their exact configs and
invocations are not yet reconstructed in this workspace. In particular, the
Naive/Rerank/SubQuery/Adaptive records do not point to saved config snapshots;
their historical suite launcher is absent. Keep them out of the registry until
their model, corpus, dependency and run settings can be tied to the actual
records. The existing `run_graphrag_bench.py` is not a substitute for all
eight benchmark protocols.

InstructRAG baseline and IR-PR/IR-FR/EFS currently run independently through
`run_instructrag_instances.py`; this does not reproduce the historical paired
IR-FR/EFS same-request cache. Whether paired execution and request caching
should be exposed as an optional mode remains open. See
`docs/instructrag_suite.md` and `docs/repository_cleanup_questions.md` for the
historical distinction and validation limits.

## User paths and services

Copy `configs/user.example.yaml` to `configs/user.yaml` and set the machine's
data root, model paths, service endpoints and output directory. Pass it with
`--user-config`. The entry point applies output directory and MemGPT model and
service overrides. For MemGPT document-QA runs, `paths.data_root` rebases the
historical `/raid5/zhiyangli/benchmark/...` dataset paths while retaining each
dataset's relative layout. Conversation benchmark inputs still use the
runner's `--data-path` option if their location differs. Method parameters,
scope and sample policy stay in the experiment YAML; `--config` can select a
machine-specific experiment file where the historical method config requires
additional path changes (for example an embedding model or a saved snapshot).

The example values are placeholders. TCR/RSR configs that load snapshots still
require those snapshots unless `--fresh-memory` is selected.
