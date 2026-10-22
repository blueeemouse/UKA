# MAGMA Method Note

## Status and scope

`magma` is the conversation-memory adapter for LoCoMo and MemoryAgentBench
LongMemEval (MAB-LME). `magma_docqa` is a separate LLM-KnowledgeArena
document-QA extension, not an upstream benchmark protocol. Its six configured
QA benchmarks are GraphRAG-Bench Medical and Novel, HotpotQA, MSRS-Story,
NQ-REAR, and 2WikiMultiHopQA.

MAGMA is training-free, not LLM-free: construction extracts event metadata
with an LLM.  The answer LLM is kept separate from the memory-construction
LLM, as in the A-MEM adapter.

## Upstream provenance

| Item | Value |
|---|---|
| Repository | `https://github.com/FredJiang0324/MAGMA` |
| Vendored location | `third_party/magma` |
| License | MIT |
| Revision | `467cb70b67ac337b22fdb42194d37c04ad701b62` (pinned by the parent-repository gitlink). |
| Core components | `TemporalResonanceGraphMemory`, `MemoryBuilder`, `QueryEngine` |

The adapter must use the upstream multi-stage retrieval algorithm rather than
reducing MAGMA to an A-MEM-style linked-neighbor search.

## Arena lifecycle

Each benchmark `Sample` owns a separate graph and all state is cleared before
the next sample:

1. `prepare_sample()` maps turns (or document chunks for `magma_docqa`) to
   event nodes and writes source attribution.
2. It builds temporal, semantic, causal, entity, and, where available,
   session links; then creates vector and keyword indexes.
3. `answer()` runs MAGMA retrieval, maps final EventNodes to Arena `Document`
   objects, and calls the answer LLM.
4. `Trace` records the prompt, final retrieved documents, source attribution,
   answer latency/token usage, and query metadata exposed by MAGMA's
   `QueryEngine`. Prepare metadata records memory-LLM usage and link counts.

No graph, vector index, keyword index, entity map, or session map may leak
between samples.

## Embedding and LLM backends

All first-party experiments use the common local embedding checkpoint:

```yaml
memory_embedding_model: /raid5/zhiyangli/model/all-MiniLM-L6-v2
embedding_backend: sentence_transformers
```

The adapter passes this checkpoint explicitly to MAGMA's vector encoder.  It
must not silently select the upstream OpenAI embedding branch.

The memory LLM receives an OpenAI-compatible controller that accepts the
Arena `memory_llm_model`, `memory_llm_base_url`, API key, temperature, token
limit, and extra body. It is distinct from the answer LLM. Formal configurations
use the same local Qwen2.5-7B-Instruct server on port 8010 for both stages.
The memory LLM's call count, latency, and token usage are included in prepare
metadata.

## Environment

MAGMA uses the same dependency family already installed in the project
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem` environment: NetworkX,
FAISS, SentenceTransformers, SciPy/scikit-learn, OpenAI client, and the
project package.  The adapter therefore uses the repository `.venv-amem`
symlink and does not create a duplicate `.venv-magma` environment.  Validate
the environment with:

```bash
.venv-amem/bin/python -c 'import faiss, networkx, sentence_transformers, openai'
```

The canonical interpreter is
`/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python`. In the smoke
environment PyTorch was `2.4.1+cpu` and reported CUDA unavailable, so the
embedding encoder ran on CPU. This is an environment limitation; no GPU
environment change is part of the MAGMA adapter.

## Answer prompts and generation parameters

For conversation memory, `MAGMAMemoryMethod.answer()` calls the upstream
`third_party/magma/memory/answer_formatter.py::AnswerFormatter.build_qa_prompt`
with `use_enhanced_answer_prompt: true`. The upstream formatter selects a
prompt by question category (for example, multi-hop, temporal, single-hop, or
adversarial), then `AnswerFormatter.extract_answer()` normalizes the returned
text. Memory-construction prompts are also the upstream `MemoryBuilder`
prompts; the adapter injects a local LLM controller rather than replacing them.

`magma_docqa` is intentionally different: its external-answer prompt comes
from the shared Arena extension in
`src/ragbench/methods/memory/document_qa.py`. The short-answer template is
`Context: {context}\n\nQuestion: {question}\nAnswer:` with a system
instruction to ground answers in the supplied context. MSRS-Story selects the
shared long-form answer profile. Neither QA prompt is claimed to be the
upstream MAGMA conversation prompt.

All formal experiment configs use `seed: 42`, but the seed is not sent to vLLM
as a generation seed. Memory construction uses temperature `0` and
`max_tokens: 1024`; answer generation uses temperature `0` and
`max_tokens: 128`, except MSRS-Story, which uses `1024`. The optional
`--disable-thinking` runner flag sends `enable_thinking: false` to a
Qwen-compatible chat template. It is not a MAGMA requirement and is omitted
from formal commands.

## Snapshot policy

All formal MAGMA experiment configs set `memory_snapshot_mode: save` and give
each benchmark/model its own directory below
`/raid5/zhiyangli/LLM-KnowledgeArena-Results/magma_snapshots/`. A snapshot
contains upstream TRG state plus the Arena keyword index, source map,
embedding-model identity, and input fingerprint. A save failure fails the
sample/run; the snapshot mode and path are included in prepare metadata.
Snapshot loading is available through `memory_snapshot_mode: load`, but formal
benchmark runs build and save rather than reuse snapshots.

The earlier smoke runs were executed before this save policy was added and did
not produce snapshots. The next formal runs use the updated configs. Snapshot
save/load behavior has also been validated separately with a small fixture.

## Formal run commands

Run one command at a time with the canonical `.venv-amem` interpreter. These
are full benchmark runs (not smoke limits); the experiment configs select port
8010, seed, top-k, answer-token budget, output directory, and snapshot path.

```bash
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python

$PY scripts/run_magma_locomo.py --config configs/experiments/magma_locomo.yaml
$PY scripts/run_magma_mab_lme.py --config configs/experiments/magma_mab_lme.yaml

$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_medical.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_graphrag_bench_novel.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_hotpotqa.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_msrs_story.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_nq_rear.yaml
$PY scripts/run_document_qa_memory.py --config configs/experiments/magma_docqa_twowikimultihopqa.yaml
```

Each run writes metrics, predictions, traces, prepare metadata, and the
resolved invocation/config under the configured results directory. The
document-QA runner records effective method/dataset/LLM/embedder configs and
argv; the conversation runner additionally records parent-repository Git
provenance. The MAGMA upstream revision is pinned by the submodule gitlink,
but is not separately copied into each run log. The two runners' records are
equivalent parameter records, not byte-identical JSON schemas.

## Retrieval contract

`top_k` means the number of final EventNodes supplied as answer evidence; it
is not any pre-retrieval candidate count.

| Method | Final `top_k` | Scope |
|---|---:|---|
| `magma` | 10 | memory benchmarks |
| `magma_docqa` | 5 | document-QA extension |

The initial defaults reproduce the published repository's query-engine
widths.  They must be explicit configuration fields so comparisons remain
auditable.

| Query type | Vector candidates | Keyword candidates | Full-scan candidates | Traversal anchors |
|---|---:|---:|---:|---:|
| `multi_hop` | 30 | 30 | 40 | 30 |
| `temporal` | 15 | 15 | 20 | 15 |
| all other types | 20 | 20 | 25 | 15 |

Candidate lists are fused with reciprocal-rank fusion (`rrf_k: 60`).
Traversal limits are `max_nodes: 800` after candidate fusion (the initial
TRG vector query uses `max_nodes: 500`).  Query-specific traversal defaults:

| Query type | Max depth | Similarity threshold | Preferred graph views |
|---|---:|---:|---|
| `multi_hop` | 12 | 0.10 | semantic, causal, temporal |
| `temporal` | 5 | 0.25 | temporal |
| `entity` | 4 | 0.30 | semantic |
| `activity` | 4 | 0.28 | causal, temporal |
| `causal` | 5 | 0.25 | causal |
| `relationship` | 5 | 0.25 | semantic |
| `general` | 4 | 0.30 | none |
| `counting` | 6 | 0.10 | semantic |

The adapter records final retrieved documents, source attribution, and query
metadata exposed by the upstream engine in `Trace`; it does not promise to
serialize every internal candidate or traversal node.

## Reranking

For ordinary queries, MAGMA first applies a conservative hard filter: a
capitalized entity mentioned in the question must occur in the node text, and
an explicit temporal year constraint must also occur.  If this leaves fewer
than `top_k // 2` nodes, it falls back to all candidates.

Each remaining node gets a weighted heuristic score:

```text
keyword * w_keyword + entity * w_entity + temporal * w_temporal
+ phrase * w_phrase + person_boost + 2 * speaker_match
+ 1.5 * context_bonus + session_match + dia_id_match
+ 10 * vector_or_RRF_similarity * w_similarity
```

The weights depend on detected query type.  Multi-hop questions use MAGMA's
separate evidence selector: it first retains coverage for entities and inferred
fact types, then scores the remaining candidates and truncates to final
`top_k`.  The first implementation keeps this upstream behavior; it does not
replace it with an external neural reranker.  A later `magma_*_flat` ablation
may disable traversal, but must not masquerade as the baseline.

## Source attribution

`source_ids` are Arena-only provenance metadata.  They are not passed to
MAGMA's LLM prompts, do not affect graph construction or ranking, and are not
needed by the upstream algorithm.  They support evidence recall metrics,
inspection of graph-traversed evidence, and diagnosis when a prediction uses
the wrong session or document.

| Input | EventNode `source_ids` |
|---|---|
| LoCoMo turn | original `turn_id`; retain `session_id` separately |
| LongMemEval turn | `haystack_session_id`; retain message/turn ID when present |
| QA document | original `Document.doc_id` |
| QA document chunk | original `Document.doc_id`; chunk ordinal is separate metadata |

For QA, source IDs therefore always exist: the loader's context documents have
stable `doc_id`s.  All final nodes, including nodes added through graph
traversal, contribute their source IDs to trace-level evidence attribution.

## Document-QA extension

`magma_docqa` turns each context document into an EventNode. The graph is still
sample-local. It uses final `top_k: 5` and preserves the original document ID
in source attribution. Its answer prompt is the shared Arena document-QA
prompt, not the upstream conversation prompt. The six QA runs are execution
smokes only; no benchmark calibration or quality claim is implied.

## Current implementation state

The Arena adapter converts `Sample.conversation_turns` into MAGMA's
LoCoMo-shaped session/turn objects and calls the official
`MemoryBuilder.build_memory()` end to end.  Link creation and keyword indexing
remain inside the upstream builder; the adapter does not reimplement or select
individual link rules.  The upstream `QueryEngine` handles retrieval, while
`AnswerFormatter` supplies the default QA prompt and answer normalization.  An
explicit `prompt_template` remains available for controlled prompt ablations.

The only MAGMA-source changes are dependency-injection/configuration seams in
`MemoryBuilder`: callers may provide the existing TRG and LLM controller, pass
the local encoder checkpoint, and have session/semantic-link embedding work
reuse `trg.encoder`.  This preserves MAGMA's graph algorithms while preventing
an implicit OpenAI encoder from overriding the configured all-MiniLM model.
The adapter imports only MAGMA runtime modules, avoiding unrelated
judge/evaluator imports without a `MAGMA_MINIMAL_LOCAL_RUNTIME` source mode.

LoCoMo session summaries are forwarded as supplied.  If an input has no
session summary, MAGMA's own builder does not create a session node for it;
the adapter does not fabricate a summary.  Snapshots persist the official TRG
graph and vectors together with the builder keyword index, source map, model
identity, session summaries, and input fingerprint.

LoCoMo and MAB-LME expose session-level timestamps repeated on each turn. The
adapter uses the session timestamp as supplied; when absent, it leaves the
field empty so MAGMA's own `TemporalParser.parse_session_timestamp()` applies
its native `datetime.now()` fallback. No synthetic 2000-based dates are
introduced. The upstream TRG constructor is given `llm_backend=None` to avoid
initializing its built-in OpenAI/Ollama controller; the adapter then injects
the OpenAI-compatible local Qwen controller and passes that same controller
to `MemoryBuilder`, so upstream event extraction still uses the configured
local LLM.

Validation completed: `tests/unit/test_methods/test_magma.py` passes (6 tests).
With Qwen2.5-7B-Instruct on port 8010, a bounded LoCoMo run built three events
and answered the fixture's 199 questions without runtime exceptions; it used
only three conversation turns, so the answers are not representative. Each of
the six document-QA configs completed one-question/two-document smokes with
`n_errors: 0`. These checks validate execution only; scores are not benchmark
results. A MAGMA answer-trace `NameError` found during the HotpotQA smoke was
fixed, and the retry completed. A separate snapshot save/load fixture restored
the graph and source map and answered from restored memory. No full benchmark
has been run yet.

