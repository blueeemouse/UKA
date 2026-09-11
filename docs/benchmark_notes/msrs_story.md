# MSRS-Story benchmark

## Status

MSRS-Story is the provisional next benchmark for the shared-corpus RAG
experiments. The loader and document-QA runner wiring are in this repository;
the frozen Story data is now stored at:

```text
/raid5/zhiyangli/benchmark/MSRS/data/story
```

The selected subset is Story rather than Meet because Story has a smaller
corpus and a larger test split. Meet remains a possible long-document stress
variant.

## Source links

- Paper: [MSRS: Evaluating Multi-Source Retrieval-Augmented Generation](https://arxiv.org/abs/2508.20867)
- Paper HTML: [arXiv HTML version](https://arxiv.org/html/2508.20867)
- Official code and bundled data: [yale-nlp/MSRS](https://github.com/yale-nlp/MSRS)
- Author dataset mirror: [yale-nlp/MSRS on Hugging Face](https://huggingface.co/datasets/yale-nlp/MSRS)
- Original source datasets: [SQuALITY](https://github.com/nyu-mll/SQuALITY) and [QMSum](https://github.com/Yale-LILY/QMSum)

The GitHub repository is public, carries an MIT license, and contains
retrieval, summarization, and evaluation code. Its README provides
`usage.sh` examples and the data directory contains all Story and Meet
corpus/query files.

## Task definition

MSRS constructs an open-domain, multi-document summarization-style RAG task
from SQuALITY stories and QMSum meeting transcripts. A query must retrieve
multiple complementary documents and produce a long-form answer. Each query
includes a gold document list and one or more reference summaries, so the
benchmark can measure retrieval and generation separately.

For MSRS-Story, each chapter is treated as one corpus document. The released
query records contain:

```json
{
  "query": "...",
  "squality_query": "...",
  "gold_documents": ["STORY_CHAPTER_1", "STORY_CHAPTER_2"],
  "answer": ["reference summary 1", "reference summary 2", "..."]
}
```

The four `answer` strings are alternative human reference summaries for the
same query. They should not be interpreted as short-answer aliases.

`squality_query` is the shorter/original SQuALITY question retained in the
MSRS record. The released `query` is the query used by the MSRS task and is
the field mapped to `Sample.question`; `squality_query` is currently kept only
as provenance metadata and is not sent to the retriever or answer model.

## Dataset size audit

The following counts were measured from the checked-out repository data.

| Subset | Documents | Corpus characters | Queries | Train/dev/test | Gold docs/query |
|---|---:|---:|---:|---:|---:|
| MSRS-Story | 1,138 | 3,772,899 | 635 | 250/125/260 | avg 8.96, min 1, max 19 |
| MSRS-Meet | 231 | 7,391,157 | 436 | 261/44/131 | avg 2.97, min 1, max 6 |

The combined raw text is 11,164,056 characters, but the formal candidate is
Story only. For comparison, the current repository HotpotQA configuration
uses 1,000 rows with a question-specific ten-paragraph corpus; the measured
context text for the first 1,000 local validation rows is approximately 5.49M
characters. Thus MSRS-Story is about 0.69x that reference size, while the
combined MSRS corpus would be about 2.03x.

The paper reports the corresponding Story corpus as 962,108 tokens and gives
the same 1,138-document/635-query statistics. It sets retrieval K to 8 for
Story based on the average oracle document count.

The formal Story copy contains 1,145 files and 33,609,830 bytes. Query-file
checksums are:

```text
queries_train.json 19bf019d937fb117e2e15787f520fb1d61e73cda8691dbf808f917278464850
queries_dev.json   48c82fb120ce264848d247b0ac6d91514deb62115745137ef046080bebd8da19
queries_test.json  ad889d23bc9459a6db643b9766ab8467d9723c430531314e55bfe05ed3c1cb3e
```

## Evaluation protocol

The official paper reports:

- retrieval: Precision@K, Recall@K, NDCG, and MAP;
- generation: ROUGE-1/2, BERTScore, and G-Eval;
- Story: four reference summaries per query;
- recommended Story retrieval cutoff: `K=8`.

The existing shared-corpus runner can already ingest the corpus once and then
answer all queries. The initial adapter maps the four reference summaries to
`Sample.answers` and also preserves them as
`metadata["reference_answers"]`. For the project's QA comparison, the
primary reported score is the existing `qa.em/f1` aggregation; the MSRS
ROUGE/BERTScore/G-Eval numbers are intentionally not used.

EM/F1 should not be treated as the primary MSRS-Story generation metric:
answers are long summaries, not short spans. Retrieval metrics and a
multi-reference long-form metric should be reported separately.

## Repository adaptation

Implemented in the current worktree:

- `src/ragbench/data/loaders/msrs.py`
  - `load_msrs_story_corpus(root)` loads the shared chapter corpus;
  - `load_msrs_story(root, split, n_samples)` loads the query split;
  - supports `train`, `dev`/`validation`, and `test`;
  - validates that every gold document id exists in the corpus.
- `scripts/run_document_qa_memory.py`
  - supports `loader: msrs_story` and shared-corpus execution.
- `scripts/run_zep_document_qa.py`
  - supports the same loader and shared-corpus lifecycle.
- `configs/experiments/memochat_docqa_msrs_story.yaml`
  - points answer generation at the Qwen service on port `8007`.
- `configs/datasets/msrs_story.yaml`
  - points to `/raid5/zhiyangli/benchmark/MSRS/data`.
- `tests/unit/test_data_loaders/test_msrs.py`
  - checks schema mapping, shared corpus behavior, validation alias, and
    sample limits.

The Naive RAG document-QA wrapper and its MSRS-only configs were used only for
the initial wiring smoke test and have been removed after validation; the
regular Naive RAG implementation remains unchanged.

## Initial smoke tests

Both methods were exercised against the Qwen2.5-7B-Instruct OpenAI-compatible
service on `http://localhost:8007/v1`, using the project's existing document-QA
runner and `qa.em/f1` evaluator.

- Naive RAG: 2 test queries, all 1,138 Story documents, no errors; `EM=0.0`,
  `F1=0.0173`. This is only a wiring/sanity smoke, not a meaningful quality
  estimate.
- MemoChat: 2 test queries, no errors in the answer phase. A 64-document
  capped corpus took about 196 seconds during MemoChat ingestion because its
  current implementation performs LLM-based topic segmentation. The capped
  run is not a valid quality comparison because it can exclude gold chapters;
  a full-corpus run should wait until ingestion is made practical or its
  segmentation behavior is explicitly configured.

The Naive RAG full-corpus smoke output was written under
`/tmp/msrs-naive-full-smoke`; the MemoChat capped smoke output was written
under `/tmp/msrs-memochat-smoke`.

The formal Story data move copies only the selected subset under
`/raid5/zhiyangli`; the query-file SHA256 checksums are recorded in the audit
command history before experiments.

## Remaining work before formal experiments

1. Compare Story's prompt/context construction with the existing shared
   corpus protocol, especially whether chapter-level documents should remain
   atomic or be additionally chunked.
2. Decide whether MemoChat should retain LLM topic segmentation for the formal
   benchmark run or use a cheaper deterministic ingestion mode.
3. Freeze the adapter/evaluator protocol before formal experiments.
