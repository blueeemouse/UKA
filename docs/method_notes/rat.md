# RAT

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_rat_longmemeval.py \
    --config configs/experiments/rat_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1058.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

RAT (Retrieval-Augmented Thoughts) is a process-style RAG method that drafts
an answer, generates a retrieval query for each accumulated thought, retrieves
local evidence, revises the draft, and produces a final answer.

## Source and Memory-Benchmark Adaptation

The implementation is migrated from the RAT implementation in the main
worktree:

```text
/home/lhz/code/LLM-KnowledgeArena-main/src/ragbench/methods/process/rat.py
```

The migration keeps RAT's internal control-flow parameters while aligning
retrieval parameters with the memory benchmark conventions.

## Parameter Conventions

| Parameter | Default | Description |
|---|---:|---|
| `top_k` | 10 | Documents retrieved per RAT step; aligned with memory methods |
| `chunk_mode` | `paragraph` | Use the loader-provided documents directly |
| `max_steps` | 4 | Maximum draft/retrieval/revision steps |
| `draft_tokens` | 384 | Maximum tokens for the initial draft |
| `query_tokens` | 64 | Maximum tokens for each generated retrieval query |
| `revise_tokens` | 512 | Maximum tokens for each draft revision |
| `answer_max_tokens` | 128 | Maximum tokens for the final answer |
| `temperature` | 0.0 | Temperature for query, revision, and final-answer calls |
| `draft_temperature` | 0.2 | Temperature for the initial draft |

The configuration is defined in `configs/methods/rat.yaml`. `answer_max_tokens`
uses the memory benchmark naming convention because it controls the final
answer generation. RAT-internal parameters retain the names used by the main
worktree implementation.

## Chunk Metadata

The main implementation only creates additional chunk metadata in
`sentence` mode:

```text
parent_doc_id: original document ID
sent_id: sentence index within the original document
```

In the default `paragraph` mode, the original `Document` objects are reused,
so their original `doc_id` and metadata are retained without extra handling.
The current memory configuration intentionally uses `paragraph` mode and does
not add a separate `source_ids` field.

If sentence mode is enabled in the future, its metadata behavior should be
reviewed separately because the upstream implementation reconstructs sentence
documents with only `parent_doc_id` and `sent_id`.

## Run Commands

7B 使用 port 8005 (`vllm2:0`)，14B 使用 port 8009 (`vllm:0`)。

```bash
# LOCOMO 7B
.venv/bin/python scripts/run_rat_locomo.py \
  --config configs/experiments/rat_locomo.yaml

# LOCOMO 14B
.venv/bin/python scripts/run_rat_locomo.py \
  --config configs/experiments/rat_locomo_14b.yaml

# LongMemEval 7B
.venv/bin/python scripts/run_rat_longmemeval.py \
  --config configs/experiments/rat_longmemeval.yaml

# LongMemEval 14B
.venv/bin/python scripts/run_rat_longmemeval.py \
  --config configs/experiments/rat_longmemeval_14b.yaml
```

## Evaluation Commands

Simplify 统一使用 7B (`http://localhost:8005/v1`)。评估前先设置 offline 环境变量避免 sentence-transformers 访问网络。

```bash
# LOCOMO 7B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__locomo__qwen2.5-7b-instruct__seed42__top10__20260723-1320.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO 14B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__locomo__qwen2.5-14b-instruct__seed42__top10__20260723-1320.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LongMemEval 7B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260724-0627.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LongMemEval 14B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 && bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rat__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260724-0627.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Results (2026-07-23 / 2026-07-24)

### LOCOMO

| Model | F1 | EM | BERT_F1 | Similarity |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 0.294 | 0.131 | 0.354 | 0.673 |
| Qwen2.5-14B-Instruct | 0.299 | 0.131 | 0.336 | 0.660 |

### LongMemEval

| Model | F1 | EM | BERT_F1 | Similarity |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 0.426 | 0.278 | 0.511 | 0.748 |
| Qwen2.5-14B-Instruct | 0.436 | 0.274 | 0.499 | 0.734 |

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_rat_locomo.py --config configs/experiments/rat_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_rat_longmemeval.py --config configs/experiments/rat_mab_lme_llama3_70b_instruct.yaml
```
