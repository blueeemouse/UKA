# Rerank RAG 方法笔记

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_rerank_rag_longmemeval.py \
    --config configs/experiments/rerank_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1044.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 来源

基于 main 分支 commit `975e27dd` 的实现（`src/ragbench/methods/process/rerank_rag.py`）。

## 核心思路

在 dense retrieval 基础上增加 cross-encoder reranker 做两阶段检索：

1. 第一阶段 dense retrieval：检索 `retrieve_top_k=20` 个候选
2. 第二阶段 cross-encoder reranker：对候选重排序，保留 `rerank_top_k=10` 个

`rerank_top_k=10` 与 memory 类方法的 `top_k=10` 对齐；`retrieve_top_k=20` 保证 reranker 有足够候选池。

Reranker 模型：`/raid5/zhiyangli/model/bge-reranker-v2-m3`，使用 `sentence-transformers.CrossEncoder` 加载。

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `retrieve_top_k` | 20 | 第一阶段 dense retrieval 候选数 |
| `rerank_top_k` | 10 | 第二阶段 rerank 后保留数 |
| `chunk_mode` | `"paragraph"` | 使用 loader 提供的 turn-level `context_docs` |
| `max_tokens` | 128 | 最终回答最大 token 数 |
| `temperature` | 0.0 | 最终回答温度 |
| `top_k` | 10 | 别名，实际在 rerank 后生效 |

## Memory Bench 迁移适配

Answer prompt 替换为 memory-aware 版本（与 naive_rag / subquery_rag / adaptive_rag 统一使用 `Conversation history context:`）。其余逻辑不变。

## 运行命令

```bash
source .venv/bin/activate

# LOCOMO
python scripts/run_rerank_rag_locomo.py \
  --config configs/experiments/rerank_rag_locomo.yaml

# LongMemEval sample100
python scripts/run_rerank_rag_longmemeval.py \
  --config configs/experiments/rerank_rag_longmemeval_sample100.yaml

# LongMemEval 全量
python scripts/run_rerank_rag_longmemeval.py \
  --config configs/experiments/rerank_rag_longmemeval.yaml
```

## 评估命令

```bash
# LME sample100 (run_id: ...20260614-1442)
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260614-1442.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full (run_id: ...20260614-1453)
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260614-1453.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO (run_id: ...20260614-1444)
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260614-1444.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## 评估结果

运行日期：2026-06-14；answer LLM：Qwen2.5-7B-Instruct @ localhost:8006。

| Benchmark | F1 (simplified) | EM | BERT_F1 |
|-----------|----|------|---------|
| LME sample100 | 0.482 | 0.330 | 0.642 |
| LME full (500) | 0.434 | 0.286 | 0.541 |
| LOCOMO (1540 QA) | 0.311 | 0.151 | 0.389 |

与 Naive RAG 对比：

| Benchmark | Rerank RAG | Naive RAG | Δ |
|-----------|-----------|----------|-----|
| LME sample100 | 0.482 | 0.476 | +0.6pp |
| LME full (500) | 0.434 | 0.405 | +2.9pp |
| LOCOMO (1540 QA) | 0.311 | 0.263 | +4.8pp |

Cross-encoder reranker 在所有 benchmark 上带来稳定提升，是四个 RAG 方法中唯一全面优于 naive_rag 的。LOCOMO 上提升最显著（+4.8pp），说明在长对话场景中 reranker 能更有效地筛选相关 turn。

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2, port 8008。

```bash
.venv/bin/python scripts/run_rerank_rag_locomo.py --config configs/experiments/rerank_rag_locomo_14b.yaml
.venv/bin/python scripts/run_rerank_rag_longmemeval.py --config configs/experiments/rerank_rag_longmemeval_14b.yaml
.venv/bin/python scripts/run_rerank_rag_longmemeval.py --config configs/experiments/rerank_rag_longmemeval_sample100_14b.yaml
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-0515.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260621-0522.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/rerank_rag__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260621-0530.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_rerank_rag_locomo.py --config configs/experiments/rerank_rag_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

70B vLLM 占用全部 GPU，因此 cross-encoder reranker 使用 CPU；模型和 top-k 参数不变。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_rerank_rag_longmemeval.py --config configs/experiments/rerank_rag_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R"
```
