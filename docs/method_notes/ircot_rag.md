# IRCoT RAG

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_ircot_rag_longmemeval.py \
    --config configs/experiments/ircot_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1049.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8010/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

IRCoT (Interleaving Retrieval with Chain-of-Thought) 来自 Trivedi et al.。核心思路：检索不是一次性的，而是与推理交替进行——每步检索后用检索到的上下文生成一句推理，然后用这句推理作为下一次检索的 query，如此循环直到得出答案。

## Memory Benchmark 迁移适配

迁移自 main 分支 `src/ragbench/methods/process/ircot.py`（commit `975e27dd`）。

### Prompt 适配

- **CoT 推理 prompt**（`COT_SYSTEM` / `COT_TEMPLATE`）：`"provided context"` → `"provided conversation history context"`；`"Context:"` → `"Conversation history context:"`。职责是生成从对话历史中推导出的单句事实推理。
- **最终回答 prompt**（`ANSWER_SYSTEM` / `ANSWER_TEMPLATE`）：替换为 memory-aware `DEFAULT_SYSTEM` / `DEFAULT_PROMPT_TEMPLATE`，与 naive/rerank/subquery/adaptive 完全一致。IRCoT 的 template 额外包含 `{reasoning}` 字段用于传入累积 CoT 推理。
- **上下文格式化**（`_format_context()`）：移除 `"Wikipedia Title:"` 前缀改为 `"Title:"`（与 naive_rag 保持一致）。

### 2026-07-23 方法更新（sync main `75a2ba70`）

从 main 分支最新 commit 同步了 8 项改动：

| # | 变更 | 类型 |
|---|------|------|
| A | docstring：`sentence` → `question + accumulated reasoning` | 文档 |
| B | `COT_SYSTEM`：`"end with 'So the answer is...'"` → `"Do not give the final answer during intermediate reasoning"` | prompt 指令 |
| C | `COT_TEMPLATE`：`"include So the answer is"` → `"Do not write So the answer is; do not say info is unavailable"` | prompt 指令 |
| D | 删除 `_extract_answer()` | 逻辑简化 |
| E | 删除 `answer` 局部变量 | 逻辑简化 |
| F | 删除 early break（不再从中间 step 提取答案） | 逻辑简化 |
| G | `retrieval_query = sentence` → `f"{query.question}\n{reasoning_query}"`（问题 + 累积推理一起检索） | 检索逻辑 |
| H | `final_answer = (answer or final_resp.text)` → `final_answer = final_resp.text` | 逻辑简化 |

A-H 均已完成。改动后的 IRCoT **需要重新跑实验**（当前 MEMORY_SUMMARY.md 中三组 IRCoT 结果均已标注 `⚠️ 待更新`）。

### 2026-09-08 信息充分性退出控制（已移除）

commit `509cdef5` 曾加入独立的 sufficiency LLM 判断。这是一次实验性扩展，不是原始 IRCoT 源码中的控制流；在本次对齐中已经移除 `SUFFICIENCY_*` prompt、配置、额外 LLM 调用和 `trace.extra["sufficiency_checks"]`。

### 2026-09-09 IRCoT 源码对齐（已实施）

对齐参照：

- 检索 query：`/raid5/lhz/code/all_rag/ircot/commaqa/inference/ircot.py` 中 `RetrieveAndResetParagraphsParticipant.query()`；
- CoT 生成：同文件中的 `StepByStepCOTGenParticipant.query()`；
- 退出控制：同文件中的 `StepByStepExitControllerParticipant.query()`；
- 实际 IRCoT 配置：`/raid5/lhz/code/all_rag/ircot/base_configs/ircot_qa_flan_t5_xxl_hotpotqa.jsonnet`。

当前实现的目标行为如下：

1. **移除 sufficiency judge**：删除 `SUFFICIENCY_*` prompt、相关配置、额外 LLM 调用以及 `trace.extra["sufficiency_checks"]`。
2. **使用源码式 query**：第一轮使用移除 WH 词后的原始问题；后续使用最近一条有效的 CoT 句子，而不是“原始问题 + 全部累积推理”。源码会过滤以 `thus`、`therefore`、`hence`、`so` 等开头的纯推理句以及简单算术推理句；如果没有有效句子，则回退到原始问题。
3. **保留源码式 CoT 输入**：每次生成下一条 CoT 时，输入仍然包含累积检索上下文、原始问题和截至当前的全部 CoT。这部分当前实现已经基本对齐，只保留 memory benchmark 的上下文格式。
4. **恢复 answer marker**：CoT prompt 不再禁止最终答案标记；如果首句匹配源码使用的 `answer is` 模式（例如 `So the answer is: ...`），立即停止迭代。
5. **保留硬上限**：达到 `max_steps` 时停止。源码还把空生成作为防御性停止条件；本地实现计划保留该兜底，并在 trace 中记录停止原因。

本次只对齐控制流和 prompt 所需的终止语义，不修改当前 memory benchmark 参数：`top_k=10`、`max_steps=4`、`max_context_docs=25`、`max_tokens_per_step=96`、`max_answer_tokens=128` 和 `temperature=0.0` 均保持不变。源码的 `retrieval_count`、`global_max_num_paras` 和默认最大句数不直接移植，因为当前方法使用的是本地 dense retriever 和 memory benchmark 配置。

### Ingest metadata

`IRCoTRAG.prepare_sample()` 现在记录文档数、chunk 数以及 token 使用状态。IRCoT 的 prepare 阶段只执行 DenseRetriever 的 embedding/indexing，没有 LLM 调用，因此 `prepare_llm_*_tokens` 使用 `null`，并将 `prepare_token_usage_source` 标记为 `not_applicable`。

QA runner 会围绕实际的 `prepare_sample()` 或 `prepare_corpus()` 调用测量 `prepare_latency_ms`，并按生命周期写入 `metadata/{run_id}.jsonl`：逐题 corpus 每个 sample 一条，共享 corpus 每个 corpus 一条。汇总 metrics 同时记录 ingest record 数、错误数和 latency 总/平均值。

B/C 的 prompt 改动与我们之前的 memory 适配（`"context"` → `"conversation history context"`）**正交**——前者改指令内容，后者改领域措辞，两者可直接合并。

### 参数约定

| 参数 | 值 | 说明 |
|------|---|------|
| `top_k` | 10 | 每步检索 10 篇文档（与 naive 对齐） |
| `max_steps` | 4 | 最多 4 轮检索-推理循环 |
| `max_context_docs` | 25 | 累积上下文文档上限（10 × 2.5，保持 main 上相对 top_k 的比例） |
| `max_tokens_per_step` | 96 | 每步 CoT 推理最大 tokens |
| `max_answer_tokens` | 128 | 最终回答最大 tokens |
| `temperature` | 0.0 | 所有 LLM 调用 |

> 当前参数表不包含 sufficiency judge；`sufficiency_max_tokens` 和 `sufficiency_temperature` 仅存在于历史过渡 commit `509cdef5`。

### 运行命令

> 2026-07-23 方法更新后需重新运行。

```bash
# 7B LOCOMO (port 8006)
source .venv/bin/activate && python scripts/run_ircot_rag_locomo.py \
  --config configs/experiments/ircot_rag_locomo.yaml \
  --llm-base-url http://localhost:8006/v1

# 14B LOCOMO (port 8009)
source .venv/bin/activate && python scripts/run_ircot_rag_locomo.py \
  --config configs/experiments/ircot_rag_locomo_14b.yaml \
  --llm-base-url http://localhost:8009/v1

# LME sample100
source .venv/bin/activate && python scripts/run_ircot_rag_longmemeval.py \
  --config configs/experiments/ircot_rag_longmemeval_sample100.yaml

# LME full
source .venv/bin/activate && python scripts/run_ircot_rag_longmemeval.py \
  --config configs/experiments/ircot_rag_longmemeval.yaml
```

### 评估命令

#### 2026-07-23 方法更新后的当前评估

以下四组结果均使用 Qwen2.5-7B-Instruct 在 `http://localhost:8006/v1` 执行 simplify；四个命令在 `eval` tmux 会话的独立窗口中直接运行。

评估脚本未显式传入 `--semantic-model` 时，默认仍使用 `/raid5/zhiyangli/model/Qwen3-Embedding-0.6B`。这是评估阶段计算 semantic similarity 的本地模型，不是 simplify LLM，也不是检索阶段的 embedding 配置。下面的当前命令统一依赖脚本默认值。

```bash
# 7B LOCOMO
bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__locomo__qwen2.5-7b-instruct__seed42__top10__20260723-0638.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# 7B LME full
bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260723-0725.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# 14B LOCOMO
bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__locomo__qwen2.5-14b-instruct__seed42__top10__20260723-0637.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# 14B LME full
bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260723-0725.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

```bash
# LME sample100
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260618-0435.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260618-0436.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__locomo__qwen2.5-7b-instruct__seed42__top10__20260618-0445.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 评估结果

运行日期：2026-06-18；answer LLM：Qwen2.5-7B-Instruct @ localhost:8006。

| Benchmark | F1 | EM | BERT_F1 |
|-----------|-----|------|---------|
| LME sample100 | 0.457 | 0.330 | 0.607 |
| LME full (500) | 0.374 | 0.242 | 0.507 |
| LOCOMO (1540 QA) | 0.255 | 0.133 | 0.354 |

## 与 Adaptive RAG 的关系

IRCoT 可以看作是 Adaptive RAG 的 multi-step 策略的简化版——不做分类，所有问题都走迭代检索。区别在于：

- **IRCoT**：直接用每步的推理结果作为下一轮的检索 query（`retrieval_query = sentence`），检索-推理交替，不需要额外的 evidence extraction/query planning。
- **Adaptive multi-step**：先检索 → 提取 evidence → 用 planner 生成下一个 query → 再检索，有两个额外的 LLM 调用（evidence extraction + query planning）。

IRCoT 更精简，LLM 调用更少，但可能不如 Adaptive 的 planning + extraction 精确。

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2, port 8008。

```bash
.venv/bin/python scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo_14b.yaml
.venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_longmemeval_14b.yaml
.venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_longmemeval_sample100_14b.yaml
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-0616.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260621-0634.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/ircot__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260621-0646.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_ircot_rag_locomo.py --config configs/experiments/ircot_rag_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_ircot_rag_longmemeval.py --config configs/experiments/ircot_rag_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`ircot__locomo__meta-llama-3-70b-instruct__seed42__top10__20260730-2327`；MAB-LME RID：`ircot__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-1950`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。
## 2026-08-16：Qwen2.5-14B 刷新结果评估

使用 Qwen2.5-7B-Instruct @ `8006` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/ircot__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260814-2345.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/ircot__locomo__qwen2.5-14b-instruct__seed42__top10__20260814-2357.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
```
