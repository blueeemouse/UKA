# Memory Benchmark 实现规划

本文档记录在本框架中接入 LOCOMO 与 LongMemEval，并在其上运行 Memory 类方法和 RAG 类方法的实现计划。

## 背景

当前框架的 README 约定：所有方法最终通过统一的 `RAGMethod` 风格接口接入，上层 pipeline 只关心方法是否能完成索引/记忆构建、加载和回答问题。

Memory benchmark 与普通 RAG benchmark 的任务形式不同，但仍应复用统一 runner、统一配置系统、统一结果输出目录和统一 trace 结构。区别应体现在数据 schema 的可选字段、benchmark-specific metadata、方法 adapter 以及 metrics 上。

## 接口原则

Memory 方法和 RAG 方法都应接入同一套实验 runner，但不要求它们内部逻辑相同。

统一入口用于保证实验可比：

```text
prepare data -> build index / build memory -> load -> answer -> score -> report
```

对不同方法，`build_index` 的含义不同：

| 方法类型 | build_index / ingest 的含义 |
| --- | --- |
| Dense/BM25 RAG | 将历史对话切 chunk 后建立检索索引 |
| Long Context | 可为空，运行时直接拼接历史上下文 |
| Mem0/Zep/MemoryBank | 将历史对话写入 memory store |
| MemGPT/Letta | 初始化 agent memory，并写入历史对话 |

如果后续发现 `build_index` 名称对 memory 方法过于别扭，可以在基类中增加可选 `ingest()` 方法。但第一阶段建议复用 `build_index`，减少 pipeline 分支。

## 数据加载目标

LOCOMO 和 LongMemEval 的 dataloader 不应只输出普通 QA 样本，而应保留 memory benchmark 需要的信息。

目标是把原始数据统一成内部 `Sample`/`MemorySample` 表示，使方法不直接依赖原始 JSON 格式。

每条 QA 应至少包含：

```text
qid
dataset
question
answers
conversation_history
session_id / sample_id
question_type / category
evidence ids
timestamps
metadata
```

其中 `conversation_history` 是所有方法共同使用的历史来源：

| 方法 | 如何使用 conversation_history |
| --- | --- |
| RAG baseline | 切分为 chunks 并检索 |
| Long Context baseline | 直接拼接或按 token budget 截断 |
| Memory 方法 | 写入 memory store 后按 question 检索 |

## LOCOMO 数据格式观察

参考 `/home/lhz/code/Memory-in-the-LLM-Era/code/Dataset/LOCOMO/locomodemo.json`。

LOCOMO 原始 demo 是 list，每个元素对应一个对话样本：

```text
sample_id
qa[]
conversation
event_summary
observation
session_summary
```

`qa[]` 中每个问题包含：

```text
question
answer
evidence
category
```

`conversation` 中包含：

```text
speaker_a
speaker_b
session_1_date_time
session_1[]
session_2_date_time
session_2[]
...
```

每个 turn 可能包含：

```text
speaker
dia_id
text
img_url / blip_caption / query 等多模态相关字段
```

第一阶段建议只使用文本 `text`，但将 `img_url`、`blip_caption`、`query` 保存在 turn metadata 中，避免丢信息。

## LongMemEval 数据格式观察

参考 `/home/lhz/code/Memory-in-the-LLM-Era/code/Dataset/LONGMEMEVAL/longmemeval_demo.json`。

LongMemEval 原始 demo 是 list，每条记录包含：

```text
question_id
question_type
question
answer
question_date
haystack_dates[]
haystack_session_ids[]
haystack_sessions[]
answer_session_ids[]
```

`haystack_sessions` 是多 session 对话列表，每个 session 是若干 turn：

```text
role
content
```

`Memory-in-the-LLM-Era` 中提供的 `transform.py` 会将 LongMemEval 转成 LOCOMO-aligned schema，即：

```text
sample_id
qa[]
conversation
```

本框架不需要在一个 loader 中同时兼容多种输入格式。推荐原则是：数据预处理脚本负责把 raw 数据整理成项目约定格式，dataset loader 只负责加载该 dataset 的一种明确输入格式，并输出统一内部 schema。

| 输入格式 | 处理方式 |
| --- | --- |
| LOCOMO | `prepare_locomo.py` 生成 `data/processed/locomo.jsonl`，`locomo.py` 负责加载 |
| LongMemEval | `prepare_longmemeval.py` 生成 `data/processed/longmemeval.jsonl`，`longmemeval.py` 负责加载 |

如果后续决定复用 `Memory-in-the-LLM-Era` 的 LOCOMO-aligned LongMemEval 转换结果，也应放在 `prepare_longmemeval.py` 中处理，而不是让 runtime loader 同时分支兼容多种 raw schema。

## 是否使用同一个数据类

建议普通 RAG benchmark 和 Memory benchmark 共用一个基础 `Sample`，但允许 Memory benchmark 使用扩展字段。

推荐结构：

```text
Sample
ConversationTurn
```

`Sample` 保留通用字段：

```text
qid
question
answers
supporting_doc_ids
metadata
```

Memory benchmark 额外使用：

```text
conversation_history
session_id
user_id
timestamp
task_type
```

这样 RAG benchmark 不需要填 memory 字段，Memory benchmark 也不需要另起一套完全不兼容的数据结构。

## 评估指标与运行时记录

当前框架 README 规划的指标包括：

```text
EM / F1
Recall@k / MRR / NDCG
LLM-as-Judge
token / latency / cost
LOCOMO J-score
LongMemEval metrics
```

参考 `Memory-in-the-LLM-Era/code/eval.py`，现有 memory 评估还使用：

```text
F1
METEOR
ROUGE-1/2/L
BLEU-1/2/3/4
semantic similarity
BERTScore F1
category-wise average
context_tokens for LongMemEval
```

评估相关信息分两类：运行时必须记录的信息，以及可后处理计算的性能指标。

运行时必须记录的信息包括：

```text
latency
token usage
cost
retrieved docs / retrieved memories
memory write time
memory read time
index / memory store path
method config snapshot
model config snapshot
```

这些信息如果运行时不记录，事后通常无法可靠恢复。

性能指标可以后处理计算，因为 predictions 中会保存原始回答、gold answer、question、metadata 和 retrieved evidence。包括：

```text
EM / F1
ROUGE / BLEU / METEOR
BERTScore
semantic similarity
LLM-as-Judge
category-wise averages
```

本框架中建议将指标分成四类：

| 类别 | 指标 | 目的 |
| --- | --- | --- |
| 答案质量 | EM, F1, ROUGE, BLEU, METEOR, BERTScore, semantic similarity, LLM judge | 判断回答是否正确 |
| 记忆能力 | category/question_type 分组得分，evidence hit rate，memory retrieval recall | 判断哪类记忆能力强/弱 |
| 检索质量 | recall@k, MRR, NDCG, retrieved evidence hit | 判断是否找到了证据 |
| 系统指标 | latency, token usage, cost, memory write time, memory read time, index size | 做系统分析和成本分析 |

第一阶段运行时至少保存：

```text
raw response
gold answer
retrieved docs / memories
latency
token usage
cost
category / question_type
evidence ids
```

第一阶段后处理至少实现：

```text
F1
ROUGE-L
semantic similarity
category-wise average
latency / token / cost trace
```

之后再补：

```text
LLM-as-Judge
BERTScore
evidence hit rate
LOCOMO J-score
LongMemEval task-specific metrics
```

## 需要新增的文件

### 数据 schema

```text
src/ragbench/data/schema.py
```

原因：当前 README 已经规划统一 `Sample`，但代码中还没有落地。LOCOMO/LongMemEval 需要 conversation history、category、evidence、timestamp 等字段，必须先定义内部标准结构。

### 数据 loader

```text
src/ragbench/data/loaders/locomo.py
src/ragbench/data/loaders/longmemeval.py
```

原因：两个 benchmark 原始格式不同，不能让每个 method 自己解析数据。loader 负责把原始 JSON 转成统一 `Sample` 列表或 JSONL。

每个 dataset 使用自己的 loader，但所有 loader 输出同一内部 schema。框架不要求“所有 dataset 只用一个 dataloader”。

### 数据准备脚本

```text
scripts/prepare_data/prepare_locomo.py
scripts/prepare_data/prepare_longmemeval.py
```

原因：将 raw 数据转换到 `data/processed/`，方便重复实验、抽样和版本管理。

### 数据配置

```text
configs/datasets/locomo.yaml
configs/datasets/longmemeval.yaml
```

原因：记录数据路径、split、抽样数量、类别字段、是否使用完整 history 等，避免把数据参数写死在代码里。

### 方法配置

```text
configs/methods/long_context.yaml
configs/methods/bm25_rag.yaml
configs/methods/dense_rag.yaml
configs/methods/mem0.yaml
configs/methods/zep.yaml
configs/methods/memorybank.yaml
```

原因：Memory benchmark 需要同时跑 RAG baseline 和 Memory 方法。方法配置用于固定 top_k、chunking、memory write scope、storage backend 等。

方法配置应尽量做到跨 benchmark 复用。例如 `configs/methods/dense_rag.yaml` 可以同时用于 LOCOMO 和 LongMemEval；benchmark-specific 的差异放在 dataset config 或 experiment config 中。只有方法确实需要针对某个 benchmark 特殊设置时，才在 experiment config 中用 overrides 覆盖。

### 方法 adapter

```text
src/ragbench/methods/classic/long_context.py
src/ragbench/methods/classic/bm25_rag.py
src/ragbench/methods/classic/dense_rag.py
src/ragbench/methods/memory/mem0.py
src/ragbench/methods/memory/zep.py
src/ragbench/methods/memory/memorybank.py
```

原因：所有方法需要适配统一 runner。RAG baseline 用于对照，Memory 方法用于系统比较。

### 指标

```text
src/ragbench/metrics/memory_qa.py
src/ragbench/metrics/memory_retrieval.py
src/ragbench/metrics/cost.py
```

原因：Memory benchmark 不只需要 QA 正确率，还需要按类别统计、证据命中、检索质量和系统成本。

### 实验配置

```text
configs/experiments/locomo_smoke.yaml
configs/experiments/longmemeval_smoke.yaml
configs/experiments/memory_matrix.yaml
```

原因：先跑 smoke test，再跑两个 benchmark × 多方法的正式矩阵。

### benchmark 文档

```text
docs/benchmark_notes/locomo.md
docs/benchmark_notes/longmemeval.md
```

原因：记录数据来源、原始字段、转换逻辑、类别含义、评估方式和已知坑。

### 方法文档

```text
docs/method_notes/mem0.md
docs/method_notes/zep.md
docs/method_notes/memorybank.md
docs/method_notes/rag_memory_baselines.md
```

原因：记录每个方法的依赖、环境、配置、改动、运行成本和复现实验命令。

## 配置模板现状

当前本仓库的 `configs/` 目录只有 `.gitkeep`，还没有可执行 YAML 模板。

可参考 `Memory-in-the-LLM-Era/code/Config/` 中的配置，例如：

```text
mem0.yaml
zep.yaml
memorybank.yaml
sota.yaml
```

但本框架需要拆成 dataset/method/model/retriever/experiment 多层配置，而不是每个 method 一个大 YAML。

## 第一阶段推荐实现顺序

1. 实现 `schema.py`。
2. 实现 LOCOMO loader 和 `prepare_locomo.py`。
3. 实现 LongMemEval loader 和 `prepare_longmemeval.py`。
4. 实现 Long Context、BM25 RAG、Dense RAG 三个 baseline。
5. 实现基础 QA 指标和 category-wise 汇总。
6. 跑 `locomo_smoke.yaml` 与 `longmemeval_smoke.yaml`。
7. 接入 Mem0。
8. 接入 Zep 或 MemoryBank。
9. 扩展到 `memory_matrix.yaml`。

## 公平性约定

Memory 类方法和 RAG 类方法在同一 benchmark 上比较时，应固定：

```text
LLM
embedding model
temperature
max output tokens
top_k
chunk size / overlap
history 使用范围
是否允许测试时更新 memory
是否按 user/session 隔离 memory
是否计入 memory write 成本
```

默认第一版约定：

```text
先写入历史，再回答问题
评测过程中不使用 ground truth 更新 memory
每个 sample/user/session 隔离 memory
Memory 写入成本和读取成本都计入系统指标
```
