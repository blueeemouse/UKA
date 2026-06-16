# RAG 类方法迁移到 Memory Benchmark 的约定

本文档记录把普通 RAG 方法迁移到 LOCOMO 和 LongMemEval 这两个 memory benchmark 时需要遵守的约定。目标是让 RAG baseline 和 memory 类方法在同一个 benchmark runner、同一套输出格式、同一套主要参数口径下可比较。

## 样本粒度

- LOCOMO：一条原始 conversation 对应一个 `Sample`，这个 `Sample` 下有多个 QA，存放在 `sample.qa_items`。
- LongMemEval：一个 question-specific haystack 对应一个 `Sample`，这个 `Sample` 下通常只有一个 QA，存放在 `sample.qa_items`。
- RAG 类方法必须使用 `run_memory_benchmark()`，不要使用普通 QA benchmark 的 `run_method()`。
- `run_memory_benchmark()` 的流程是：每个 `Sample` 调一次 `prepare_sample()`，然后回答该 `Sample` 下所有 `qa_items`。

## `conversation_turns` 和 `context_docs`

两个字段都由 loader 从同一段 history 构造出来，主要区别是接口语义：

- `sample.conversation_turns` 是 message/turn 表示，适合 memory 方法 ingest。
- `sample.context_docs` 是 retrieval/document 表示，适合 RAG 方法建索引和检索。

Memory 方法通常需要 speaker、role、session、timestamp、消息顺序、按 speaker 视角构造 user/assistant message 等信息，所以统一使用 `sample.conversation_turns`。

RAG 方法需要的是 `Document` 列表，用于 embedding、top-k 检索和 prompt context 拼接，所以统一使用 `sample.context_docs`。

约定如下：

```text
Memory methods ingest sample.conversation_turns.
RAG methods index sample.context_docs.
```

## Chunking 口径

第一阶段只迁移 `naive_rag`，不引入 session-level 或 sliding-window chunking。

`NaiveRAGConfig.chunk_mode="paragraph"` 在 memory benchmark 中表示：直接使用 loader 提供的 `sample.context_docs`，不额外切分。

当前 LOCOMO 和 LongMemEval loader 提供的是 turn-level `context_docs`，所以 `chunk_mode="paragraph"` 实际对应 turn-level retrieval。

这里保留 `paragraph` 这个名字是为了和 main worktree 中已有 RAG 方法兼容；不额外新增 `provided` 这类 alias，避免引入新的配置口径。

## Prompt 口径

迁移到 memory benchmark 的 RAG 方法应共享同一套 answer prompt，除非某个方法明确是在研究 prompting。

### 迁移背景：main 上三种 RAG 的 prompt 一致性

在 main 分支（commit `975e27dd`），`naive_rag.py`、`rerank_rag.py`、`subquery_rag.py` 的 answer prompt **完全相同**（变量名略有差异，子类为 `ANSWER_SYSTEM` / `ANSWER_TEMPLATE`，但内容一致）：

```
System: "You are a precise question-answering assistant. Use ONLY the provided
context to answer..."

Template: "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
```

因此迁移到 memory benchmark 时，三者统一替换为同一套 memory-aware 版本（见下）。

### 同名 Prompt 迁移一致性准则

当多个 RAG 方法在 main 分支上共享相同的 prompt（不仅是相同的变量名，而是语义一致的 prompt），迁移到 memory benchmark 后它们也应保持相同的对应 prompt，适配方式也一致。例如 naive_rag、rerank_rag、subquery_rag、adaptive_rag 在 main 上的 answer prompt 完全相同，因此迁移后全部替换为同一套 memory-aware `DEFAULT_SYSTEM` / `DEFAULT_PROMPT_TEMPLATE`。

这个准则的意图是：**迁移不改方法间原有的可比性**。如果某方法引入了额外 prompt（如 subquery 的 decompose、adaptive 的 classify），这些额外 prompt 按各自职责分析是否需要适配，不受本准则约束。

### 迁移后：answer prompt

默认 system prompt 固定为：

```python
DEFAULT_SYSTEM = (
    "You are a precise question-answering assistant. Use ONLY the provided "
    "conversation history context to answer. If the answer is a named entity, "
    "date, number, or short phrase, reply with that span only. If the provided "
    "history does not contain enough information, answer as specifically as "
    "possible from the available history and do not introduce unrelated outside facts."
)
```

默认 prompt template 固定为：

```python
DEFAULT_PROMPT_TEMPLATE = """Conversation history context:
{context}

Question: {question}
Answer:"""
```

后续如果迁移 `rerank_rag`、`subquery_rag`、`adaptive_rag`，最终回答阶段也应遵守这个 prompt 口径。

### SubQuery RAG 的分解 prompt

SubQuery RAG 在回答前有一个额外的**问题分解阶段**，使用 `DECOMPOSE_SYSTEM` 和 `DECOMPOSE_TEMPLATE`（`subquery_rag.py:23-31`）。这两个 prompt 从 main 分支**原封不动照搬过来，未做任何改动**，因为它们的职责是纯逻辑分解（"Break a complex question into 2-4 simple sub-questions"），不涉及 context/conversation 语义，不需要适配。

### Rerank RAG 的 prompt

Rerank RAG 的 answer prompt 与 Naive RAG 完全一致（无额外 prompt），仅在检索阶段多了一个 cross-encoder reranker。

## 参数口径

为了和 memory 类方法同台比较，第一阶段 `naive_rag` 默认参数和 memory 方法主口径对齐：

- `top_k: 10`
- `max_tokens: 128`
- `temperature: 0.0`
- answer LLM 使用同一个 `configs/models/qwen25-7b-instruct-vllm.yaml`
- embedding model 使用同一个 `configs/models/all-minilm-l6-v2.yaml`

正式实验仍以 YAML 为准，CLI override 只用于临时调试。

## 运行脚本约定

Memory benchmark 的 RAG 运行脚本不能直接复用 main worktree 中面向 HotpotQA/NQ/TriviaQA 的普通 QA RAG 脚本，因为普通 QA runner 是“一 sample 一 question”，而 memory benchmark runner 是“一 sample/history 对应一批 QA”。

第一阶段新增两个 dataset 专用脚本：

- `scripts/run_naive_rag_locomo.py`
- `scripts/run_naive_rag_longmemeval.py`

它们遵循 memory 方法脚本的结构：

- 读取 experiment YAML
- resolve method/dataset/llm/embedder config
- 记录 run invocation、resolved config、git 信息
- 使用 `run_memory_benchmark()` 写出 predictions、traces、metrics
- run_id 遵守 `{method}__{dataset}__{model}__seed{seed}__top{top_k}__{timestamp}` 规范，除非 YAML 或 CLI 显式指定 `run_id`

## 环境记录

当前可用环境为：

```bash
source /home/lhz/code/LLM-KnowledgeArena/.venv/bin/activate
```

该环境使用 Python 3.11.15，已确认可导入 `tenacity`、`openai`、`sentence_transformers`、`yaml`、`numpy`。

RAG 基础环境至少需要：

- `numpy`
- `pyyaml`
- `tenacity`
- `openai`
- `sentence-transformers`
- `torch`

默认使用 `http://localhost:8006/v1` 作为 answer LLM endpoint；如运行时服务端口变化，可用 CLI 的 `--llm-base-url` 临时覆盖。

已用 `.venv` 完成 LOCOMO 和 LongMemEval 极小样本 smoke run，确认 embedding 加载、检索、LLM 回答、predictions/traces/metrics 写出流程可用。

## 运行命令

LOCOMO 全量：

```bash
source .venv/bin/activate && python scripts/run_naive_rag_locomo.py \
  --config configs/experiments/naive_rag_locomo.yaml
```

LongMemEval 100-sample 采样：

```bash
source .venv/bin/activate && python scripts/run_naive_rag_longmemeval.py \
  --config configs/experiments/naive_rag_longmemeval_sample100.yaml
```

LongMemEval 全量：

```bash
source .venv/bin/activate && python scripts/run_naive_rag_longmemeval.py \
  --config configs/experiments/naive_rag_longmemeval.yaml
```

Rerank RAG - LOCOMO 全量：

```bash
source .venv/bin/activate && python scripts/run_rerank_rag_locomo.py \
  --config configs/experiments/rerank_rag_locomo.yaml
```

Rerank RAG - LongMemEval 100-sample 采样：

```bash
source .venv/bin/activate && python scripts/run_rerank_rag_longmemeval.py \
  --config configs/experiments/rerank_rag_longmemeval_sample100.yaml
```

Rerank RAG - LongMemEval 全量：

```bash
source .venv/bin/activate && python scripts/run_rerank_rag_longmemeval.py \
  --config configs/experiments/rerank_rag_longmemeval.yaml
```

SubQuery RAG - LOCOMO 全量：

```bash
source .venv/bin/activate && python scripts/run_subquery_rag_locomo.py \
  --config configs/experiments/subquery_rag_locomo.yaml
```

SubQuery RAG - LongMemEval 100-sample 采样：

```bash
source .venv/bin/activate && python scripts/run_subquery_rag_longmemeval.py \
  --config configs/experiments/subquery_rag_longmemeval_sample100.yaml
```

SubQuery RAG - LongMemEval 全量：

```bash
source .venv/bin/activate && python scripts/run_subquery_rag_longmemeval.py \
  --config configs/experiments/subquery_rag_longmemeval.yaml
```

## 评估命令

运行完成后，用 `scripts/eval_memory_predictions.sh` 评估 predictions（自动设置 `NLTK_DATA`、`HF_HOME` 等环境变量，使用 `.venv-eval/bin/python`）。`$RUN_ID` 替换为实际 run_id。

```bash
bash scripts/eval_memory_predictions.sh \
  --benchmark <locomo|longmemeval> \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/$RUN_ID.predictions.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

评估报告输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/reports/$RUN_ID.memory_eval.{json,md}`，包含 raw 和 simplified 两组指标。

## 运行记录

每次运行自动在 `<output_dir>/logs/<run_id>.config.json` 中记录以下信息（见各脚本中的 `_write_resolved_config()`、`_run_invocation()`、`_git_info()`）：

- **实验配置**：完整的 experiment YAML 内容
- **Git 信息**：当前 branch、HEAD commit、worktree 是否 dirty、`git status --short`
- **Resolved config**：逐层 resolve 后的最终配置（method / dataset / llm / embedder / reranker）
- **Invocation**：完整的 Python 可执行路径、所有 argv、cwd
- **运行参数**：seed、torch_seed_info、include_categories 等

此外 `run_memory_benchmark()` 自动写出：
- `<run_id>.predictions.json`：每个 QA 的输入/回答
- `<run_id>.traces.json`（当 `save_traces=True`）：每步检索结果、prompt、token 用量、延迟
- `<run_id>.memory_eval.{json,md}`：评估报告

## 分支处理

当前不合并 main worktree。第一阶段只按路径迁移必要文件。

已迁移：

- `src/ragbench/retrievers/dense.py`
- `src/ragbench/retrievers/reranker.py`
- `src/ragbench/methods/classic/naive_rag.py`
- `src/ragbench/methods/process/rerank_rag.py`
- `src/ragbench/methods/process/subquery_rag.py`
- `src/ragbench/methods/process/adaptive_rag.py`

暂不迁移：

- main worktree 中面向 HotpotQA/NQ/TriviaQA 的运行脚本

后续扩展其它 RAG 方法时，再按方法逐个迁移并保持上述 memory benchmark 约定。

### 文件迁移方式

首选 `git cherry-pick`，保留原始 commit 信息和作者归属，且当 commit 内容干净时可以一行完成迁移。当 cherry-pick 不合适时（如目标文件的引入 commit 包含大量无关修改），退而使用手动搬运。

手动搬运流程：

1. 记录 main worktree 中源文件的路径和当前 HEAD commit（见下面 provenance 记录）。
2. 对纯工具文件（如 `dense.py`、`reranker.py`）：从 main worktree 直接复制到当前 branch，不作修改。
3. 对需要适配的方法文件（如 `naive_rag.py`、`rerank_rag.py`）：照搬结构后手动修改 prompt、参数默认值等。
4. 运行脚本、YAML 配置文件不来自 main worktree，直接在当前 branch 新建。

当前迁移文件的 main 侧 provenance（基于 main worktree commit `975e27dd`）：

| 目标文件 | 源路径 (main worktree) | 改动说明 |
|----------|----------------------|---------|
| `src/ragbench/retrievers/dense.py` | 同路径 | 无 |
| `src/ragbench/retrievers/reranker.py` | 同路径 | 无 |
| `src/ragbench/methods/classic/naive_rag.py` | 同路径 | prompt 替换为 memory-aware 版本；`method_name` 改为 `naive_rag`；`DEFAULT_PROMPT_TEMPLATE` 中 `Context:` → `Conversation history context:` |
| `src/ragbench/methods/process/rerank_rag.py` | 同路径 | 同上 prompt 替换；`retrieve_top_k` 默认 20，`rerank_top_k` 默认 10；`method_name` 改为 `rerank_rag` |
| `src/ragbench/methods/process/subquery_rag.py` | 同路径 | 回答 prompt 替换同上；分解 prompt（`DECOMPOSE_SYSTEM` / `DECOMPOSE_TEMPLATE`）照搬不做修改；`top_k` 默认 10（per sub-query），`rerank_top_k` 默认 10（merge 后 top-k）；`method_name` 改为 `subquery_rag`；新增 `method_name` 字段到 `SubQueryRAGConfig` |
| `src/ragbench/methods/process/adaptive_rag.py` | 同路径 | 回答 prompt（`ANSWER_SYSTEM`/`ANSWER_TEMPLATE`）替换为 memory-aware `DEFAULT_SYSTEM`/`DEFAULT_PROMPT_TEMPLATE`；`CLASSIFY_SYSTEM`/`CLASSIFY_TEMPLATE` 从泛用 "external information/documents" 适配为 "conversation history/conversation turns"；其余 prompt（`NO_RETRIEVAL`/`NEXT_QUERY`/`EVIDENCE`）照搬不做修改；`top_k` 默认 10；新增 `_format_context()`；`method_name` 改为 `adaptive_rag` |

## Rerank RAG 参数约定

Rerank RAG 采用两阶段检索：

1. 第一阶段 dense retrieval：从 `sample.context_docs` 中检索 `retrieve_top_k=20` 个候选。
2. 第二阶段 cross-encoder reranker（BGE-reranker-v2-m3）：对 20 个候选重排序，保留 `rerank_top_k=10` 个用于最终 prompt。

`rerank_top_k=10` 与 memory 类方法的 `top_k=10` 对齐；`retrieve_top_k=20` 保证 reranker 有足够候选池。

Reranker 模型路径：`/raid5/zhiyangli/model/bge-reranker-v2-m3`，使用 `sentence-transformers.CrossEncoder` 加载。

## SubQuery RAG 参数约定

SubQuery RAG 将原始问题分解为 2-4 个子问题，每个子问题独立检索，最后合并去重后生成回答：

1. 分解阶段：LLM 将原始 question 分解为子问题列表（`DECOMPOSE_SYSTEM` / `DECOMPOSE_TEMPLATE`，temperature=0.0）。若分解失败则回退为 `[original_question]`（`subquery_rag.py:68`）。
2. 检索阶段：每个子问题用 dense retriever 检索 `top_k=10` 个文档。
3. 合并阶段（`subquery_rag.py:125-133`）：按 `doc_id` 去重（同一文档被多个子查询命中时保留最高 dense score），按 score 降序排序后取 `rerank_top_k=10` 个作为最终上下文。
4. 回答阶段：使用内存适配版 prompt 生成最终答案。

### `rerank_top_k` ≠ 真正的 rerank

注意 SubQuery RAG 的 `rerank_top_k` 并**不是** cross-encoder 重排序。它只是一个参数名借用（来自 main 原始代码），实际做的是：把所有子查询的结果拼在一起 → `doc_id` 去重（保留最高 score）→ 按 dense retrieval score 排序 → 截取 top-k。整个过程没有引入额外的 reranker 模型，因此 YAML 中不需要（也不能有）`reranker` section。

### `top_k=10` per sub-query 的理由

`top_k=10`（而非 main 原始的 `top_k=5`）是为了应对分解失败场景：当 LLM 无法将问题分解为子问题时会回退为单个原始查询 → 单一查询检索 10 篇文档 → 最终上下文仍有 10 篇，与 naive_rag 的 `top_k=10` 对齐。正常分解场景下（3 个子查询），3×10=30 篇候选 → 去重后取 top 10，候选池充足。

## SubQuery RAG 评估结果

运行日期：2026-06-15；answer LLM：Qwen2.5-7B-Instruct @ localhost:8006；embedding：all-MiniLM-L6-v2。

| Benchmark | F1 | EM | BERT_F1 | 运行时间 |
|-----------|-----|------|---------|---------|
| LME sample100 | 0.508 | 0.370 | 0.642 | ~67s |
| LME full (500) | 0.397 | 0.248 | 0.517 | ~428s |
| LOCOMO (1540 QA) | 0.225 | 0.097 | 0.292 | ~977s |

对比 Naive RAG baseline：LME sample100 F1 从 0.476 提升至 0.508（+3.2pp），但 LME full F1 从 0.405 降至 0.397（-0.8pp），LOCOMO F1 从 0.263 降至 0.225（-3.8pp）。说明子问题分解在采样小样本上有正向效果，但全量上分解失败或引入冗余噪声可能损害整体性能，尤其是在 LOCOMO 的多轮对话场景中（分解出的子问题可能偏离对话上下文）。

评估命令：

```bash
# LME sample100 (run_id: ...20260615-1218)
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260615-1218.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full (run_id: ...20260615-1219)
bash scripts/eval_memory_predictions.sh \
  --benchmark longmemeval \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__longmemeval__qwen2.5-7b-instruct__seed42__top10__20260615-1219.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LOCOMO (run_id: ...20260615-1219)
bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/subquery_rag__locomo__qwen2.5-7b-instruct__seed42__top10__20260615-1219.jsonl \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
  --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Adaptive RAG

Adaptive RAG 已迁移，详细笔记见 [adaptive_rag.md](adaptive_rag.md#memory-bench-迁移适配)。迁移要点：answer prompt 替换为 memory-aware 版本；classify prompt 做 conversation history 语义适配；其余 prompt 照搬不修改。
