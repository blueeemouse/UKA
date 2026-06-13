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

## 分支处理

当前不合并 main worktree。第一阶段只按路径迁移必要文件：

- `src/ragbench/retrievers/dense.py`
- `src/ragbench/methods/classic/naive_rag.py`

暂不迁移：

- `rerank_rag`
- `subquery_rag`
- `adaptive_rag`
- main worktree 中面向 HotpotQA/NQ/TriviaQA 的运行脚本

后续扩展其它 RAG 方法时，再按方法逐个迁移并保持上述 memory benchmark 约定。
