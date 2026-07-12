# A-MEM Method Note

本文档记录本项目接入 A-MEM 时的设计约定。A-MEM 第一版以 Memory-in-the-LLM-Era 的实现为主参考：turn-level ingestion、dense retriever、`AgenticMemorySystem.add_note()` 生命周期、answer 阶段只使用 top-k retrieved notes 都按它的代码理解。MemoryData 只作为 adapter 化与 recall/source tracking 的辅助参考，不追求 MemoryData 实验配置或数值复现。

## 参考实现

| 来源 | 路径 | 用途 |
|------|------|------|
| 官方源码 | `third_party/a-mem` | 方法核心逻辑，作为 git submodule 锁定版本 |
| Memory-in-the-LLM-Era | `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/amem/` | 第一版主参考；参考原始 runner 的 turn-level ingestion、dense retrieval、top-k answer context 与 A-MEM core 调用方式 |
| MemoryData | `/home/lhz/code/all_mem/MemoryData/methods/a_mem/a_mem_adapter.py` | 辅助参考；参考 adapter 化与 source tracking；其 link expansion 行为保留为可选配置，不作为默认 |

## 实现口径

第一版不复现 MemoryData 的 `retrieve_num=2`、Qwen3-8B、Qwen3-Embedding-4B 等实验配置，而是沿用本项目现有 memory 方法的模型与超参数口径。方法行为优先贴近 Memory-in-the-LLM-Era：逐 turn 写入、默认 dense 检索、每个 turn 形成一个 A-MEM note，answer 阶段默认只使用 top-k retrieved notes。

## Submodule 与环境

A-MEM 官方源码作为 submodule 锁定到 `third_party/a-mem`：

```bash
git submodule add https://github.com/WujiangXu/AgenticMemory third_party/a-mem
git submodule update --init --recursive third_party/a-mem
```

当前机器根分区空间有限时，不要把 A-MEM venv 和 uv cache 放在项目根目录或 `/home/lhz/.cache/uv`。推荐把 venv 与 cache 放到 `/raid5`，再在项目根目录创建 `.venv-amem` symlink。

如果 `.venv-amem` 已存在但依赖安装中断，可先删除后重建：

```bash
rm -rf .venv-amem
```

创建 A-MEM 专用环境（推荐）：

```bash
mkdir -p /raid5/lhz/venvs/LLM-KnowledgeArena /raid5/lhz/uv-cache
UV_CACHE_DIR=/raid5/lhz/uv-cache uv venv /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem --python 3.11
ln -sfn /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem .venv-amem
```

A-MEM 官方 `requirements.txt` 包含 `torch`、`transformers`、`sentence-transformers`、`litellm` 等较重依赖。完整安装命令：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python -e . -r third_party/a-mem/requirements.txt
```

如果网络下载 `torch`/`triton` 较慢或需要控制 torch 版本，建议先按机器 CUDA/CPU 情况单独安装 torch，再安装其余 requirements。A-MEM 第一版只需要 sentence-transformers embedding，CPU torch 即可跑通：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.4.1
```

如需 CUDA 12.1 wheel，可改用：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python \
  --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.4.1
```

安装项目与其余 A-MEM 依赖：

```bash
UV_CACHE_DIR=/raid5/lhz/uv-cache uv pip install --python .venv-amem/bin/python -e . \
  numpy sentence-transformers scikit-learn nltk rank-bm25 openai litellm \
  rouge-score bert-score tqdm pandas python-dotenv pytest
```

本项目 wrapper 不要求 `third_party/a-mem` 是标准 Python package；实现时可通过配置的 `source_path` 将 submodule 根目录加入 `sys.path` 后 import `memory_layer.py`。

## Ingestion 粒度

第一版按 turn 写入 A-MEM，即每个对话 turn 对应一个 `MemoryNote`。

Memory-in-the-LLM-Era 的 A-MEM runner 在 `simple_qa.py` 中逐 turn 写入：

```python
for _, turns in sample.conversation.sessions.items():
    for turn in turns.turns:
        conversation_text = f"Speaker {turn.speaker} says : {turn.text}"
        agent.add_memory(conversation_text, time=turns.date_time)
```

`agent.add_memory()` 底层调用 A-MEM core 的 `add_note()`：

```python
def add_memory(self, content, time=None):
    self.memory_system.add_note(content, time=time)
```

因此 A-MEM core 不要求预先切 chunk。`add_note(content, time=...)` 会把传入文本作为一个 memory note 处理。

MemoryData 的 `agent_chunk_size` 属于 MemoryData benchmark/AgentWrapper 层面的 context chunking，不是 A-MEM core 的必需参数。本项目第一版不主动按 `chunk_size` 切分；如后续需要复现 MemoryData chunk-level 行为，再增加 `ingest_granularity: turn|chunk` 配置。

## Recall Source Tracking

每个 A-MEM note 必须保留其来源 metadata：

| 数据集 | 最低需要保留的 source metadata |
|--------|--------------------------------|
| LOCOMO | `session_id`, `turn_index`; 如果 loader 提供 source ids，原样保留 |
| LongMemEval | `haystack_session_id`; 如果能定位到 session 内 message/turn，也一并保留 |

Answer 阶段返回 recall metadata 时，不能只看 root retrieved notes，也要合并 linked neighbor notes 的 source ids。这样 A-MEM 的 link expansion 不会让 recall 统计丢失来源。

## Retriever 模式

第一版默认使用 dense retriever。

MemoryData 的 `hybrid_a_mem.yaml` 没有显式设置 `a_mem_retriever_type`，初始化默认值是 `dense`：

```python
retriever_type=agent_config.get('a_mem_retriever_type', 'dense')
```

MemoryData adapter 支持 `hybrid`，但它不是默认实验配置。hybrid 不是 dense top-k 和 sparse top-k 的 union，而是对同一 corpus 同时计算 BM25 score 和 semantic score，归一化后线性加权：

```python
hybrid_score = bm25_weight * bm25_score + (1.0 - bm25_weight) * semantic_score
```

## Link Expansion

A-MEM 写入 `add_note()` 时会在已有 memories 中检索近邻，并由 LLM 判断是否建立或更新 links。原始 A-MEM 代码在 `process_memory()` 中调用：

```python
neighbor_memory, indices = self.find_related_memories(note.content, k=5)
```

如果 LLM 判断需要连接，会更新 `MemoryNote.links`。

Memory-in-the-LLM-Era 的 answer 阶段不展开 links。它调用 `find_related_memories_raw(query, k)`，返回 dense retriever 的 top-k memories 后直接拼入 answer context。

MemoryData 在 answer 检索阶段只做一次 root search，然后额外展开 root note 的 links：

```python
indices = self.memory_system.retriever.search(question, self.retrieve_k)

for index in indices:
    root_memory = all_memories[index]
    grouped_memories = [root_memory]

    for neighbor in root_memory.links or []:
        grouped_memories.append(neighbor_memory)
```

MemoryData 的行为因此是：

```text
root notes = retriever.search(question, top_k)
context notes = root notes + each root note.links
```

这不是第二次 dense retrieval；neighbor notes 来自 A-MEM 在写入/evolution 阶段维护的 `MemoryNote.links`。最终送给 answer LLM 的 note 数可能超过 `top_k`。

本项目第一版默认跟随 Memory-in-the-LLM-Era：

```yaml
expand_linked_neighbors: false
```

如果后续需要参考 MemoryData 的 link expansion 行为，可显式开启：

```yaml
expand_linked_neighbors: true
```

## Memory LLM 配置

A-MEM 有两个 LLM 使用阶段：

- `memory_llm`：写入阶段使用，用于 `MemoryNote` 的 context、keywords、tags 抽取，以及 evolution/link 判断。
- `answer_llm`：answer 阶段使用，用于根据 retrieved memories 生成最终短答案。

第一版保留 A-MEM 官方/Memory-in-the-LLM-Era 的写入阶段默认口径：

```yaml
memory_llm_temperature: 0.7
memory_llm_max_tokens: 2000
```

参考依据是 A-MEM 官方 `get_completion(..., temperature=0.7)` 默认使用 0.7，且 `max_tokens=2000`。本项目的 `MemoryBank` 也使用较高 temperature 做 memory construction（summarization/personality extraction），因此 A-MEM 的 memory construction 阶段不强行改成 deterministic。

最终 answer 阶段仍保持本项目 memory 方法统一口径：

```yaml
temperature: 0.0
answer_max_tokens: 128
```

如需做严格可复现实验，可另建 deterministic 配置，将 `memory_llm_temperature` 设为 `0.0`；默认 `amem.yaml` 保持官方 A-MEM 口径。

## 运行命令

当前机器上 A-MEM 正式跑数沿用已有 vLLM 端口：7B 使用 `8005`，14B 使用 `8009`。A-MEM 的写入阶段 `memory_llm` 和最终 answer 阶段 `answer_llm` 使用同一个模型端口。

7B：

```bash
.venv-amem/bin/python scripts/run_amem_locomo.py \
  --config configs/experiments/amem_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8005/v1

.venv-amem/bin/python scripts/run_amem_longmemeval.py \
  --config configs/experiments/amem_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
  --memory-llm-base-url http://localhost:8005/v1
```

14B：

```bash
.venv-amem/bin/python scripts/run_amem_locomo.py \
  --config configs/experiments/amem_locomo.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8009/v1

.venv-amem/bin/python scripts/run_amem_longmemeval.py \
  --config configs/experiments/amem_longmemeval.yaml \
  --llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
  --memory-llm-base-url http://localhost:8009/v1
```

## 运行中观察

LOCOMO 的早期 A-MEM 7B 输出中出现过 `yesterday`、`Last year` 这类相对时间答案。它们可能来自 retrieved conversation 的原文表达，并且在完整对话语境中可以推理到 gold answer（如具体日期或年份），因此不应直接归类为代码错误。

这个现象更适合归因于 answer prompt 和 LLM 能力：当前 prompt 要求 `short phrase` 和 `exact words from the context whenever possible`，但没有明确要求把相对时间归一化为评测期望的绝对日期/年份。后续分析 A-MEM LOCOMO temporal 类别时，应单独检查这类相对时间表达对 simplified F1/EM 的影响；如需 ablation，可尝试在 answer prompt 中增加“若问题需要日期/年份，基于上下文推理并输出绝对时间”的约束。

## Trace 字段

A-MEM 的 `Trace.extra` 建议记录以下字段：

| 字段 | 含义 |
|------|------|
| `n_memories` | 当前 sample ingest 后 A-MEM store 中的 memory note 总数；turn-level ingestion 下通常接近 turn 数 |
| `memory_add_count` | `prepare_sample()` 阶段调用 `add_note()` 的次数；用于确认 ingestion 粒度和估算写入阶段 LLM 调用量 |
| `n_retrieved` | 本次 query 通过 dense root search 返回的 root note 数量，通常不超过 `top_k` |
| `n_context_memories` | 最终放入 answer prompt 的 note 数量；默认等于 `n_retrieved`，仅当 `expand_linked_neighbors=true` 时可能超过 `top_k` |
| `expand_linked_neighbors` | 是否参考 MemoryData 展开 root notes 的 linked neighbors；第一版默认 `false` |
| `retriever_type` | A-MEM 检索模式；第一版默认 `dense` |
| `search_latency_ms` | root search + link expansion 的耗时 |
| `llm_latency_ms` | 最终 answer LLM 耗时 |
| `memory_llm_prompt_tokens` | A-MEM 写入阶段 metadata/evolution LLM 的 prompt token 累计 |
| `memory_llm_completion_tokens` | A-MEM 写入阶段 metadata/evolution LLM 的 completion token 累计 |
| `memory_llm_total_tokens` | A-MEM 写入阶段 metadata/evolution LLM 总 token 数 |

最终 answer LLM 的 token 仍记录在标准 `Trace.token_usage` 中。A-MEM 写入阶段使用官方 core 的 `add_note()`，本项目 wrapper 通过 OpenAI-compatible controller 累积该阶段 token，并写入 `Trace.extra`。

## 第一版口径

| 项 | 选择 |
|----|------|
| 官方源码 | `third_party/a-mem` submodule |
| 检索 | dense |
| ingestion | turn-level |
| answer context | root retrieved notes；默认不展开 linked neighbor notes |
| embedding | 沿用本项目 memory 方法配置，默认 `all-MiniLM-L6-v2` |
| LLM | 沿用本项目 memory 方法配置，不复刻 MemoryData 的 Qwen3-8B 设置 |
