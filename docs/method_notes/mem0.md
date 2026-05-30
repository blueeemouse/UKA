# Mem0 方法复现笔记

本文记录 Mem0 在本框架中的接入方案、参考实现差异、实现边界和待验证点。Benchmark 数据 schema、runner 与评估指标的通用设计见 `docs/benchmark_notes/memory_benchmarks_plan.md`。

## 接入边界

Mem0 以 git submodule 形式放在：

```text
third_party/mem0
```

第一版不修改 submodule 源码，而是在本框架中新增 adapter：

```text
src/ragbench/methods/memory/mem0.py
```

adapter 负责把本框架的 `Sample` / `Query` / `Answer` / `Trace` 映射到 mem0 SDK 的 `Memory.add`、`Memory.search` 和 `memory.llm.generate_response`。

只有当 token usage、成本或运行时细粒度统计无法通过 wrapper/callback 获得时，才维护 submodule patch。

## 与框架方法风格对齐

main 分支已有 `NaiveRAG`、`RerankRAG`、`SubQueryRAG` 的共同模式是：

```text
dataclass Config
class Method(RAGMethod)
prepare_sample(sample)
answer(query) -> tuple[Answer, Trace]
Trace 保存 retrieved_docs / prompt / raw_completion / token_usage / latency_ms / extra
```

Mem0 adapter 也使用同一结构：

```text
Mem0Config
Mem0MemoryMethod(RAGMethod)
```

`requires_corpus_index = False`，因为 memory benchmark runner 会对每个 conversation-level `Sample` 调一次 `prepare_sample`，然后回答该 conversation 下多个 QA。

## Prompt 策略

main 分支当前方法没有强制“同一个 benchmark 上所有方法必须使用完全相同 prompt”。实际情况是：

```text
NaiveRAG / RerankRAG 使用同一普通 QA answer prompt
SubQueryRAG 使用自己的 decomposition prompt，并复用普通 QA answer prompt
```

这说明框架要求的是输出与 trace 对齐，不是要求每个方法的内部 prompt 完全相同。不同方法可以保留方法本身需要的 prompt，只要在 `Trace.prompt` 中记录实际使用的 prompt，便于复现和审计。

Mem0 的情况也应如此：answer prompt 不直接复用普通 QA prompt，而采用 LOCOMO/Mem0 参考实现中的 memory-specific prompt。该 prompt 强调：

```text
两位 speaker
timestamp
相对时间换算
短答案
不要混淆 memory 中提到的人名和真实用户
```

参考位置：

```text
/home/lhz/code/Memory-in-the-LLM-Era/code/Method/mem0/main.py
/home/lhz/code/all_mem/MemOS/evaluation/scripts/locomo/prompts.py
third_party/mem0/mem0/configs/prompts.py
```

注意：`third_party/mem0/mem0/configs/prompts.py` 中的 prompt 主要用于 memory extraction/update。LOCOMO answer prompt 应由本框架 adapter 提供，并允许通过 `Mem0Config.prompt_template` 覆盖。

## 两套 speaker 视角

LOCOMO 是双人对话，而 Mem0 的核心隔离单位是 `user_id`。Mem0 的 memory extraction prompt 默认倾向于从 `user` messages 中抽取该用户的个人记忆。因此同一段对话需要构造成两个视角：

```text
speaker_a 视角：
    speaker_a 的 turn -> role=user
    speaker_b 的 turn -> role=assistant

speaker_b 视角：
    speaker_b 的 turn -> role=user
    speaker_a 的 turn -> role=assistant
```

这不是本框架新增假设，而是参考实现的一致做法：

```text
third_party/mem0/evaluation/src/memzero/add.py
    speaker_a_user_id = f"{speaker_a}_{idx}"
    speaker_b_user_id = f"{speaker_b}_{idx}"
    messages / messages_reverse 分别写入两个 user_id

/home/lhz/code/all_mem/MemOS/evaluation/scripts/locomo/locomo_ingestion.py
    speaker_a_messages / speaker_b_messages 分别写入 speaker_a_user_id / speaker_b_user_id

/home/lhz/code/Memory-in-the-LLM-Era/code/Method/mem0/main.py
    build_session_messages 返回 speaker_a_messages / speaker_b_messages

/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memos/locomo_ingestion.py
    messages / messages_reverse 分别写入 conv_id_speaker_a / conv_id_speaker_b
```

回答问题时也分别 search 两个 `user_id`，再把两边 memories 一起放入 answer prompt。

## user_id namespace

参考实现中的规则包括：

```text
third_party/mem0/evaluation: f"{speaker}_{idx}"
MemOS eval: f"locomo_exp_user_{conv_idx}_speaker_a_{version}"
Memory-in-the-LLM-Era Mem0: f"{speaker}_{sample_id}"
Memory-in-the-LLM-Era Memos: f"locomo_exp_user_{idx}_speaker_a" / f"locomo_exp_user_{idx}_speaker_b"
```

本框架建议采用 sample-first 且 speaker-role-stable 的规则：

```text
speaker_a_user_id = f"{sample_id}::speaker_a"
speaker_b_user_id = f"{sample_id}::speaker_b"
```

原因：

```text
sample_id 在前，方便按 conversation 定位 runtime 数据
speaker_a/speaker_b 是稳定角色，不受真实 speaker 名中的空格、重名、特殊字符影响
真实 speaker 名仍保存到 metadata 和 prompt 中
```

## Mem0 写入与 infer

`Memory.add(..., infer=True)` 是 Mem0 的 memory 写入行为参数，不是评估指标参数。它决定写入 memory store 时是否调用 LLM 抽取、去重、更新 memory。

当前 submodule 中 `Memory.add` 的逻辑：

```text
infer=False:
    每条 message 直接作为 memory 写入 vector store

infer=True:
    先检索已有 memories
    调用 LLM extraction prompt 生成结构化 memory
    对 memory 做 hash dedup
    写入 vector store 和 history db
    尝试做 entity linking
```

Memory-in-the-LLM-Era 的 Mem0 实现明确使用：

```python
memory.add(
    messages=batch,
    user_id=user_id,
    metadata={"timestamp": timestamp, "speaker": speaker},
    infer=True,
)
```

因此本框架第一版默认 `infer=True`，以贴近 Mem0 原始方法。后续可以通过 config 改成 `infer=False` 做 ablation 或低成本 smoke。

## LLM 使用方式

Mem0 的 `Memory.from_config` 接收一个 `llm` 配置。当前 submodule 中同一个 `memory.llm` 会用于：

```text
memory.add(..., infer=True) 时的 memory extraction/update
adapter answer(query) 中的最终答案生成，如果调用 memory.llm.generate_response
```

Memory-in-the-LLM-Era 的 Mem0 也是这种做法：`create_memory_runtime` 只构造一个 `Memory.from_config(...)`，后续 `memory.add(..., infer=True)` 和 `memory.llm.generate_response(...)` 都走同一个 runtime 的 LLM 配置。

如果后续要区分 memory extraction LLM 和 answer LLM，需要额外设计，不作为第一版目标。

## Vector Store 与索引

Mem0 不是“不用索引”。它内部使用 vector store 保存 memory 并检索。当前 submodule 支持多种 vector store，`third_party/mem0/mem0/vector_stores/configs.py` 中包含 `faiss` provider。

Memory-in-the-LLM-Era 的 Mem0 实现使用 FAISS：

```text
from mem0.vector_stores.faiss import FAISS
FAISS(collection_name=method_name, path=faiss_path, embedding_model_dims=embedding_dim)
Memory.from_config({"vector_store": {"provider": "faiss", ...}})
```

本框架第一版也默认使用 FAISS，减少外部服务依赖：

```text
vector_store.provider = "faiss"
vector_store.config.path = <memory_dir>/faiss
history_db_path = <memory_dir>/history.db
```

`memory_dir` 必须指向实验结果目录，例如：

```text
/raid5/zhiyangli/LLM-KnowledgeArena-Results/runtime/mem0/<run_id>
```

不要放入仓库。

## Search API 与返回结构

当前 submodule 的 OSS `Memory.search` 签名是：

```python
memory.search(
    query=question,
    filters={"user_id": user_id},
    top_k=retrieve_k,
)
```

不是旧版或 hosted client 常见的 `user_id=...` / `limit=...` 形式。

返回值是：

```python
{"results": [memory_item, ...]}
```

每个 memory item 至少可用于构造 `Document` 的字段：

```text
id
memory
score
hash
created_at
updated_at
metadata
```

映射规则：

```text
Document.doc_id <- id
Document.text <- memory
Document.score <- score
Document.metadata <- metadata + user_id + source=mem0
```

## 时间、Token 与成本指标

最终不同方法的输出指标必须对齐，尤其是：

```text
answer latency
memory write latency
memory search latency
LLM generation latency
prompt tokens
completion tokens
total tokens
estimated cost
retrieved memory count
```

第一版先实现最可靠、最容易与 main 分支对齐的统计口径。

### 第一版统计口径

最终回答阶段使用框架自己的 `LocalVLLMClient`，而不是直接调用 `memory.llm.generate_response`。这样可以复用 main 分支的 OpenAI-compatible vLLM token 统计方式，从 response usage 中获得：

```text
answer_prompt_tokens
answer_completion_tokens
answer_total_tokens
llm_latency_ms
answer_latency_ms / Trace.latency_ms
```

`Trace.token_usage` 第一版只记录单次最终回答的 token：

```python
Trace.token_usage = {
    "prompt_tokens": answer_prompt_tokens,
    "completion_tokens": answer_completion_tokens,
}
```

`prepare_sample` 阶段先只记录可直接稳定获得的系统开销：

```text
prepare_latency_ms
memory_add_call_count
memory_add_batch_count
prepare_token_usage_available = false
```

`prepare` 阶段不均摊到每个 QA，也不在第一版硬填 token。原因是 `memory.add(..., infer=True)` 进入 Mem0 SDK 内部，当前 submodule 的 vLLM provider 没有暴露 `response.usage`。这个缺口后续通过 patch Mem0 vLLM provider 解决。

answer 阶段额外记录 memory search 相关时间：

```text
memory_search_latency_ms
speaker_a_search_latency_ms
speaker_b_search_latency_ms
n_speaker_a_memories
n_speaker_b_memories
```

### prepare token 后续方案

Mem0 内部 memory extraction/update 的 token 仍然需要在正式实验前补齐，但不阻塞第一版 adapter 跑通。

当前 submodule 的 `third_party/mem0/mem0/llms/vllm.py` 中 `generate_response` 会拿到 OpenAI-compatible response，但只返回解析后的文本，丢弃了 `response.usage`：

```python
response = self.client.chat.completions.create(**params)
return self._parse_response(response, tools)
```

后续 patch 方向是让 Mem0 的 vLLM provider 保存或累计 usage：

```text
response.usage.prompt_tokens
response.usage.completion_tokens
response.usage.total_tokens
```

然后在 `prepare_sample()` 前后读取 delta，记录为 sample-level prepare token，而不是均摊到单个 QA。

### 正式实验前要求

token/cost 指标是后续系统分析关键项，不能长期缺失。第一版可以用以下标记明确缺口：

```text
prepare_token_usage_available = false
```

正式实验前至少需要实现：

```text
answer token usage: available
prepare latency: available
prepare token usage: available 或在实验报告中明确排除 prepare token 成本
```

第一版 runner 汇总的 `prompt_tokens_total` / `completion_tokens_total` 只代表 answer 阶段 token。后处理时如果要计算总系统成本，需要在 prepare token 可用后再加上 sample-level prepare token。

## Graph 开关

保留：

```text
enable_graph: bool = False
```

第一版默认 false。graph 版本需要额外 graph store（例如 Neo4j）和 relations trace，等 vector-only Mem0 跑通后再补。

## 接口映射

```text
prepare_sample(sample):
    sample_id = sample.sample_id or sample.qid
    speaker_a = sample.metadata["speaker_a"]
    speaker_b = sample.metadata["speaker_b"]
    speaker_a_user_id = f"{sample_id}::speaker_a"
    speaker_b_user_id = f"{sample_id}::speaker_b"
    build speaker_a_messages / speaker_b_messages from sample.conversation_turns
    batch memory.add(messages=batch, user_id=speaker_a_user_id, metadata=..., infer=config.infer)
    batch memory.add(messages=batch, user_id=speaker_b_user_id, metadata=..., infer=config.infer)

answer(query):
    sample_id / speaker_a / speaker_b from query.metadata
    search A memories with filters={"user_id": speaker_a_user_id}
    search B memories with filters={"user_id": speaker_b_user_id}
    convert search results to Document list
    build LOCOMO memory answer prompt
    response = memory.llm.generate_response(messages=[{"role": "user", "content": prompt}])
    return Answer(text=response_text), Trace(...)
```

## 配置字段草案

```text
memory_dir
top_k
batch_size
infer
enable_graph
llm_provider / llm_model / llm_api_key / llm_base_url
embedder_provider / embedding_model / embedding_api_key / embedding_base_url / embedding_dim
vector_store_provider = "faiss"
temperature
max_tokens
prompt_template
```

如果后续接入统一 YAML registry，再将这些字段落到：

```text
configs/methods/mem0.yaml
```

## 最小验收标准

```text
1. .venv-mem0 可 import Mem0MemoryMethod / Mem0Config
2. 可以创建 Memory.from_config 且使用 FAISS runtime path
3. LOCOMO demo 的 prepare_sample 能写入两个 speaker namespace
4. answer 能分别 search 两个 namespace，retrieved_docs 可序列化到 traces
5. prediction 非空，Trace.prompt / raw_completion / latency_ms 存在
6. 不修改 third_party/mem0 源码
7. 正式实验前补齐 token usage 或明确记录缺失原因
```
