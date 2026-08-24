# MemGPT / Letta 方法复现笔记

## Letta 服务启动 / 重启（PostgreSQL 5433）

Letta runner 只连接 REST API；每次机器重启或 Letta 服务退出后，需要先恢复 PostgreSQL/pgvector
容器和 Letta REST server。当前隔离实例使用容器 `letta-pgvector-70b`（本机 `5433`）与 REST
端口 `8284`。仅重启 REST 不会删除 PostgreSQL 数据、Docker 镜像或 `/raid5` bind mount。

```bash
# 若容器已经创建但未运行
docker start letta-pgvector-70b

# 在独立 tmux window 中启动 Letta REST。
# 必须显式给出 5433；裸运行 `letta server` 会默认尝试 5432。
cd /home/lhz/code/LLM-KnowledgeArena
LETTA_PG_DB=letta \
LETTA_PG_USER=letta \
LETTA_PG_PASSWORD=letta \
LETTA_PG_HOST=127.0.0.1 \
LETTA_PG_PORT=5433 \
.venv-letta/bin/letta server --host 127.0.0.1 --port 8284
```

正常启动的标志为 `Uvicorn running on http://127.0.0.1:8284`。实验配置的
`delete_agent_on_finish=true` 会清理正常完成的 sample agent；排障时优先重启 REST，不要直接删除
PostgreSQL 数据目录。

## MAB LME（7B workflow 修复后重跑）

此配置使用 workflow、`answer_request_input_budget_tokens=32000`、Letta `8284`、Qwen 7B
answer/memory LLM `8006`，以及独立 embedding API `7998`。run ID 由 runner 自动生成；结果写入
统一 `/raid5/zhiyangli/LLM-KnowledgeArena-Results` 目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
  --config configs/experiments/memgpt_letta_workflow_mab_lme_rerun.yaml
```

## MAB LME（7B 正式运行）

```bash
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
  --config configs/experiments/memgpt_letta_mab_lme.yaml
```

使用 `retrieval_prompt` 模式；LLM 端口为 `8005`，Letta REST server 为 `8283`，embedding
服务为 `7999`。每个 MAB conversation 创建一个独立 agent，并回答该 context 的全部 query。

### 2026-07-29：MAB LME 的 32k 上下文边界

本次 7B 正式运行（300 QA）有 44 条 `RetryError(... BadRequestError)`。失败发生在
`retrieval_prompt` 的最终 `answer_llm` 调用，而非 Letta agent 创建、archival memory 写入或
检索：其余 256 条 QA 均正常完成。高置信度原因是最终 prompt 超出 8005 上 32k 模型服务的
可用上下文预算：成功请求的 prompt 已最高达 32,606 tokens，而 `answer_max_tokens=128`，几乎
贴近 `memory_llm_context_window=32,768`。top-10 passages 会被直接拼接，当前 adapter 只限制
单条 archival memory 的长度，未限制拼接后最终 answer prompt 的总 token 数；不同 query 命中
的 passage 长度不同，因此只有部分 query 触发 400。

此前 LOCOMO 的 Letta retrieval-prompt 正式运行（7B 和 14B，各 1,540 QA）均为 0 error，说明
这是 MAB LME 较长检索上下文暴露出的边界，而非通用 Letta/数据库故障。vLLM 当次的原始 400
响应正文未保留，故“上下文超限”基于 prompt token 分布和失败模式判断，尚非服务端逐字报错。
后续若重跑 MAB，应仅在该 benchmark 的配置/adapter 边界增加总 prompt token budget（或降低
`top_k`），避免改动 Letta third-party 源码及既有 LOCOMO 设置。

### MAB LME 评测

评估会将全部 300 QA 纳入分数；其中 44 条请求错误目前作为空 prediction 计零分，汇报时须同时
标明有效回答覆盖率 `256/300`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
RID=memgpt_letta__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260729-0912
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "$R/archive/20260817_additional_superseded_runs/predictions/$RID.jsonl" \
  --simplify \
  --simplify-base-url http://localhost:8006/v1
```

本文记录 `memgpt_letta` 在本框架中的接入方案、实现边界、运行依赖和 trace 口径。通用方法接入规范见 `docs/method_notes/method_integration_guide.md`。

## 接入边界

Letta formerly MemGPT 以 git submodule 形式放在：

```text
third_party/letta
```

第一版通过 Letta REST server + Python client / HTTP API 接入。Letta server 地址由 `letta_base_url` 配置，例如：

```text
http://127.0.0.1:8283
```

`letta_base_url` 是 Letta REST API 地址，不是 LLM API 地址。默认正式模式调用 Letta agent message API，由 Letta 原生 `AgentLoop` 使用自己的 prompt、core/recall/archival memory tools 和 `send_message` 生成答案。

如果不修改 Letta 源码，submodule 可以直接指向官方 `https://github.com/letta-ai/letta.git` 的固定 commit；superproject 只记录 gitlink，不需要向官方仓库 push。若后续为了暴露 retrieval score、修 bug 或加兼容 patch 而修改 Letta 源码，则必须切到有 push 权限的 fork，并在 `patches/third_party/` 与本文档中记录 patch 原因。

## 方法名

本框架方法名使用：

```text
memgpt_letta
```

原因是 benchmark 和论文语境中常称为 MemGPT，但当前开源项目名和 Python 包名是 Letta。

## Archival Memory

MemGPT / Letta 的 memory 体系中，`archival memory` 是 agent 绑定的长期外部记忆层，可通过工具或 API 显式 insert/search。它适合保存大量对话历史，不直接塞进当前 prompt。

**插入粒度**为 session batch：每个 session 的所有 turn 拼成一条文本，一次 `POST` 写入一条 archival memory entry。Memory-in 的 `load_conversation_into_archival_memory`（`letta_workflow.py:419`）采用同样粒度，MemoryData 的 `insert` 模式为逐条 turn 插入。

> **注意（2026-08-02 修正）**：Letta **不会自动 chunking**。`passage_manager.insert_passage()`（`letta/services/passage_manager.py:567`）中 `text_chunks = [text]`，一条文本就是一个 passage；`server.insert_archival_memory_async()`（`server.py:856-877`）只做上限检查，超过 `archival_memory_token_limit`（默认 8192）直接 400 拒绝、不切分。因此本 adapter 在写入前按 8192 预截断是必要的，passage 粒度 = 写入时的拼接 + 截断结果。

Letta API 中对应接口为：

```text
POST /v1/agents/{agent_id}/archival-memory
GET  /v1/agents/{agent_id}/archival-memory/search
POST /v1/passages/search
```

当前 `memgpt_letta` 有两种 answer 模式（通过 `answer_mode` 配置切换）：

### `answer_mode=agent_loop`（Letta/MemGPT 原生范式）

```text
prepare_sample(sample): 把 conversation sessions 写入当前 sample agent 的 archival memory
answer(query): 通过 /v1/agents/{agent_id}/messages 触发 Letta AgentLoop 的 message API
```

该模式下 LLM 每步被强制选择工具（`tool_choice="required"`），但具体用什么工具由 LLM 自行决定，包括：

- `archival_memory_search` — 检索 agent 的 archival memory（存放 LOCOMO/LongMemEval 数据的仓库）
- `conversation_search` — 检索当前对话历史（仅限该 agent 的 message history）
- `send_message` — 返回最终答案
- `core_memory_*` — 读写 core memory 区域
- `archival_memory_insert` — 写入新的 archival memory

原论文 (MemGPT) 使用 GPT-3.5-turbo+，模型能力足够自主选择 `archival_memory_search` 来查找外部记忆。当使用较小的本地模型时（如 7B），可能出现模型只调用 `conversation_search`（只搜了当轮对话消息而没搜 archival memory）甚至完全不调用搜索工具的情况。此时建议切换到 `retrieval_prompt` 模式。

`agent_type` 控制底层 agent loop 的具体实现：

- `memgpt_agent` — 原始 MemGPT 风格工具集（带 heartbeat 和 forced tool calls），最贴近原论文
- `letta_v1_agent` — simplified MemGPT loop（无 heartbeats/forced tool calls），作为降级方案

### `answer_mode=retrieval_prompt`（Memory-in-the-LLM-Era 风格）

```text
prepare_sample(sample): 同上，写入 archival memory
answer(query): 框架显式调用 POST /v1/passages/search 检索 archival passages
                将结果拼入 answer prompt 模板，再由框架 answer_llm 生成最终答案
```

该模式下**不由** Letta AgentLoop 自主决定工具调用，而是由我们在 Python adapter 中固定调用 archival search API，再用 prompt 模板把检索结果喂给 answer LLM。这是 Memory-in-the-LLM-Era 论文的做法——它的 Letta agent 仅作为 archival memory 容器 + embedding search backend，QA 回答过程由外部 decision/search/answer prompt 组织。

与 `agent_loop` 的对比：

| 维度 | agent_loop | retrieval_prompt |
|------|-----------|-----------------|
| 工具选择 | LLM 自主决定 | 框架固定调用 archival search |
| 是否走 Letta message API | 是 | 否 |
| 最终 answer LLM | Letta agent 内部 LLM | 框架外部 answer_llm |
| token 口径 | Letta response usage 累计 | 仅最终 answer LLM |
| 对 LLM 工具能力要求 | 高（需自主调用正确工具） | 低（只需理解检索结果） |
| 最贴近 | MemGPT 完整复现 | Memory-in-the-LLM-Era 复现 |

当前使用 7B 本地模型时默认推荐 `retrieval_prompt`，因为工具自主调用质量不足。后续使用 GPT-3.5-turbo+ 或 70B+ 模型时，可切回 `agent_loop`。

两种模式通过 YAML 中 `answer_mode` 字段或 CLI `--answer-mode` 参数快速切换，无需改代码。

## Sample 隔离

第一版采用：

```text
one Sample / conversation -> one Letta agent
```

原因：

```text
LOCOMO 的隔离单位是 conversation-level Sample
Letta archival search API 是 agent-scoped
一个 agent 处理多个 sample 需要强依赖 tags/filter，漏掉 filter 会造成跨 sample 泄漏
Letta 当前按 agent vector search 时多 archive 场景仍有限制
```

因此，不把多个 sample 写入同一个 agent。每个 sample 的 agent name 应包含 run id 和 sample id，方便排查和清理。

## Agent 清理

`delete_agent_on_finish` 控制 sample 结束后是否删除对应 Letta agent：

```text
true: 跑完 sample 后删除 agent，避免 Letta server DB 堆积
false: 保留 agent，方便 debug 和事后检查 archival memory
```

第一版默认应为：

```text
delete_agent_on_finish = true
```

如果某次 smoke/debug 需要手动检查 Letta agent，可在 YAML 中覆盖为 `false`。

## 与 Memory-in-the-LLM-Era 的差异

参考实现位置：

```text
/home/lhz/code/Memory-in-the-LLM-Era/code/Method/memgpt/letta_workflow.py
/home/lhz/code/Memory-in-the-LLM-Era/code/Config/memgpt.yaml
```

参考实现包含：

```text
创建 Letta agent
写入 archival memory
QA 前决策 search_archival / search_recall / direct
本地 recall memory 文件
回答后 memory curator 写 recall
bad answer fallback
```

这些 decision、local recall write 和 fallback 是 `Memory-in-the-LLM-Era` workflow 脚本额外组织出来的流程，不是 Letta REST archival search API 自动完成的行为。Letta 源码本身确实有 `send_message`、`conversation_search`、`archival_memory_search`、`archival_memory_insert`、core memory 等工具；如果调用 Letta agent message API，agent 可以通过自己的 tool-loop 使用这些能力。

本框架默认优先复现 Letta 原生 agent-loop，而不是 `Memory-in-the-LLM-Era` 的外部 workflow。`Memory-in-the-LLM-Era` 创建 Letta agent 主要是为了获得 sample-local archival memory namespace、embedding indexing 和 archival search backend；它的 QA 回答过程由外部 decision/search/answer/fallback/recall-curator prompt 组织，没有调用 Letta `/v1/agents/{agent_id}/messages` 让 AgentLoop 自己决定 tool calls。

若目标是单独对齐 `Memory-in-the-LLM-Era` 的 MemGPT workflow，应再加入：

```text
mode = "workflow"
decision LLM: search_archival / search_recall / direct
local recall memory file
bad answer fallback to archival search
answer 后 memory curator 写 recall
```

该 workflow 会引入额外 LLM stages。`Memory-in-the-LLM-Era` 的 token tracker 会分别记录 decision、answer、fallback、memory_write 等 stage。若本框架后续实现 workflow mode，`Trace.token_usage` 需要明确是只统计最终 answer LLM，还是像 Adaptive-RAG multi-step 一样累计 decision/answer/memory_write 的外部 LLM token。

## LLM 与 Embedding

需要区分三类地址：

```text
letta_base_url: Letta REST server，例如 http://127.0.0.1:8283
memory_llm_base_url: Letta agent 内部 LLM endpoint，用于 Letta agent loop
answer_llm_base_url: 仅 answer_mode=retrieval_prompt 时用于框架外部最终 answer LLM
```

默认 `answer_mode=agent_loop` 时，最终答案由 Letta agent 通过 `send_message` 返回，`Trace.token_usage` 使用 Letta response 的 usage，包含 agent step 的 prompt/completion token 和 step_count。

对照 `answer_mode=retrieval_prompt` 时，最终答案不通过 Letta agent message API 生成，而是复用框架 `LocalVLLMClient`：

```text
retrieved archival memories -> answer prompt -> answer_llm.complete(...)
```

该对照模式的 `Trace.token_usage` 和 Mem0 一样只统计最终 answer LLM。

Memory-in-the-LLM-Era 创建 Letta agent 时使用 `llm_config` 和 `embedding_config`，其中 embedding 配置为：

```text
embedding_model_name: your/embedding/model/path
embedding_base_url: http://localhost:7999/v1
embedding_endpoint_type: openai
embedding_dim: 384
```

也就是说，它不是直接在 Letta 进程内 `SentenceTransformer(local_path)`，而是把本地 embedding 模型部署成 OpenAI-compatible 服务后，由 Letta 通过 endpoint 调用。本框架第一版沿用这个方式：模型是本地模型，调用形式是本地服务 URL。

## Trace 字段说明

顶层字段遵循框架通用 `Trace`：

```text
sample_id: LOCOMO conversation-level sample id
qid: 当前 QA id
retrieved_docs: agent_loop 模式为空；retrieval_prompt 模式为 Letta archival search 返回 passages
reasoning_steps: agent_loop 模式记录 Letta reasoning_message；retrieval_prompt 模式记录 archival search 简述
tool_calls: agent_loop 模式记录 Letta tool_call_message；retrieval_prompt 模式通常为空
prompt: agent_loop 模式为用户问题；retrieval_prompt 模式为最终 answer LLM prompt
raw_completion: agent_loop 模式为 send_message / assistant_message 抽取出的最终答案；retrieval_prompt 模式为外部 answer LLM 原始输出
token_usage: agent_loop 模式为 Letta response usage；retrieval_prompt 模式为最终 answer LLM token
latency_ms: 当前 query 的 agent loop 或 archival search + answer 总耗时，不包含 prepare_sample
extra: Letta 专属 agent、insert、search 信息
```

`retrieved_docs` 映射规则：

```text
Document.doc_id <- Letta passage/search result id
Document.text <- passage content/text
Document.title <- "archival_memory"
Document.score <- /v1/passages/search 返回的 score
Document.metadata.source <- "letta"
Document.metadata.agent_id <- 当前 sample agent id
Document.metadata.timestamp <- Letta memory timestamp / created_at
Document.metadata.tags <- Letta memory tags
Document.metadata.search_metadata <- /v1/passages/search 返回的 metadata
```

注意：`/v1/agents/{agent_id}/archival-memory/search` 的 response schema 只声明 `id`、`timestamp`、`content`、`tags`，不保证返回 score。为保留检索分数，第一版 adapter 应优先使用 `/v1/passages/search`，该 endpoint 的 response schema 明确包含 `passage`、`score`、`metadata`。

`score` 的含义取决于 Letta 后端路径：Turbopuffer/hybrid search 路径中 metadata 可能包含 `combined_score`、`vector_rank`、`fts_rank`；默认 SQL/SQLite fallback 路径虽然按 cosine distance 排序，但当前代码返回 `(passage, 0.0, {})`。因此 smoke 必须检查实际 `score` 是否有区分度。如果默认本地 SQLite 返回全 0，而 score 是正式分析硬指标，则需要 patch Letta 或配置支持返回真实 distance/score 的后端。

agent_loop 主口径不强求 `retrieved_docs.score`。原因是 agent loop 中检索由 Letta agent 自己通过 `archival_memory_search` tool 发起，返回给 adapter 的是 `tool_return_message`，不保证包含原始 passage score。为了一个 score patch Letta 源码会改变方法边界，并增加维护成本；当前端到端结果、token、latency 和 agent tool behavior 更重要。因此 agent_loop 下优先记录轻量 `tool_calls` 和 `extra.tool_returns`，用于分析 agent 是否检索、检索 query 和 tool return 摘要；`retrieved_docs` 保持为空。需要标准 `Document`/score 分析时使用 `retrieval_prompt` 对照模式。

`tool_returns` 只记录轻量截断版，而不保存完整 Letta response。当前统一 runner 对其它方法的 retrieved docs 也会把 `Document.text` 截断到 1000 字符；Letta tool return 可能包含多个 retrieved memory、工具状态或错误文本，完整保存会显著膨胀 trace。默认 `tool_return_max_chars=2000`，同时记录 `message_type`、`date`、`step_id`、`tool_call_id`、`status` 和截断后的 `tool_return`。

第一版不记录 core memory 最终状态。core memory 是 Letta/MemGPT 的内部长期状态之一，但 LOCOMO 当前评估关注每题 answer correctness、token、latency 和 tool behavior；每个 sample agent 跑完后默认删除，保存最终 core memory 会增加 trace 体积且不直接进入指标。若后续需要分析 memory edit 行为，可先从 `tool_calls` 中统计 `core_memory_*` / `memory_*` 工具调用，再决定是否额外导出 agent memory state。

## Letta 检索 API 对比

Letta 源码中与 memory retrieval 相关的接口主要有以下几类：

```text
GET /v1/agents/{agent_id}/archival-memory?search=...&limit=...
    list/search 当前 agent 的 archival passages
    Memory-in-the-LLM-Era 使用这个接口
    返回 Passage 列表，便于取 text，但没有明确 score 字段

GET /v1/agents/{agent_id}/archival-memory/search?query=...&top_k=...
    agent-scoped archival semantic search
    与 agent tool archival_memory_search 共用底层 search_agent_archival_memory_async
    response schema 是 id/timestamp/content/tags，不保证暴露 score

POST /v1/passages/search
    passage-level search，可传 agent_id / archive_id / tags / limit
    response schema 明确包含 passage、score、metadata
    第一版 adapter 采用这个接口，便于记录检索分数

POST /v1/messages/search
    recall/message search，面向 agent/conversation message history
    更接近 Letta 的 recall memory，不是 archival memory
    源码注释标注为 cloud-only feature，第一版不依赖它

Letta agent tool-loop
    agent 通过 send_message、conversation_search、archival_memory_search、archival_memory_insert、core_memory_append/replace 等工具自己决定检索和写记忆
    如果用 agent message API 跑完整 MemGPT，需要解析 tool calls、assistant messages 和多步 token/latency
```

因此当前实现有两个模式：默认 `agent_loop` 更接近 Letta/MemGPT 原生行为；`retrieval_prompt` 是可控 retrieval adapter，用于排查 archival storage/search score 和与普通 RAG-style answer prompt 对照。

`extra` 建议字段：

```text
letta_base_url
agent_id
agent_name
delete_agent_on_finish
agent_type
answer_mode
max_steps
tool_return_max_chars
prepare_latency_ms
archival_insert_call_count
archival_insert_latency_ms
archival_search_latency_ms
n_archival_memories
answer_llm_latency_ms
tool_returns
agent_loop_message_count
prepare_token_usage_available = false
```

`prepare_latency_ms` 表示本方法处理当前 sample memory 的时间开销，包括创建 agent、写入 archival memory、等待 server 返回等。所有有 ingestion/index/memory 写入阶段的 memory 方法都应记录类似 sample-level prepare latency；没有 prepare 阶段的方法可以不记录或记录为 0。`prepare_latency_ms` 和 insert counters 会随该 sample 的 QA trace 一起记录，便于只看单条 trace 时也能定位 ingestion 成本。

## Token 与 Runtime 口径

默认 agent_loop metrics 中：

```text
prompt_tokens_total / completion_tokens_total: Letta response usage 汇总
avg_latency_ms: 每题 Letta agent loop 平均耗时
wall_clock_s: 整次 run 总耗时，包含 prepare_sample / archival insert / 所有 QA / 文件写入
```

`retrieval_prompt` 模式中，`prompt_tokens_total / completion_tokens_total` 只代表框架外部 answer LLM token。

`prepare_sample` 的 agent 创建和 archival memory 写入只发生在 sample/conversation 级别，不平摊进单题 `latency_ms`。每题 `latency_ms` 固定记录 answer 部分：`agent_loop` 模式为一次 Letta `/v1/agents/{agent_id}/messages` 完整调用耗时；`retrieval_prompt` 模式为 archival search + 外部 answer LLM 耗时。sample-level ingestion 成本写入 `extra.prepare_latency_ms` 和 `extra.archival_insert_latency_ms`。

Embedding 请求不记录 token。若需要成本分析，应由 embedding server 记录 request count、batch size、input 条数/字符数和 latency。

Letta server 内部 embedding、数据库写入和 agent 管理开销暂不折算 token，只记录 latency 和 call count。后续如果需要端到端系统成本，需要单独补 Letta server/provider trace 或 provider usage 读取。

## 运行命令与实验结果

### LOCOMO

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_locomo.yaml \
    --memory-llm-base-url http://localhost:8005/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8005/v1

# 评估
RID=memgpt_letta__locomo__qwen2.5-7b-instruct__seed42__top10__20260608-1044
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LOCOMO (workflow)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_workflow_locomo.yaml \
    --memory-llm-base-url http://localhost:8006/v1 \
    --llm-base-url http://localhost:8006/v1

# 评估
RID=memgpt_letta__locomo__qwen2.5-7b-instruct__seed42__top10__20260611-1505
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark locomo \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8006/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LongMemEval (全量)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval.yaml \
    --memory-llm-base-url http://localhost:8005/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8005/v1

# 评估
RID=memgpt_letta__longmemeval-s__qwen2.5-7b-instruct__seed42__top10__20260609-0433
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### LongMemEval (sample100)

```bash
cd /home/lhz/code/LLM-KnowledgeArena

# 运行
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval_sample100.yaml \
    --memory-llm-base-url http://localhost:8005/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8005/v1

# 评估
RID=memgpt_letta__longmemeval-sample100__qwen2.5-7b-instruct__seed42__top10__20260608-1536
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_memory_predictions.sh \
    --benchmark longmemeval \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/${RID}.jsonl \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --semantic-model /raid5/zhiyangli/model/Qwen3-Embedding-0.6B \
    --simplify \
    --simplify-base-url http://localhost:8005/v1 \
    --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

| 指标 | 值 |
|---|---|
| TODO | eval 后填写 |

常用 CLI 覆盖参数：

| 参数 | 作用 |
|------|------|
| `--n-samples N` | 只跑前 N 个 sample |
| `--max-questions N` | 共跑 N 题后停止 |
| `--answer-mode agent_loop\|retrieval_prompt` | 切换 answer 模式 |
| `--memory-llm-base-url URL` | Letta agent 内部 LLM endpoint |
| `--llm-base-url URL` | 外部 answer LLM（仅 retrieval_prompt） |
| `--run-id NAME` | 自定义 run id |

## 检索召回率支持（source_ids 传递）

### 问题

Letta adapter 在 ingest 时将每个 session 的全部 turn 拼成一个文本块插入 archival memory。Letta 内部会自动 chunking 成 passage，passage 的 `doc_id` 是 Letta 内部 uuid（`passage-{uuid}`），与原始 turn 级 `dia_id`（LoCoMo）或 session 级 `answer_session_ids`（LongMemEval）失去关联。

### 方案

利用 Letta archival insert 已有的 **tags 机制**：`prepare_sample` 在插入每个 session 时，已将 `session_id` 作为 tag 写入 archival passage。因此只需在 `prepare_sample` 阶段额外构建 `session_id → [turn_id, ...]` 映射（`_session_turn_ids_map`），检索时从 passage 的 tags 中提取 `session_id`，反查映射得到该 session 的全部 turn_id 列表。

### 粒度

source_ids 粒度是 **session 级**——一个 passage 对应一个 session 的全部 turn_id，无论 Letta 把该 session 文本 chunking 成几个 passage、无论该 passage 实际包含哪几个 turn 的内容。这是 letta 的 insert 粒度决定的（per-session insert），无法更细。

```
Session 1, turns = [D1:0, D1:1, D1:2, D1:3]
  → insert "Session 1 text..." with tags=[..., "session_1"]
  → Letta chunks into passage-aaa, passage-bbb
  → _session_turn_ids_map["session_1"] = ["D1:0", "D1:1", "D1:2", "D1:3"]

search → passage-aaa (tags includes "session_1")
  → _result_to_doc: lookup _session_turn_ids_map["session_1"]
  → Document.metadata["source_ids"] = ["D1:0", "D1:1", "D1:2", "D1:3"]
```

### 改动点（4 处，均在 `letta.py`）

1. **`__init__`**：新增 `self._session_turn_ids_map: dict[str, list[str]] = {}`。
2. **`prepare_sample`**：遍历 `sample.conversation_turns`，按 `session_id` 分组收集 `turn_id`，构建 `_session_turn_ids_map`。
3. **`_result_to_doc`**：遍历 passage 的 `tags`，找到在 `_session_turn_ids_map` 中的 tag（即 session_id），取出对应的 turn_id 列表写入 `metadata["source_ids"]`。
4. **`cleanup_sample`**：清空 `_session_turn_ids_map`。

### answer_mode 影响

- **`retrieval_prompt`** 和 **`workflow`** 模式：使用 `_search_passages` → `_result_to_doc`，source_ids 会出现在 trace 的 `retrieved_docs` 中，recall 可计算。
- **`agent_loop`** 模式：`retrieved_docs=[]`，agent 内部通过 tool call 检索，不经过 `_result_to_doc`，source_ids 不可用。recall 不可计算（与其他 trace 字段一样，agent_loop 模式的检索行为不透明）。

### 与 mem0 / memorybank 的对比

| 方面 | mem0 | memorybank | letta |
|------|------|------------|-------|
| 映射存储 | `_source_map: dict[memory_id, list]` | `_memory_doc_source_ids: list[list]` | `_session_turn_ids_map: dict[session_id, list]` |
| 映射建立 | `memory.add()` 返回后 | 构建 memory_docs 时 | `prepare_sample` 开始时 |
| 反查方式 | memory_id → source_map | doc index → source_ids list | tags 中的 session_id → map |
| 粒度 | batch 级 | QA pair（turn 级）/ summary（session 级） | session 级 |
| 失真程度 | 高（LLM extraction） | QA pair 低 / summary 高 | 高（session 级 + Letta chunking） |

### 不需要改动的部分

- **dataloader**：`conversation_turns[i].turn_id` 已是 dia_id（LoCoMo）或 `{session_id}:{turn_index}`（LongMemEval）。
- **tags 机制**：`prepare_sample` 已在 insert 时写入 session_id tag，无需改动。
- **runner**：已序列化整个 `Document.metadata`，`source_ids` 会自动出现在 trace 中。

### agent_loop 召回评估推迟

agent_loop 模式下**不计算检索召回率**，原因如下：

1. **模型能力不足**：7B / 14B Qwen2.5 均为弱工具调用模型，agent_loop 下几乎不调用 `archival_memory_search`（14B retry2 278 traces 中 0 次调用），而是反复调用 `conversation_search`（搜当前对话历史而非记忆库），导致检索不到任何 archival passage。
2. **retrieved_docs 为空**：agent_loop 内部检索结果不经过 adapter 的 `_result_to_doc`，trace 中 `retrieved_docs=[]`，无 passage 可映射 source_ids。
3. **MemoryData 同样不计算**：MemoryData 将 letta 排除在 `_supports_locomo_recall()` 之外，是唯一不参与召回率计算的方法。两个仓库面临同样问题。

**已知的 1 份 agent_loop 结果**（14B LoCoMo retry2，278/1540 traces 未跑完）确认 `archival_memory_search` 调用次数为 0，印证了模型能力瓶颈。

此外，`_extract_agent_answer` 在解析 `send_message` tool call 的 arguments 时只提取 `"message"` key，而 MemoryData 的 `_extract_letta_response_text` 同时尝试 `"message"`、`"content"`、`"assistant_message"` 三个 key（见 `agent.py:2822`）。当前 7B/14B 不跑 agent_loop 模式，暂不阻塞。

**后续计划**：等待 72B（Qwen2.5-72B-Instruct）复现时重新评估 agent_loop 召回率。如果 72B 能正确调用 `archival_memory_search`，届时需要额外 patch 以捕获 agent_loop 内部的 passage id 并将其关联到 adapter 中构建的 `_session_turn_ids_map`。同时需要把 `_extract_agent_answer` 的 arguments key 解析改为兼容 `message`/`content`/`assistant_message` 三个 key。

`retrieval_prompt` 和 `workflow` 模式不受影响——框架显式调用 Letta search API，passage 结果经过 `_result_to_doc`，source_ids 正常工作。

## 最小验收标准

```text
1. .venv-letta 可 import letta_client 和 ragbench
2. Letta server 可在 http://127.0.0.1:8283 启动并响应
3. prepare_sample 可创建 agent 并写入 archival memory
4. answer 可通过 Letta agent message API 返回非空答案
5. predictions 非空，traces 包含 tool_calls / prompt / raw_completion / token_usage / latency_ms / extra
6. delete_agent_on_finish=true 时 sample agent 能被清理
7. smoke 结果、warning 和限制写回本文档
```

## 14B 实验

Qwen2.5-14B-Instruct, FP16, TP=2。**vLLM 需开启 tool-call 支持**（`--enable-auto-tool-choice --tool-call-parser hermes`，见 `start_llm_14b_tool.sh`），因为 Letta agent 内部消息管线需要 tool call。**和 7B 一样，`agent_loop` 模式不可用**——14B 在 agent_loop 下会选择 `conversation_search` 而非 archival memory search，导致检索不到记忆（F1=0.016 vs 7B retrieval_prompt 的 0.369）。必须显式指定 `--answer-mode retrieval_prompt` 或 `--answer-mode workflow`。

```bash
# retrieval_prompt 模式（推荐）
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_locomo_14b.yaml \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8009/v1 \
    --memory-llm-base-url http://localhost:8009/v1

# workflow 模式
.venv-letta/bin/python scripts/run_memgpt_letta_locomo.py \
    --config configs/experiments/memgpt_letta_workflow_locomo_14b.yaml \
    --llm-base-url http://localhost:8009/v1 \
    --memory-llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。
> 完整串行脚本见 `run_14b_experiments.sh`。

### LongMemEval sample100 运行命令

```bash
# retrieval_prompt
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval_sample100_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8009/v1

# workflow
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_workflow_longmemeval_sample100_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。

### LongMemEval 全量运行命令

```bash
# retrieval_prompt
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_longmemeval_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --answer-mode retrieval_prompt \
    --llm-base-url http://localhost:8009/v1

# workflow
.venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py \
    --config configs/experiments/memgpt_letta_workflow_longmemeval_14b.yaml \
    --memory-llm-base-url http://localhost:8009/v1 \
    --llm-base-url http://localhost:8009/v1
```

> simplify 评估统一用 7B (`--simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct`)。

### 评估命令

```bash
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta__locomo__qwen2.5-14b-instruct__seed42__top10__20260626-0500.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta_wf__locomo__qwen2.5-14b-instruct__seed42__top10__20260621-1101.jsonl \
    --benchmark locomo \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

```bash
# LME sample100 retrieval_prompt
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260627-0707.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME sample100 workflow
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta_wf__longmemeval-sample100__qwen2.5-14b-instruct__seed42__top10__20260627-0712.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full retrieval_prompt
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260627-0718.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct

# LME full workflow
bash scripts/eval_memory_predictions.sh \
    --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/memgpt_letta_wf__longmemeval__qwen2.5-14b-instruct__seed42__top10__20260627-0938.jsonl \
    --benchmark longmemeval \
    --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
    --simplify --simplify-base-url http://localhost:8008/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

## Llama 3 70B-Instruct LOCOMO（正式运行）

使用隔离的 Letta REST server `8284`、PostgreSQL `5433` 和 embedding API `7999`；配置固定为
`retrieval_prompt`。Llama-3-70B-Instruct 原生 context 为 8192，因此仅此 70B 配置启用
`answer_request_input_budget_tokens=7500`。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB-LME（正式运行）

与 70B LOCOMO 使用同一组隔离服务：Letta REST `8284`、PostgreSQL `5433`、embedding API `7999`，以及
Llama answer / agent endpoint `8010`；固定使用 `retrieval_prompt`、`top_k=10`，并启用
`answer_request_input_budget_tokens=7500`。运行 ID 由 runner 自动生成。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py --config configs/experiments/memgpt_letta_mab_lme_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct workflow（正式运行）

workflow 对齐 Memory-in 的 decision / recall / fallback / curator 流程。其结果以
`memgpt_letta_wf__...` 命名，和 retrieval-prompt 的 `memgpt_letta__...` 明确区分。两项必须串行，
复用 Letta REST `8284`、embedding API `7999` 与 Llama endpoint `8010`：

```bash
CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_locomo.py --config configs/experiments/memgpt_letta_workflow_locomo_llama3_70b_instruct.yaml

CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-letta/bin/python scripts/run_memgpt_letta_longmemeval.py --config configs/experiments/memgpt_letta_workflow_mab_lme_llama3_70b_instruct.yaml
```

### 2026-08-06：70B `BadRequestError` 最小复现（非正式实验）

使用当前 adapter、隔离 Letta `8284`/PostgreSQL `5433` 和 70B Llama endpoint `8010`，分别选取历史
失败的 LOCOMO `conv-26` 三题与 MAB-LME context 19 三题，并各跑一次 `retrieval_prompt` 和
`workflow`。四个切片共 **12/12** 题均复现 `BadRequestError`。

vLLM 的原始 400 已确认原因：模型最大 context 是 **8,192 tokens**，而失败请求的输入分别为
**31,948–34,231 tokens**（LOCOMO 示例含 32,228；MAB 示例含 34,231）。因此 70B LOCOMO 的
654/1540 空 prediction 并非模型随机生成或 Letta 服务故障，而是 retrieval answer prompt 把 top-10
archival passages原样拼接后严重超窗。`workflow` 的短 decision / curator 调用可以成功，但其走
archival retrieval 后的 answer 调用同样超窗，不能作为规避方案。

诊断 artifacts 位于 `/tmp/letta70b-diagnosis/`，不纳入正式结果。诊断后为 Letta 70B 增加了**方法专属**
的 `answer_request_input_budget_tokens=7500`：它以 answer LLM 的实际 `model` 参数加载 tokenizer，并对
完整的 chat request（含 Llama chat template、固定指令、question 和 memories）计数；不改变
`top_k=10` 或 `retrieved_docs` 的 semantic top-10 记录。trace 会额外记录完整 request / memory block 的
budget 前后 token 数、实际送入的 document ranks/ids、partial passage 与 dropped ranks。默认值为 `null`，
所以所有旧配置和既有结果行为不变。
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

retrieval 对照的 LoCoMo（C1--C4）/ MAB-LME RID 分别为 `memgpt_letta__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-0750`、`memgpt_letta__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-0852`；两者现已移至 `archive/20260817_additional_superseded_runs/`。workflow 正式口径分别为 `memgpt_letta_wf__locomo__meta-llama-3-70b-instruct__seed42__top10__20260806-1021`、`memgpt_letta_wf__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260806-1128`。均用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重评估；两条 LoCoMo 命令加 `--categories 1,2,3,4`。
## 2026-08-16：Qwen2.5-14B workflow 刷新结果评估

MAB-LME 使用 Qwen2.5-7B-Instruct @ `8006`，LoCoMo 使用 `8007` 做 simplified 评估：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/memgpt_letta_wf__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-1318.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model "$M"
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; M=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/memgpt_letta_wf__locomo__qwen2.5-14b-instruct__seed42__top10__20260813-1347.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8007/v1 --simplify-model "$M"
```
