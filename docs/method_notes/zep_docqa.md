# Zep / Graphiti Document-QA 变体

本文件定义计划中的 `zep_docqa`。原 `zep` 的 LoCoMo/MAB-LME conversation-memory adapter、其 Graphiti prompt、
服务配置与复现结果均不得修改。通用迁移原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 适配目标与隔离

每个 QA sample 是一组独立 reference documents 加一个 question，不是跨时间的用户对话。DocQA 变体使用独立
`group_id=qid`，每题结束后不复用图状态；运行路径使用新的 async runner，而不是修改既有
`_run_zep_async.py` 的 conversation `process_sample()`。

```text
source document
  -> Graphiti text episode
  -> entity / edge / episode retrieval
  -> main-aligned QA answer prompt
```

## 必须替换的 conversation 假设

| 原 conversation 路径 | `zep_docqa` 路径 |
|---|---|
| `EpisodeType.message` | `EpisodeType.text` |
| `\n{speaker}: {content}` | 带 title/source 的原始 reference document 文本 |
| `source_description="conversation between ..."` | 中性 document source description：明确它是 factual QA reference，不是对话、没有 user/assistant identity |
| 解析真实 turn timestamp | 每题所有 source 使用同一个可配置、确定的 UTC reference time |
| `name="Turn {turn_id}"` | `name="Document {document.doc_id}"` |
| 对话/时间优先的 answer prompt | main 分支对齐的 `DOCUMENT_QA_SYSTEM_PROMPT` + `DOCUMENT_QA_ANSWER_PROMPT` |

`reference_time` 不能为 `None`：Graphiti `add_episode()` 和 `RawEpisode` 都要求 `datetime`，内部将其写作
episode `valid_at`、用于 previous-episode 检索过滤，并直接调用 `.isoformat()`。所有 documents 使用同一固定时间，
避免将 loader 顺序伪造成事实更新顺序；最终 QA prompt 不提“最新事实优先”。

## `source_description` 与 extraction prompt

`source_description` 不是单纯展示 metadata：它会被 Graphiti 存储、全文索引、返回至 episode evidence，并进入 node
extraction prompt。因此 DocQA 必须替换为类似：

```text
Reference document for factual question answering. This source is not a conversation
and contains no user or assistant identity.
```

同时在 Graphiti `add_episode()` 的 `custom_extraction_instructions` 传入 document-QA 约束：只抽取原文明确支持的
实体、关系、日期、数量与事实；不推断用户偏好、意图、助手身份或未陈述关系。这是 DocQA adapter 的专属参数，不能
改变 conversation Zep 的内置/现有 extraction 行为。

## Retrieval、回答与 provenance

- 保留 Graphiti 的 edge/node/episode/community 检索语义及其各粒度 limits；不把它伪装成普通 top-k 向量检索。
- episode 的 name 可解析回 document id；`Trace.retrieved_docs[*].metadata.source_ids` 仅对 episode 填 `[document_id]`。
  edge/node/community 是跨 source 推理结果，保留空 source-id；trace 另记录所有检索到的 episode source-id groups。
- 最终 answer 只使用 main-aligned QA prompt，context 仍由 Graphiti 各粒度 evidence 构造；不带 conversation/timestamp
  指令。
- 每篇 document 的 Graphiti 写入失败必须被隔离、记录到 prepare stats，不能使该题后续 documents 或回答整体跳过。

## 长度与运行环境

- 单篇 source 需要沿用 Document-QA 的 ingestion token guard；默认仅约束 rendered document，给 Graphiti 私有
  extraction prompt 与生成预留空间。
- Graphiti 的 previous-episode context 另复用既有可选 extraction budgeter；默认 `null`，只有在实际遇到 context
  window 问题时才启用，且只裁减 previous context、不裁当前 document。
- 必须使用既有 `.venv-zep` 环境，不改用其他方法的 venv。
- 正式实验使用独立的 Neo4j container/port 与独立 embedding API port，不能与已有 Zep、Mem0-G 或 Letta 实例共用。
  Docker data/log bind mount 必须放在 `/raid5`，避免根分区空间耗尽。

## 计划中的文件

- `src/ragbench/methods/memory/zep_document_qa.py`：独立 document-aware Graphiti adapter；
- `scripts/run_zep_document_qa.py`：复用 shared HotpotQA/TriviaQA loaders 的 async runner；
- `configs/methods/zep_docqa.yaml` 与 HotpotQA/TriviaQA experiment YAML；
- `pyarrow==22.0.0`：`.venv-zep` 以 `--no-deps` 补充，安装前后 freeze 仅新增该包。

## 服务与正式运行命令

Neo4j 使用独立容器，数据和日志均在 `/raid5`：

```bash
mkdir -p /raid5/lhz/neo4j/zep-docqa/data /raid5/lhz/neo4j/zep-docqa/logs
docker run -d --name neo4j-zep-docqa \
  -p 7699:7687 -p 7489:7474 \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -v /raid5/lhz/neo4j/zep-docqa/data:/data \
  -v /raid5/lhz/neo4j/zep-docqa/logs:/logs neo4j:5
```

GPU embedding 服务在 `services14b:zep-docqa-embed-7994`：

```bash
.venv-zep/bin/python scripts/serve_openai_embeddings.py \
  --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
  --host 127.0.0.1 --port 7994 --device cuda:0
```

正式 HotpotQA → TriviaQA 必须串行执行：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-zep/bin/python scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 && \
.venv-zep/bin/python scripts/run_zep_document_qa.py --config configs/experiments/zep_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1
```

本轮实际已启动的正式队列使用等价的 `8009` 端口（启动时 8008 仍处于 MemoryOS 收尾状态），run 位于
`docqa-formal:zep-8009-n1000`；8008 命令适用于后续端口空闲时复现。Neo4j 使用默认 `neo4j` database，按
`group_id=qid` 隔离样本，不为每个 run 虚构 database 名称。
