# Mem0-G Document-QA 变体

本文件记录 `mem0_g_docqa`。它是用于 HotpotQA、TriviaQA 等“每题局部文档语料”的独立变体；原
`mem0_g` 的 LoCoMo/MAB-LME 双 speaker conversation-memory adapter 不修改。通用迁移原则见
[memory_to_document_qa.md](memory_to_document_qa.md)。

## 生命周期与隔离

- 实现：`src/ragbench/methods/memory/mem0_g_document_qa.py:Mem0GDocumentQAMethod`；
- 配置：`configs/methods/mem0_g_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`；
- 每题创建独立 runtime，以 `{qid}::documents` 为唯一 `user_id` / vector 与 graph scope；逐篇写入该题
  的 source documents，回答时只搜索一次该 scope。

DocQA 没有真实 speaker、session 或事件时间，adapter 不伪造这些字段。写入 metadata 只包含 source id、title、
source rank、sample id 与 `input_mode=document_qa`。每一篇 source 的失败被隔离，不能跳过该题后续 documents。

## Vector 与 Graph ingestion

`mem0_g` 的普通 `Memory.add(..., prompt=...)` 路径不会消费 per-call `prompt`；该参数仅用于 upstream
procedural-memory 路径。因此本变体在**自己的** `Memory.from_config()` runtime 中设置顶层
`custom_instructions=document_qa_factual_source_v1`，使 vector fact extraction 将输入视为 factual-QA 的
reference source，抽取原子、显式支持的事实，而非 user profile / conversation attribution。

图路径保持 Mem0-G 的 native tool-call extraction：

- entity/type extraction 原本已是通用文本实体抽取，未改 third-party prompt；
- relation extraction 通过官方 `graph_store.custom_prompt` 增加 document-QA 约束：只抽取原文支持的关系，
  不推断偏好、意图或未明示关系；输入虽经 Mem0 API 以 `role=user` 传入，但它不是 user message，禁止将
  `USER_ID` 写为 entity/source/destination；
- 仍沿用已有的 entity-type fallback、单批 graph 降级但保留 vector result 的鲁棒性修复。

`search()` 使用顶层 `user_id="<qid>::documents"` 限定 QA 文档 namespace；`filters` 只用于额外的 metadata
过滤，不能替代 Mem0-G 当前版本要求的 session scope 参数。该修正只在本 DocQA adapter 中生效，不改变
conversation-memory adapter。

## Answer protocol 与 trace

最终答案对齐 main 的 QA protocol：vector memory `top_k=5`、temperature 0、max tokens 128，以及统一的
`system + Context / Question / Answer` prompt。

vector memories 是主检索结果，保留 source provenance 并作为 `Trace.retrieved_docs`。graph relations 是
Mem0-G 原有的补充检索通路：以 `Supplementary graph relations` 加入 answer context，不伪装为与 vector memory
共同排序的 documents。trace 额外记录 `n_vector_memories`、`n_graph_relations`、relations 本身、图降级统计和
document token 截断记录。

## 后端与运行阶段

默认 method YAML 使用 Kuzu `:memory:`，仅用于快速 smoke：无需 Docker，题目之间自然隔离。正式结果应显式
覆盖为 Neo4j，并启动独占容器、独占端口与 `/raid5` bind mount；不得复用其他实验的 Neo4j 容器或数据库。
两种后端都要求 memory LLM 是启用 native tool-call 的服务。

2026-08-22 的 GraphRAG-Bench 两 chunk Kuzu smoke 使用真实 tool-call vLLM `8008`，`n_errors=0`；这只验证
adapter、tool-call、global corpus 生命周期和答案评测链路，正式实验仍使用独占 Neo4j。

2026-08-23 的 GraphRAG-Bench Neo4j 首次正式运行暴露了一个未提交的适配器回归：`filters={"user_id": ...}`
导致每个 query 在 Mem0-G 的 session-scope 校验处失败，medical subset 因而出现 `1000/1000` errors。该调用
已恢复为与 memory bench 的 `mem0_g.py` 一致的顶层 `user_id=...`，并通过真实 Neo4j + tool-call vLLM smoke
验证 `n_errors=0`。

当前 Neo4j 配置为 `configs/methods/mem0_g_docqa_neo4j.yaml`，method/run ID 为
`mem0_g_docqa_neo4j`，避免与 Kuzu smoke 混淆。7B 的独占实例使用 Bolt `7698`、HTTP `7486`：

```bash
docker run -d --name neo4j-mem0g-docqa \
  -p 7698:7687 -p 7486:7474 \
  -v /raid5/lhz/neo4j/mem0g-docqa/data:/data \
  -v /raid5/lhz/neo4j/mem0g-docqa/logs:/logs \
  -v /raid5/lhz/neo4j/mem0g-docqa/plugins:/plugins \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s \
  -e NEO4J_db_transaction_timeout=300s \
  -e NEO4J_PLUGINS='["apoc"]' neo4j:5
```

GraphRAG-Bench medical/novel 使用另一套独占实例 `neo4j-mem0g-graphrag-bench`，Bolt `7704`、HTTP `7504`，
数据目录为 `/raid5/lhz/neo4j/mem0g-graphrag-bench`；对应 experiment YAML 已切换到
`mem0_g_docqa_neo4j.yaml`，并固定使用 tool-call vLLM `8008`。因此不会复用已完成 HotpotQA/TriviaQA/2Wiki
实验的 `7698` 实例。

上面的路径和容器名是正式实验约定；smoke 可使用同端口但不同容器名和单独的 `*-smoke` bind mount。启动后，运行
时应同时显式传入 `--llm-base-url` 与 `--memory-llm-base-url` 指向同一个 tool-call vLLM 服务；experiment 引用的
通用 answer-model YAML 默认端口为 `8000`，不能依赖它自动跟随 method YAML 的 memory LLM URL。

## 2026-09-15：HotpotQA / 2Wiki graph build（Qwen2.5-7B，8012，分别隔离）

旧的 `neo4j-mem0g-docqa`（7698）可能包含其它历史实验数据，因此本轮不清空或复用它。HotpotQA 与 2Wiki 必须
各自使用独立的 Neo4j 实例；不能因为两个任务串行运行，就把它们写入同一个数据库。

```text
HotpotQA:
  container: neo4j-mem0g-docqa-hotpot-8012
  Bolt:      bolt://localhost:7711
  HTTP:      http://localhost:7511
  data:      /raid5/lhz/neo4j/mem0g-docqa-hotpot-8012/data
  logs:      /raid5/lhz/neo4j/mem0g-docqa-hotpot-8012/logs

2Wiki:
  container: neo4j-mem0g-docqa-2wiki-8012
  Bolt:      bolt://localhost:7712
  HTTP:      http://localhost:7512
  data:      /raid5/lhz/neo4j/mem0g-docqa-2wiki-8012/data
  logs:      /raid5/lhz/neo4j/mem0g-docqa-2wiki-8012/logs

LLM: http://localhost:8012/v1
```

之前临时创建的 `neo4j-mem0g-docqa-hotpot-2wiki-8012` 共享实例已暂停，其目录保留但不作为正式 graph 结果使用。

两个正式实例的启动命令如下；两个 `/data` 目录完全独立，均从空库开始：

```bash
docker run -d --name neo4j-mem0g-docqa-hotpot-8012 \
  -p 7711:7687 -p 7511:7474 \
  -v /raid5/lhz/neo4j/mem0g-docqa-hotpot-8012/data:/data \
  -v /raid5/lhz/neo4j/mem0g-docqa-hotpot-8012/logs:/logs \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s \
  -e NEO4J_db_transaction_timeout=300s neo4j:5

docker run -d --name neo4j-mem0g-docqa-2wiki-8012 \
  -p 7712:7687 -p 7512:7474 \
  -v /raid5/lhz/neo4j/mem0g-docqa-2wiki-8012/data:/data \
  -v /raid5/lhz/neo4j/mem0g-docqa-2wiki-8012/logs:/logs \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s \
  -e NEO4J_db_transaction_timeout=300s neo4j:5
```

Neo4j `/data` 目录保存实际的 Mem0-G graph 节点、关系和索引；它不是 JSON graph dump。实验结果目录中的
`graph_states/*.json` 是轻量级 manifest，只记录对应 Neo4j 位置、dataset、sample/user namespace、完成状态和构图统计，
供后续 `--load-graph-state` 校验和复用。

本轮构图命令的目的有两个：

1. 在干净、独立的 Neo4j 实例中构建 HotpotQA 和 2WikiMultihopQA dev 的可复用 graph，供后续 load-graph 实验使用；
2. 使用新的 prepare accounting 记录每个 prepare 的 wall-clock latency、LLM prompt/completion token，以及 Mem0-G
   vector/graph LLM 的辅助拆分统计。

两项任务可以继续串行运行，但每项任务必须先启动并连接自己的 Neo4j：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=7
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
G=$R/graph_states
mkdir -p "$G"
set -o pipefail

# HotpotQA: use neo4j-mem0g-docqa-hotpot-8012 / Bolt 7711
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_neo4j_hotpotqa_8012.yaml \
  --n-samples 1000 \
  --output-dir "$R" \
  --run-id mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_build_20260915_v2 \
  --save-graph-state "$G/mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_v2.json" \
  --llm-base-url http://localhost:8012/v1 \
  --memory-llm-base-url http://localhost:8012/v1

# Stop HotpotQA's Neo4j only after its graph has been saved, then start the
# separate 2Wiki Neo4j before running the next command.

# 2Wiki: use neo4j-mem0g-docqa-2wiki-8012 / Bolt 7712
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_neo4j_twowikimultihopqa_8012.yaml \
  --n-samples 1000 \
  --output-dir "$R" \
  --run-id mem0_g_docqa_neo4j__2wikimultihopqa-dev__qwen25-7b__n1000__8012__isolated_gpu7_v2 \
  --save-graph-state "$G/mem0_g_docqa_neo4j__2wikimultihopqa-dev__qwen25-7b__n1000__8012__isolated_gpu7_v2.json" \
  --llm-base-url http://localhost:8012/v1 \
  --memory-llm-base-url http://localhost:8012/v1
```

后续复用时必须使用相同数据集对应的 Neo4j 实例和 manifest，例如 HotpotQA 只能加载 HotpotQA 的 manifest，
不能把 2Wiki 的 manifest 加载到 HotpotQA 的数据库。将对应命令中的 `--save-graph-state` 替换为：

```bash
  --load-graph-state "$G/mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_v2.json"
```

这时 graph 加载耗时仍属于 prepare latency，但加载后 query 的 graph 检索和 graph 检索 LLM token 属于 inference。

## 7B 正式运行（n1000）

HotpotQA 与 TriviaQA 均由共享 dataset YAML 固定为与 main RAG 相同的前 1,000 题。Neo4j 容器启动成功后，在同一
tool-call 服务上串行运行：

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0_g/bin/python scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_neo4j_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1 &&
.venv-mem0_g/bin/python scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_neo4j_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## 7B 正式运行：2WikiMultihopQA dev（n1000）

2Wiki 每题使用独立的 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。使用专用
`neo4j-mem0g-docqa`（Bolt `7698`）和 8007 tool-call 服务；不与 Zep 的 Neo4j（7699）共用数据库。
`reset_on_init=true` 会在正式进程初始化时清空 vector index 与 graph，因此此前 smoke 的单题数据不会进入正式结果。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_neo4j_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，Neo4j，n1000）

正式配置使用独立 `neo4j-mem0g-graphrag-bench`（Bolt `7704`，数据在 `/raid5`）和 tool-call vLLM `8008`；两个
subset 串行执行：

```bash
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1 &&
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

正式运行使用独立 Neo4j `neo4j-mem0g-docqa-nq-html`（Bolt `7709`，HTTP `7509`），不复用 Zep 或其它 benchmark 的图数据库。
Mem0-G 使用本地 embedding；answer/memory LLM 使用带 tool-call 的 `8007`。

```bash
mkdir -p /raid5/lhz/neo4j/mem0g-docqa-nq-html/data /raid5/lhz/neo4j/mem0g-docqa-nq-html/logs
docker run -d --name neo4j-mem0g-docqa-nq-html -p 7709:7687 -p 7509:7474 -e NEO4J_AUTH=neo4j/neo4jneo4j -v /raid5/lhz/neo4j/mem0g-docqa-nq-html/data:/data -v /raid5/lhz/neo4j/mem0g-docqa-nq-html/logs:/logs neo4j:5
```

正式 runner 不手动指定 run ID：

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```
