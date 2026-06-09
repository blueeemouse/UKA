# Mem0G (mem0 + Kuzu 图记忆) 方法笔记

本文记录 Mem0G 方法（mem0 向量记忆 + Kuzu 图记忆）的接入方案、架构、配置和运行命令。通用方法和 benchmark 设计见 `docs/method_notes/method_integration_guide.md`。

## 方案概述

Mem0G = mem0 向量记忆 + Kuzu 嵌入式图记忆。mem0 的 `Memory` 类在启用 `graph_store` 后，会自动在 `add()` 时抽取实体和关系写入 Kuzu，在 `search()` 时同时搜索向量库和图谱，返回两路结果。

mem0 的图记忆功能在 commit `a488e190`（"feat(oss): port v3 pipeline"）中被移除。本方法通过独立的 submodule `third_party/mem0-g` 使用移除前的版本（`ac9cdd48` + normalize patch `f37082f6`）。

### 与 mem0 方法的差异

| 方面 | mem0 | mem0_g |
|------|------|--------|
| 向量存储 | FAISS | FAISS |
| 图谱存储 | 无 | Kuzu（嵌入式，`:memory:` 或文件） |
| `add()` 返回 | `{"results": [...]}` | `{"results": [...], "relations": {...}}` |
| `search()` 返回 | `{"results": [...]}` | `{"results": [...], "relations": [...]}` |
| 检索信息来源 | 向量记忆文本 | 向量记忆文本 + 知识图三元组 |
| 额外依赖 | 无 | `kuzu`, `rank-bm25` |
| submodule | `third_party/mem0` | `third_party/mem0-g` |

### Kuzu 图记忆的工作原理

Kuzu 是嵌入式列式图数据库，支持 `:memory:` 模式和文件模式。Mem0G 默认使用 `:memory:`，不依赖外部服务。

图记忆 ingest 流程（由 mem0 的 `_add_to_graph` 触发）：

```text
messages → LLM 实体抽取 → BM25 模糊匹配已有节点 →
LLM 关系建立 → 写入 Kuzu（Entity 节点 + CONNECTED_TO 边）
```

图记忆 search 流程：

```text
query → LLM 实体抽取 → BM25 匹配节点名 →
图遍历获取关系三元组 → 返回 [{"source", "relationship", "destination"}, ...]
```

## Graph Store 配置

Kuzu 配置传递路径：

```text
Memory.from_config({
    "graph_store": {
        "provider": "kuzu",
        "config": {"db": ":memory:"},
    },
    ...
})
```

`graph_store.config.db` 可以是 `:memory:`（进程内，不持久）或文件路径（跨进程持久）。默认 `:memory:` 即可满足 benchmark 需求，因为每个 conversation 的 runtime 独立。

图记忆的 LLM 配置与 mem0 主配置共享（即 `memory_llm_*` 配置同时用于向量记忆 extraction 和图谱 entity extraction）。

## 代码结构

```text
src/ragbench/methods/memory/mem0_g.py     # Mem0GConfig + Mem0GMemoryMethod
    Mem0GConfig: 方法配置 dataclass，默认 enable_graph=True
    Mem0GMemoryMethod: 继承 RAGMethod
        _create_memory_runtime(): 创建带 graph_store 的 Memory 实例
        prepare_sample(): ingest 向量 + 图谱
        answer(): 搜索向量 + 图谱，合并结果到 prompt

third_party/mem0-g/                        # 独立 submodule，含 graph 功能
    mem0/memory/kuzu_memory.py             # Kuzu MemoryGraph 实现
    mem0/memory/graph_memory.py            # Neo4j MemoryGraph（未使用）
    mem0/graphs/tools.py                   # 实体抽取 LLM tool 定义
    mem0/graphs/utils.py                   # 图相关 prompt 模板
```

## Trace 字段

`extra` 中新增字段：

| 字段 | 说明 |
|------|------|
| `n_graph_relations` | 两 speaker 图搜索结果三元组总数 |
| `speaker_a_graph_relations` | speaker_a 图搜索结果数 |
| `speaker_b_graph_relations` | speaker_b 图搜索结果数 |
| `graph_entities_added` | prepare_sample 阶段新增的图实体数 |

其余字段（`n_speaker_a_memories`、`llm_latency_ms` 等）与 mem0 一致。

## Prompt 策略

在 mem0 的 answer prompt 基础上增加了 "Knowledge Graph Relations" 节：

```text
Memories for user {speaker_a}:
{speaker_a_memories}

Memories for user {speaker_b}:
{speaker_b_memories}

Knowledge Graph Relations:
{graph_relations}

Question: {question}
Answer:
```

图关系格式为 `Alice --[purchased]--> MacBook` 三元组。通过 `_format_graph_relations()` 去重并格式化。

## 环境与依赖

### 环境创建

```bash
uv venv --python 3.11 .venv-mem0_g
# 从 submodule 安装 mem0-g（含 graph 支持）
uv pip install -e third_party/mem0-g --python .venv-mem0_g/bin/python
# 图数据库和 BM25 依赖
uv pip install kuzu rank-bm25 --python .venv-mem0_g/bin/python
# 本地 embedding 依赖
uv pip install sentence-transformers faiss-cpu --python .venv-mem0_g/bin/python
```

`third_party/mem0-g` 指向 `blueeemouse/mem0.git` 的 `llm-knowledgearena-mem0-graph` 分支（commit `0aadf784`）。

### Patch

`patches/third_party/mem0-g-entity-type-missing.patch`：7B 模型的 tool-call 偶尔遗漏 `entity_type` 或 `entity` 字段，使用 `.get()` 默认值替代直接 key access 以避免 KeyError。涉及 `kuzu_memory.py` 和 `memgraph_memory.py` 的 `_retrieve_nodes_from_data` 方法。

### 前置服务

mem0_g 的图实体抽取依赖 LLM tool calling（详见 `third_party/mem0-g/mem0/graphs/tools.py` 的 `EXTRACT_ENTITIES_TOOL` / `RELATIONS_TOOL`，以及 `memgraph_memory.py:223-285` 的 `generate_response(..., tools=...)` 调用）。

因此 vLLM 必须开启 tool-call 支持（即使 memory_llm 和 answer_llm 共用同一端口）：

```bash
# vLLM with tool-call support for graph entity extraction & answer generation
CUDA_VISIBLE_DEVICES=1 \
python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
    --port 8004 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

## 运行命令

### LOCOMO Smoke（5 samples）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_locomo_demo.yaml
```

### LOCOMO 正式（5 categories, all samples）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_locomo.py \
    --config configs/experiments/mem0_g_locomo.yaml
```

### LongMemEval Smoke（2 samples）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval_demo.yaml
```

### LongMemEval Sample100

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval_sample100.yaml
```

### LongMemEval 全量（500 questions）

```bash
.venv-mem0_g/bin/python scripts/run_mem0_g_longmemeval.py \
    --config configs/experiments/mem0_g_longmemeval.yaml
```

## 已知问题与限制

1. **Kuzu `:memory:` 模式不持久**：每个 runtime 目录独立，进程退出后图数据丢失。正式运行时临时 runtime 目录在进程结束时自动清理，无影响。
2. **图实体抽取额外消耗 LLM token**：`memory.add()` 在 `infer=True` 时本身已调用 LLM extraction，图功能的 `_add_to_graph` 会额外调用 LLM 做实体抽取和关系建立。当前 `prepare_token_usage_available = false`，未单独统计这部分 token。
3. **BM25 检索精度有限**：Kuzu `MemoryGraph.search()` 使用 BM25 对实体名做关键词匹配，不直接做语义搜索。如果 query 实体名与存储实体名差异较大，图检索可能无结果。
4. **`graph_db_path` 支持文件模式**：如需调试图内容，可设置 `graph_db_path` 为具体文件路径（如 `"/tmp/mem0_g_graph"`），用 Kuzu CLI 或 Python 连接查看。
5. **graph_store 配置仅 Kuzu 经过测试**：代码层面支持 Neo4j、Memgraph、Apache AGE 等，但本方法仅测试了 Kuzu（`:memory:` 模式）。
