# 实验设计差异记录

本文档记录各记忆方法在框架实现中的设计差异，这些差异可能影响跨方法对比的公平性。后续如有方法参数调整或重新对齐，应在此记录。

## 1. 检索范围：per-speaker vs 全局

| 方法 | answer 阶段检索次数 | 检索范围 | 有效 top_k |
|------|-------------------|---------|-----------|
| mem0 | 2 次 | `user_id=speaker_a` + `user_id=speaker_b` | 2 × `top_k`（默认 20） |
| mem0_g | 2 次 | `user_id=speaker_a` + `user_id=speaker_b` | 2 × `top_k`（默认 20）+ graph relations |
| memorybank | 1 次 | 全局 flat list | 1 × `top_k`（默认 10） |
| zep | 1 次 | `group_id=sample_id` | ~10 edges + 10 nodes + 5 episodes + 3 communities |
| letta (`retrieval_prompt`) | 1 次 | 全局 archival memory | 1 × `top_k`（默认 10） |
| letta (`agent_loop`) | 隐式 | Agent 内部决定 | 不在 Trace 中暴露 |

**原因**：mem0 的 user-level 隔离强制分 speaker 检索；其他方法将所有记忆存为 flat list，一次检索即可。

**对齐参考**：Memory-in-the-LLM-Era 论文的 mem0 实现同样分 speaker 检索 (`retrieve_k=10`)；memorybank/zep/letta 同样全局检索。当前行为与论文一致。

**待办**：将来可按 `top_k / 2` 对齐（mem0 系列改为 5，全局系列保持 10），使有效检索量一致。

## 2. 记忆粒度

| 方法 | 每次 `prepare_sample`/ingest 存储的内容 |
|------|-----------------------------------------|
| mem0 | 原始对话 message（经 LLM extraction 提炼为结构化记忆文本） |
| mem0_g | 同上 + 知识图谱实体-关系三元组 |
| memorybank | session summary + personality analysis + 原始对话对 |
| zep | 对话 episode（含实体-关系图） |
| letta | 原始对话 message（经 AgentLoop 内部 archived_memory_insert） |

**影响**：memorybank 的 memory doc 量较少（session 级），mem0 每条 message 都有一条记忆，导致检索出的 doc 语义密度不同。

## 3. LLM 服务架构

| 方法 | memory_llm（ingestion 阶段） | answer_llm（回答阶段） |
|------|----------------------------|----------------------|
| mem0 | 8000/8004，同 answer_llm | 8000/8004 |
| mem0_g | 8004，**需 tool-call** | 8004 |
| memorybank | 8004（session summary + personality） | 8004 |
| zep | 无（Zep 服务内部自带 LLM） | 8004 |
| letta (`retrieval_prompt`) | 无（Letta 内部自带 LLM/embedding） | 8004 |
| letta (`agent_loop`) | 同 agent 内部 LLM | 同 agent 内部 LLM |

**影响**：zep/letta 的内部 LLM 请求不被本框架统计；mem0/memorybank 的 ingestion LLM 调用同样不被统计（`prepare_token_usage_available = false`）。跨方法对比 token 消耗时需注意统计口径差异。

## 4. Ingestion 阶段 LLM 调用

| 方法 | `infer` / extraction | 额外 LLM 调用 |
|------|---------------------|--------------|
| mem0 | `infer=True` 时每条 message 调用 LLM 提取记忆 | 无 |
| mem0_g | `infer=True` 时同上 | 图 entity extraction + relation establishment（各 1 次 tool-call per batch） |
| memorybank | 无需 `infer`，直接用 LLM 生成 session summary + personality | 每 session 调用 LLM summarization + 每 conversation 调用 personality extraction |
| zep | 无 | Zep 内部维护 graph 结构 |
| letta | 无 | Letta agent loop 内部自行决定 |

**影响**：`infer=True` 时 mem0 每条 message 调一次 LLM；`infer=False` 时跳过，直接用原始文本作为记忆内容。正式实验应统一使用 `infer=True`。

## 5. 图存储后端

| 方法 | 图存储 | 持久性 | 检索方式 |
|------|--------|--------|---------|
| mem0_g | Kuzu `:memory:` | 进程结束后释放 | BM25 匹配实体名 → Cypher 查询关联路径 |
| zep | Graphiti（内部） | Zep 服务管理 | Graphiti 搜索引擎，支持边/节点/社区检索 |

**注意**：mem0_g 的 Kuzu 图是 in-memory 且每个 sample 独立，不跨 sample 共享。zep 的 Graphiti 是 Zep 服务内部持久化图。

## 6. Answer 阶段 prompt

各方法的 answer prompt 结构不同，直接影响 LLM 对检索结果的使用方式：

- **mem0 / mem0_g**: 分 speaker_a/speaker_b 列出记忆，mem0_g 额外列出 graph relations
- **memorybank**: 统一 `{context_str}` 包含所有检索到的记忆 doc
- **letta (`retrieval_prompt`)**: 统一排列检索到的 passage
- **zep**: 包含边-节点-社区-剧集四部分

**注意**：prompt 差异不属于"公平性"问题，而是方法特性。比较时需关注的是各方法是否能有效利用其检索到的信息回答。

## 7. 评估指标口径

参考 `docs/benchmark_notes/longmemeval.md`：
- 所有方法使用同一套评估 pipeline（`src/ragbench/metrics/`）
- Answer 需先经 `answer_simplify.py` 归一化
- 语义相似度使用 `Qwen3-Embedding-0.6B` 做 cosine + BERTScore `bert_f1`
- LOCOMO 额外计算分类别 accuracy
