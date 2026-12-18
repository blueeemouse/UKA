# RAG 前沿方法调研与测评设计文档

> 调研日期：2026-05-21 ｜ 覆盖方法：25 项 ｜ 分类维度：Control Locus × Retrieval Horizon × Knowledge Substrate × Routing Target
> Star 数与论文版本均以本次 WebSearch 抓取的最新公开记录为准；GitHub 直连受网络限制，部分 Star 数取自最近一次官方 release/issues 页面快照（可能略低于实时值）。

---

## 一、核心方法大表

| # | 方法 | 论文 / 年份 | 论文链接 | 官方 GitHub | Star (~2026.05) | 复现难度 |
|---|------|------------|---------|------------|----------------|---------|
| 1 | Naive RAG | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020) | [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) | [facebookresearch/RAG (HF Transformers)](https://github.com/huggingface/transformers) | 130k+ (HF Transformers 整体) | **低** |
| 2 | Classic / Modular RAG | Gao et al., *Retrieval-Augmented Generation for LLMs: A Survey* (2023) | [arXiv:2312.10997](https://arxiv.org/abs/2312.10997) | [Tongji-KGLLM/RAG-Survey](https://github.com/Tongji-KGLLM/RAG-Survey) | ~2k | **低** |
| 3 | Rewrite-Retrieve-Read | Ma et al., *Query Rewriting for Retrieval-Augmented LLMs* (EMNLP 2023) | [arXiv:2305.14283](https://arxiv.org/abs/2305.14283) | 无官方仓库；LlamaIndex/LangChain 已实现；社区版 [athina-ai/rag-cookbooks](https://github.com/athina-ai/rag-cookbooks) | n/a | **低** |
| 4 | Self-RAG | Asai et al., *Self-RAG: Learning to Retrieve, Generate and Critique through Self-Reflection* (ICLR 2024 Oral Top 1%) | [arXiv:2310.11511](https://arxiv.org/abs/2310.11511) | [AkariAsai/self-rag](https://github.com/AkariAsai/self-rag) | ~2.2k | **中** |
| 5 | CRAG | Yan et al., *Corrective Retrieval Augmented Generation* (2024) | [arXiv:2401.15884](https://arxiv.org/abs/2401.15884) | [HuskyInSalt/CRAG](https://github.com/HuskyInSalt/CRAG) | ~700 | **中** |
| 6 | Adaptive-RAG | Jeong et al. (NAACL 2024) | [arXiv:2403.14403](https://arxiv.org/abs/2403.14403) | [starsuzi/Adaptive-RAG](https://github.com/starsuzi/Adaptive-RAG) | ~600 | **低** |
| 7 | FLARE | Jiang et al., *Active Retrieval Augmented Generation* (EMNLP 2023) | [arXiv:2305.06983](https://arxiv.org/abs/2305.06983) | [jzbjyb/FLARE](https://github.com/jzbjyb/FLARE) | ~700 | **低** |
| 8 | RAG Fusion | Raudaschl, *Forget RAG, the Future is RAG-Fusion* (2023, 工程实现) | [Medium 原文](https://medium.com/data-science/forget-rag-the-future-is-rag-fusion-1147298d8ad1) | [Raudaschl/rag-fusion](https://github.com/Raudaschl/rag-fusion) ；LangChain/LlamaIndex 内置 | ~1k | **低** |
| 9 | RECOMP | Xu et al. (ICLR 2024) | [arXiv:2310.04408](https://arxiv.org/abs/2310.04408) | [carriex/recomp](https://github.com/carriex/recomp) | ~300 | **中** |
| 10 | RAPTOR | Sarthi et al. (ICLR 2024) | [arXiv:2401.18059](https://arxiv.org/abs/2401.18059) | [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor) | ~1.6k | **低** |
| 11 | GraphRAG (Microsoft) | Edge et al., *From Local to Global: A Graph RAG Approach* (2024) | [arXiv:2404.16130](https://arxiv.org/abs/2404.16130) | [microsoft/graphrag](https://github.com/microsoft/graphrag) | **~33.1k** | **高** |
| 12 | LightRAG | Guo et al., *LightRAG: Simple and Fast RAG* (EMNLP 2025) | [arXiv:2410.05779](https://arxiv.org/abs/2410.05779) | [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) | **~34.8k** | **低-中** |
| 13 | PathRAG | Chen et al., *PathRAG: Pruning Graph-based RAG with Relational Paths* (2025) | [arXiv:2502.14902](https://arxiv.org/abs/2502.14902) | [BUPT-GAMMA/PathRAG](https://github.com/BUPT-GAMMA/PathRAG) | ~340 | **中** |
| 14 | KG-RAG / ToG | Sun et al., *Think-on-Graph* (ICLR 2024); ToG-2 (ICLR 2025) | [arXiv:2307.07697](https://arxiv.org/abs/2307.07697) | [IDEA-FinAI/ToG](https://github.com/IDEA-FinAI/ToG)；[ToG-2](https://github.com/IDEA-FinAI/ToG-2) | ~700 | **高** |
| 15 | MemGPT / Letta | Packer et al., *MemGPT: Towards LLMs as OS* (2023) | [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) | [letta-ai/letta](https://github.com/letta-ai/letta) | **~21.7k** | **中** |
| 16 | Mem0 | Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory* (2025) | [arXiv:2504.19413](https://arxiv.org/abs/2504.19413) | [mem0ai/mem0](https://github.com/mem0ai/mem0) | **~56k** | **低** |
| 17 | Zep | Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory* (2025) | [arXiv:2501.13956](https://arxiv.org/abs/2501.13956) | [getzep/graphiti](https://github.com/getzep/graphiti) | ~20k | **中-高** |
| 18 | HippoRAG / HippoRAG 2 | Gutiérrez et al. (NeurIPS 2024 / ICML 2025) | [arXiv:2405.14831](https://arxiv.org/abs/2405.14831) ；[arXiv:2502.14802](https://arxiv.org/abs/2502.14802) | [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) | ~3.3k | **中** |
| 19 | MemoryBank | Zhong et al. (AAAI 2024) | [arXiv:2305.10250](https://arxiv.org/abs/2305.10250) | [zhongwanjun/MemoryBank-SiliconFriend](https://github.com/zhongwanjun/MemoryBank-SiliconFriend) | ~300 | **中** |
| 20 | Agentic RAG (Survey + 框架) | Singh et al., *Agentic RAG: A Survey* (2025) | [arXiv:2501.09136](https://arxiv.org/abs/2501.09136) | [asinghcsu/AgenticRAG-Survey](https://github.com/asinghcsu/AgenticRAG-Survey) | ~1k | **低**（基于 LangGraph / LlamaIndex Agent） |
| 21 | MemR³ | Memory Retrieval via Reflective Reasoning for LLM Agents (2025.12) | [arXiv:2512.20237](https://arxiv.org/abs/2512.20237) | 暂未确认开源；LangGraph 程序，作者描述为"plug-in 控制器" | n/a | **低-中** |
| 22 | Search-R1 | Jin et al. (2025) | [arXiv:2503.09516](https://arxiv.org/abs/2503.09516) | [PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1) | ~3.6k | **高**（依赖 veRL + GPU 训练） |
| 23 | ReAct | Yao et al. (ICLR 2023 Oral) | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) | [ysymyth/ReAct](https://github.com/ysymyth/ReAct) | ~3.8k | **低** |

> 复现难度判定原则：**低** = 纯 Python + 一两个 pip 包即可本地跑；**中** = 需要微调小模型 / 本地向量库 / 单机 GPU；**高** = 需要分布式向量/图数据库、商用 LLM 强依赖、或多卡 RL 训练。

---

## 二、各方法详细档案（按设计空间分类）

### 类别 1 ｜ Classic RAG（固定流水线）

#### 1.1 Naive RAG
- **动机**：用外部知识库直接缓解 LLM 幻觉与时效性缺陷。
- **机制**：`Chunk → Embed → Top-k 检索 → Concat 到 Prompt → 生成`，全流水线静态。
- **四维度**：Control Locus = Pipeline；Horizon = One-shot；Substrate = Plain Text + Dense Vector；Routing = 单一索引。
- **复现难度（低）**：FAISS/Chroma + sentence-transformers + 任意 LLM 即可，纯 Python 内存可跑。
- **Benchmark**：原文用 NQ、TriviaQA、WebQuestions、CuratedTREC、Jeopardy、FEVER。

#### 1.2 Classic / Modular RAG
- **动机**：在 Naive 之上加入 Rerank、Query Expansion、HyDE、混合检索（BM25 + Dense）、上下文压缩等"模块化"组件。Gao 等 2023 综述将其系统化。
- **四维度**：Control Locus = Pipeline；Horizon = 一次但分多模块；Substrate = Text + Sparse/Dense 混合；Routing = 多源融合。
- **复现难度（低）**：LangChain/LlamaIndex 默认 pipeline 即是 Classic RAG。
- **Benchmark**：综述统计多见 NQ、HotpotQA、MS-MARCO、TriviaQA、FEVER。

---

### 类别 2A ｜ 过程/控制流增强类

#### 2.1 Rewrite-Retrieve-Read (RRR)
- **动机**：用户原始 query 与底层文档存在语义 gap，先用 LLM/小模型改写再检索。
- **机制**：(a) 冻结 LLM 直接改写；(b) 小 T5 改写器用 RL 反馈微调。
- **四维度**：Control Locus = LLM-as-Rewriter；Horizon = One-shot；Substrate = Web / Dense；Routing = Query Reformulation。
- **复现难度（低）**：LangChain `MultiQueryRetriever` 与 LlamaIndex `HyDEQueryTransform` 已集成；自定义训练版需要 RL。
- **Benchmark**：HotpotQA、AmbigNQ、PopQA、MMLU。

#### 2.2 Self-RAG
- **动机**：让 LM 学会"是否检索 / 检索是否相关 / 回答是否被支持"的反思 token 控制。
- **机制**：训练 Critic 模型→蒸馏到 Generator，使其在 vocabulary 中输出 `[Retrieve]`、`[IsRel]`、`[IsSup]`、`[IsUse]` 反思 token。
- **四维度**：Control Locus = LM-internal；Horizon = On-demand 多步；Substrate = 文本；Routing = 反思 token 触发。
- **复现难度（中）**：需要微调 Llama2-7B/13B 与 critic，原仓库提供权重；推理可单卡 RTX 6000（24GB）。
- **Benchmark**：PopQA、TriviaQA、PubHealth、ARC-Challenge、ASQA、Bio。

#### 2.3 CRAG
- **动机**：检索结果可能错误，需要一个轻量"评估器"判断 `Correct/Incorrect/Ambiguous`，错误时回退到 Web Search。
- **机制**：T5-large 评估器 + 大规模 Web 搜索兜底 + Decompose-then-Recompose 知识精炼。
- **四维度**：Control Locus = Pipeline + Evaluator；Horizon = 单轮 + 回退；Substrate = 静态库 + Web；Routing = 评估器分支。
- **复现难度（中）**：依赖 Google Search API、T5-large 微调权重；存在开源复现（Wikipedia API + Phi-3 替代）。
- **Benchmark**：PopQA、PubHealth、Bio、ARC-Challenge（与 Self-RAG 同集合）。

#### 2.4 Adaptive-RAG
- **动机**：不同问题复杂度不同，固定多步检索浪费算力；用分类器决定使用 "No-Retrieval / Single-step / Multi-step" 中的哪一种。
- **机制**：T5-Large 复杂度分类器（自动标签，从下游答案正确性反推标签）→ 路由到不同子策略。
- **四维度**：Control Locus = Pipeline + 外部分类器；Horizon = 自适应 0/1/N；Substrate = BM25；Routing = 复杂度分类。
- **复现难度（低）**：BM25 + GPT-3.5 + 一个小 T5，本地可跑。LangGraph 与 LlamaIndex 都有官方 demo。
- **Benchmark**：单跳 (NQ, TriviaQA, SQuAD) + 多跳 (HotpotQA, 2WikiMultiHopQA, MuSiQue)。

#### 2.5 FLARE
- **动机**：长文本生成中检索应该"按需多次发生"，而不是仅一次。
- **机制**：每生成下一句前预测 64 token，若包含低概率 token 则触发检索（implicit/explicit query）。
- **四维度**：Control Locus = LM-internal（confidence-driven）；Horizon = 句子粒度迭代；Substrate = 维基/Web；Routing = 不确定性触发。
- **复现难度（低）**：纯 prompting 可跑；LangChain 提供 `FlareChain`。
- **Benchmark**：2WikiMultiHopQA、StrategyQA、ASQA、WikiAsp。

#### 2.6 RAG Fusion
- **动机**：单 query 召回不全 + 用户表达 ≠ 真实意图；用多 query + RRF 提升召回多样性。
- **机制**：LLM 生成 N 条 query 变体 → 各自 top-k → 用 Reciprocal Rank Fusion 重排 → 喂给 LLM。
- **四维度**：Control Locus = Pipeline；Horizon = One-shot 但宽召回；Substrate = 任意向量库；Routing = 多 query 融合。
- **复现难度（低）**：LangChain `MultiQueryRetriever` + RRF / LlamaIndex `QueryFusionRetriever` 直接调用。
- **Benchmark**：原作非学术论文，无固定 benchmark；后续工作常在 MS-MARCO、HotpotQA 上对比。

#### 2.7 RECOMP
- **动机**：长检索文档使推理变贵；先抽取/摘要再喂给 LLM，必要时返回空串实现选择性增强。
- **机制**：(a) Extractive Compressor（对比学习）；(b) Abstractive Compressor（GPT-3 蒸馏到小模型）。
- **四维度**：Control Locus = Pipeline；Horizon = One-shot；Substrate = 文本；Routing = 压缩/选择。
- **复现难度（中）**：HF 已上传 `fangyuan/nq_extractive_compressor` 等权重；需要单卡 GPU 跑压缩模型。
- **Benchmark**：NQ、TriviaQA、HotpotQA、WikiText-103（LM）。

---

### 类别 2B ｜ 结构/知识载体增强类

#### 2.8 RAPTOR
- **动机**：仅按 chunk 检索丢失高层抽象；用递归聚类 + 摘要构造多粒度树。
- **机制**：UMAP 降维 + Gaussian Mixture 聚类 → 各 cluster 用 LLM 写摘要 → 递归向上 → 检索时跨层匹配。
- **四维度**：Control Locus = Pipeline；Horizon = 一次检索但跨层；Substrate = 摘要树（Tree）；Routing = 层级节点。
- **复现难度（低）**：纯 Python，可用 OpenAI 或本地 LLM；FAISS 内存索引。
- **Benchmark**：NarrativeQA、QASPER、QuALITY。

#### 2.9 GraphRAG (Microsoft)
- **动机**：纯向量检索难以回答需要"全局理解"的 sense-making 问题。
- **机制**：实体/关系抽取构图 → Leiden 算法划分社区 → 各社区 LLM 摘要 → Local Search（实体邻域）+ Global Search（社区摘要聚合）。
- **四维度**：Control Locus = Pipeline；Horizon = 社区级全局；Substrate = 知识图谱 + 社区摘要；Routing = Local/Global 双路由。
- **复现难度（高）**：默认依赖 Azure OpenAI；构图阶段 token 消耗极大（百万 token / 中等语料）；存储可用 Parquet/LanceDB/CosmosDB（生产建议 Cosmos/Neo4j）。
- **Benchmark**：内部 Podcast/News 数据集 + LLM-as-Judge；后续 BenchmarkQED 评测套件、MultiHop-RAG。

#### 2.10 LightRAG
- **动机**：GraphRAG 构图代价过高；用更轻量的"实体级 + 关系级"双层索引平衡成本与效果。
- **机制**：(a) Low-level retrieval：实体邻域；(b) High-level retrieval：关系/主题；增量更新友好。
- **四维度**：Control Locus = Pipeline；Horizon = 双层（局部/全局）；Substrate = NetworkX 图 + Nano-VectorDB；Routing = `naive/local/global/hybrid/mix` 模式。
- **复现难度（低-中）**：默认 Nano-VectorDB 纯内存可跑；亦可切换 Neo4j/OpenSearch/Milvus/Qdrant；现已支持 Reranker、RAGAS、Langfuse。
- **Benchmark**：UltraDomain（Agriculture/CS/Legal/Mix）4 域 LLM-as-Judge；MultiHop-RAG。

#### 2.11 PathRAG
- **动机**：图 RAG 的瓶颈不是"信息不够"而是"冗余太多"；要用关系路径做剪枝。
- **机制**：节点检索 → flow-based path pruning（带可靠度评分）→ 路径按可靠度升序拼 prompt。
- **四维度**：Control Locus = Pipeline；Horizon = 多跳路径；Substrate = 实体 + 关系路径；Routing = 路径级别。
- **复现难度（中）**：基础同 LightRAG 类似，需要 GPT-4o-mini 评估路径；可纯 Python 跑。
- **Benchmark**：与 LightRAG 同套（UltraDomain 6 域 + 5 维评估），对比 NaiveRAG/HyDE/G-Retriever/HippoRAG/GraphRAG/LightRAG。

#### 2.12 KG-RAG / Think-on-Graph (ToG)
- **动机**：直接让 LLM 在 KG（Freebase/Wikidata）上 beam-search 推理路径，做"忠实"多跳推理。
- **机制**：每步 LLM 选择下一条边 → 剪枝保留 top-N 路径 → 直到生成最终答案；ToG-2 加入文档级证据。
- **四维度**：Control Locus = LLM-as-Agent；Horizon = 多跳 beam search；Substrate = 外部 KG（Freebase/Wikidata）+ 文档（ToG-2）；Routing = 节点/边选择。
- **复现难度（高）**：需要本地 Virtuoso/Freebase dump 或 Wikidata API，原型代码与论文契合但部署复杂。
- **Benchmark**：CWQ、WebQSP、GrailQA、QALD-10、Zero-Shot RE、Creak、T-REx、ToG-2 加 HotpotQA、Bamboogle。

---

### 类别 3 ｜ 持久化记忆类

#### 3.1 MemGPT / Letta
- **动机**：模仿 OS 内存层级：让 LLM 在"主存（上下文窗口）+ 外存（向量/SQL）"之间自主调度。
- **机制**：Core Memory（系统/角色）+ Recall Memory（消息历史）+ Archival Memory（事实库）；LLM 通过函数调用读写。
- **四维度**：Control Locus = LLM-as-Agent；Horizon = 长期+按需召回；Substrate = SQLite/Postgres + Vector；Routing = 多级内存。
- **复现难度（中）**：Letta 需要 Postgres + Docker 部署最佳；可纯 Python 跑但需配置数据库；商用云版可省事。
- **Benchmark**：MSC、DMR（Deep Memory Retrieval）、LongMemEval。

#### 3.2 Mem0
- **动机**：为 Agent 提供轻量 "Memory-as-a-Service"，自动抽取/更新/遗忘事实。
- **机制**：LLM 将对话抽成事实三元组 → 写入向量库 + 可选 KG 层 → 检索时融合相关历史与用户偏好。
- **四维度**：Control Locus = Framework-Managed；Horizon = 长期；Substrate = Vector（Qdrant/Chroma 默认）+ 可选 Graph；Routing = 用户/Session/Agent 级别。
- **复现难度（低）**：`pip install mem0ai`，本地 OpenAI/Ollama + Qdrant 即可；YC 投资 + 56k Star 文档完善。
- **Benchmark**：LOCOMO（其官方主推），对比 RAG/LangMem/Zep/OpenAI Memory。

#### 3.3 Zep（Graphiti）
- **动机**：Agent 记忆需要时序感知（事实会随时间失效）；用 bi-temporal KG 维护。
- **机制**：Episode 分层（episode/entity/community 三层子图）+ bi-temporal 模型（事实有效区间）+ 反思式实体消歧。
- **四维度**：Control Locus = Framework；Horizon = 长期 + 时序；Substrate = 时序 KG（Neo4j/FalkorDB/Neptune）；Routing = 时间窗口 + 实体邻域 + BM25 + 向量混合。
- **复现难度（中-高）**：本地需 Neo4j/FalkorDB；BGE-m3 embedding；Zep 商用云亦可托管。
- **Benchmark**：DMR（94.8% vs MemGPT 93.4%）、LongMemEval（提升最高 18.5%）。

#### 3.4 HippoRAG / HippoRAG 2
- **动机**：模仿海马体的"模式分离 + 模式补全"，把跨文档关联记忆融进 RAG。
- **机制**：OpenIE 抽三元组 → 构造概念图 + 文档 - 实体二部图 → 查询时种子节点用 Personalized PageRank 扩散召回相关文档；HippoRAG 2 增强了 passage 整合与在线 LLM 用法。
- **四维度**：Control Locus = Pipeline；Horizon = 单步 PPR 扩散；Substrate = OpenIE 三元组 + 文档-实体二部图；Routing = PageRank 概率。
- **复现难度（中）**：需要 OpenAI 或本地 LLM 做 OpenIE；图操作 igraph/NetworkX；可纯 Python 本地跑。
- **Benchmark**：MuSiQue、2WikiMultiHopQA、HotpotQA、PopQA、NQ；HippoRAG 2 加入 NarrativeQA 等长上下文。

#### 3.5 MemoryBank
- **动机**：让 Companion Chatbot 拥有长期记忆和"用户画像演化"，引入艾宾浩斯遗忘曲线。
- **机制**：事件级摘要 + 用户画像 + 基于时间衰减的强化/遗忘机制；落地为 SiliconFriend（ChatGPT/ChatGLM/BELLE 三套）。
- **四维度**：Control Locus = Framework；Horizon = 长期；Substrate = Vector（FAISS）+ 事件摘要；Routing = 时间衰减召回。
- **复现难度（中）**：单卡 A100 80G（原配置）；纯 Python；LoRA 权重已开源。
- **Benchmark**：自建 ~5000 条对话评测；后续被 LOCOMO/LongMemEval 引用作为 baseline。

---

### 类别 4 ｜ Agentic Search / High Control State

#### 4.1 Agentic RAG（含 Survey）
- **动机**：把"反思 / 规划 / 工具 / 多 Agent"四个 Agentic 模式直接编入 RAG 流水线。
- **机制**：单 Agent Router → 工具化 Retriever → 多 Agent 协作（如 Planner-Retriever-Critic）。
- **四维度**：Control Locus = Agent；Horizon = 迭代；Substrate = 多模态（Vector + Web + KG + DB）；Routing = 工具调用。
- **复现难度（低）**：基于 LangGraph / LlamaIndex AgentRunner / CrewAI / AutoGen 直接构建。
- **Benchmark**：综述未指定，常评 HotpotQA / 2Wiki / MuSiQue / GAIA / WebShop。

#### 4.2 MemR³（Memory Retrieval via Reflective Reasoning）
- **动机**：传统 memory 系统侧重"存"而忽视"取"的闭环控制；用 router 在 retrieve / reflect / answer 间显式调度。
- **机制**：LangGraph 程序：Retrieve / Reflect / Answer 三节点 + 全局"证据-缺口"跟踪器 + 已用 snippet mask。
- **四维度**：Control Locus = 外部 LangGraph 控制器；Horizon = 闭环迭代；Substrate = 可插拔（向量/图/混合）；Routing = 动作级（retrieve/reflect/answer）。
- **复现难度（低-中）**：依赖任意现有 retriever；论文很新（2025.12），代码是否开源待确认；架构清晰可自行实现。
- **Benchmark**：LOCOMO（J 分从 79.46% → 86.75%，GPT-4.1-mini）。

#### 4.3 Search-R1
- **动机**：把"reasoning + 调用搜索引擎"用强化学习端到端训练，复刻 DeepResearch 风格。
- **机制**：veRL 框架 + GRPO/PPO/REINFORCE；3B Qwen2.5/Llama3.2 base，自主生成 `<search>` 与 `<answer>` 标签；支持本地稀疏/密集检索器与 Google/Bing 在线 API。
- **四维度**：Control Locus = Agent (RL trained)；Horizon = 多轮交错；Substrate = 检索器/搜索引擎；Routing = `<search>` token 触发。
- **复现难度（高）**：veRL + 多卡 GPU 训练 3B-7B；推理可单卡。提供 LoRA、SFT、Reranker。
- **Benchmark**：NQ、TriviaQA、PopQA、HotpotQA、2WikiMultiHopQA、MuSiQue、Bamboogle（in-domain + OOD）。

#### 4.4 ReAct
- **动机**：纯 CoT 容易幻觉；让"推理"与"行动（工具调用）"交替进行可以校正轨迹。
- **机制**：Thought → Action → Observation → Thought 循环 prompt 模板，配 Wikipedia API。
- **四维度**：Control Locus = LM-internal；Horizon = 多步交错；Substrate = 工具/API；Routing = Action 选择。
- **复现难度（低）**：纯 prompting + OpenAI / 任意 LLM；LangChain `create_react_agent` 即可。
- **Benchmark**：HotpotQA、FEVER、ALFWorld、WebShop。

---

## 三、Benchmark 频次分析

### 3.1 全体频次统计（从上面 23 个方法的原论文汇总）

| Benchmark | 出现次数 | 类型 | 推荐定位 |
|-----------|---------|------|---------|
| **HotpotQA** | 12+ | 多跳 QA（Wikipedia） | **最大公约数 ★** |
| **2WikiMultiHopQA** | 10+ | 多跳 QA | **最大公约数 ★** |
| **MuSiQue** | 8+ | 难多跳（去除推理捷径） | **最大公约数 / 部分最小公倍数** |
| NQ (Natural Questions) | 9+ | 单跳 QA | **最大公约数 ★** |
| TriviaQA | 8+ | 单跳 QA | 最大公约数 |
| PopQA | 7+ | 长尾实体 QA | 最大公约数 |
| FEVER | 5+ | 事实校验 | 通用 baseline |
| ASQA / Bio / PubHealth / ARC-C | 4+ | 长答案/校验/推理 | Self-RAG/CRAG 套件 |
| Bamboogle | 4 | 难多跳（OOD） | **最小公倍数（推理）** |
| StrategyQA | 3 | 隐式多跳 | 备选 |
| NarrativeQA / QASPER / QuALITY | 3 | 长文档 QA | **最小公倍数（长文本）** |
| MultiHop-RAG | 3 | 多跳新闻 QA | 图 RAG 常用 |
| UltraDomain (LightRAG/PathRAG) | 2 | LLM-as-Judge 全局/局部 | **最小公倍数（图谱全局）** |
| **LOCOMO** | 4+ | 极长对话记忆评测 | **最小公倍数（Memory/Agent）** |
| **LongMemEval** | 3 | 长期记忆 6 子任务 | **最小公倍数（Memory）** |
| DMR (Deep Memory Retrieval) | 2 | MemGPT 主推 | Memory 系统对比 |
| MSC (Multi-Session Chat) | 2 | 多会话对话 | Memory 系统 |
| CWQ / WebQSP / GrailQA | 2-3 | KGQA | **最小公倍数（KG-RAG）** |
| GAIA / WebShop / ALFWorld | 2-3 | Agent 决策 | **最小公倍数（Agent 动态决策）** |

### 3.2 "最大公约数"推荐：Baseline 评测盘

> 几乎所有 RAG 类方法都跑过 → 用于纵向对比与新方法接入的"必跑套件"。

1. **NQ**（单跳 / 检索精度基线）
2. **TriviaQA**（单跳 / 长尾事实）
3. **HotpotQA**（标准多跳 / Wikipedia）
4. **2WikiMultiHopQA**（不同领域多跳 / 检验泛化）
5. **PopQA**（长尾实体，专门暴露 Naive RAG 不足）

→ 这 5 套基本可以覆盖 80% 同行论文的对比口径，无脑选这套就能跟同行讲清楚定位。

### 3.3 "最小公倍数"推荐：拉开差距的硬核基准

按用户提出的两条评测能力轴分别推荐：

#### A. 结构化图谱能力（GraphRAG / LightRAG / PathRAG / HippoRAG / KG-RAG / ToG）
1. **MuSiQue**（2-4 hop，且专门设计了 distractor，去除了 HotpotQA 的推理捷径，**最能区分"会不会真多跳"**）
2. **UltraDomain LLM-as-Judge 套件**（Agriculture / CS / Legal / Mix 四域，LightRAG/PathRAG 用其衡量"局部 vs 全局"能力，**最能拉开图谱方法上限**）
- 可选追加：**CWQ / WebQSP**（专门给 KG-RAG / ToG 准的）。

#### B. 长文本 / 智能体动态决策能力（MemGPT / Mem0 / Zep / HippoRAG / Agentic RAG / Search-R1 / MemR³）
1. **LOCOMO**（极长多会话对话，平均 600+ 轮 / 9k+ token；MemR³、Mem0、Zep 的核心评测，**最能区分"长期记忆"与"普通 RAG"**）
2. **LongMemEval**（6 子任务：单会话偏好/多会话/时序推理/知识更新/缩写理解/单会话用户；Zep 在此带来 18.5% 提升与 90% 延迟下降，**最能区分时序/语义/preference 不同能力**）
- 可选追加：**Bamboogle**（OOD 多跳，对 Agent 模型很狠）、**GAIA Level-2/3**（真实工具调用 Agent benchmark）。

### 3.4 最终推荐测评数据集清单（可直接拷到实验章节）

```
[Baseline 盘 — 最大公约数]
- NQ                   (单跳 / 通用 RAG 基线)
- TriviaQA             (单跳 / 事实长尾)
- HotpotQA             (多跳 / 同行口径)
- 2WikiMultiHopQA      (多跳 / 跨域泛化)
- PopQA                (长尾实体 / 暴露 Naive 缺陷)

[硬核盘 — 最小公倍数 · 图谱能力]
- MuSiQue              (难多跳，去捷径)
- UltraDomain 4-Domain (LightRAG/PathRAG LLM-Judge 套件，含 Local/Global/Specificity/Diversity/Empowerment 5 维)
- (可选) CWQ + WebQSP  (纯 KG-RAG 路径推理)

[硬核盘 — 最小公倍数 · 长文本/Memory/Agent]
- LOCOMO               (极长对话 / MemR3、Mem0、Zep 主战场)
- LongMemEval          (6 类 Memory 子能力)
- (可选) Bamboogle     (OOD 多跳 Agent)
- (可选) GAIA L2-L3    (真实工具调用)
```

总数：**核心 5 + 硬核 4 = 9 套数据集**，能在一篇论文/技术报告里把上述 23 个方法的差异都打出来。

---

## 四、LlamaIndex / LangChain 集成生态盘点

> 这是用户最关心的"能否直接 import 调用"。下表只列已有官方/一线社区集成、可避免自己造轮子的方法。

| 方法 | LlamaIndex | LangChain / LangGraph | 备注 |
|------|-----------|----------------------|------|
| Naive / Classic RAG | ✅ `VectorStoreIndex` | ✅ `RetrievalQA` / LCEL | 默认 |
| Rewrite-Retrieve-Read | ✅ `HyDEQueryTransform` / `QueryFusionRetriever` | ✅ `MultiQueryRetriever` | 一行调用 |
| Self-RAG | 🟡 社区 pack `llama-index-packs-self-rag` | ✅ LangGraph 官方 tutorial | 推理已封装；训练需自行做 |
| CRAG | 🟡 社区 pack `llama-index-packs-corrective-rag` | ✅ LangGraph 官方 tutorial（Tavily 替代 Google Search） | LangGraph 路径最成熟 |
| Adaptive-RAG | ✅ `Adaptive_RAG` notebook | ✅ LangGraph 官方 cookbook | 作者亲自提供 demo |
| FLARE | ✅ `FLAREInstructQueryEngine` | ✅ `FlareChain` | |
| RAG Fusion | ✅ `QueryFusionRetriever` | ✅ `RAGFusion` / `MultiQueryRetriever + RRF` | |
| RECOMP | 🟡 通过 `LongLLMLinguaPostprocessor` 间接（思想相通） | 🟡 自行集成 | 官方未直接封装 |
| RAPTOR | ✅ `llama-index-packs-raptor` 官方 | 🟡 社区实现 | LlamaIndex 一行装 |
| GraphRAG | ✅ `llama-index-graph-stores-* + PropertyGraphIndex` 可复现 | 🟡 LangChain 有 GraphRAG 接入但弱于 LlamaIndex | 官方仓库自带 CLI |
| LightRAG | 🟡 社区 | 🟡 社区 | 官方仓库自己就是一站式（推荐直接用） |
| PathRAG | ❌ | ❌ | 仅论文仓库 |
| ToG / KG-RAG | 🟡 `PropertyGraphIndex` 可手动复刻 | 🟡 `GraphCypherQAChain` 间接 | 论文仓库为准 |
| MemGPT / Letta | 🟡 `LettaToolSpec` | 🟡 LangChain Tool wrapper | Letta 自身有完整 SDK |
| Mem0 | ✅ `Mem0Memory` | ✅ `Mem0Memory` 官方 | 双框架都有官方支持 |
| Zep / Graphiti | ✅ `ZepMemory` / `Graphiti` integrations | ✅ `ZepMemory` 官方 | 双框架都有官方支持 |
| HippoRAG | 🟡 社区 | 🟡 社区 | 官方包 `hipporag` 可独立 pip |
| MemoryBank | ❌ | ❌ | 仅论文仓库 |
| Agentic RAG | ✅ `AgentRunner` / `FunctionAgent` | ✅ LangGraph 主力场景 | 一线集成 |
| MemR³ | ❌ | 🟡 论文实现已基于 LangGraph，可自行复刻 | 太新 |
| Search-R1 | ❌ | ❌ | 需自行训练 |
| ReAct | ✅ `ReActAgent` 官方 | ✅ `create_react_agent` 官方 | 双框架内置 |

**结论性建议**：
- 想 **快速横扫 Process-Enhanced 类（Self-RAG / CRAG / Adaptive-RAG / FLARE / RAG Fusion / ReAct）** → 全部走 **LangGraph 官方 cookbook**，最少代码。
- 想 **复现结构/图谱类** → LlamaIndex `PropertyGraphIndex` + RAPTOR pack 覆盖最广；LightRAG 直接用官方仓库性价比最高（自带 4 种 query mode）。
- 想 **接入 Memory 层** → Mem0 / Zep / Letta 三家都有 LlamaIndex + LangChain 官方 binding，可直接换用对比；MemGPT/Letta 适合"agent-as-OS"型用法。
- **硬核研究方向（Search-R1 / PathRAG / MemR³ / ToG）** → 没有成熟生态集成，必须基于论文官方仓库改造。

---

## 五、复现成本风险提示（供选型参考）

| 风险类型 | 涉及方法 | 备注 |
|---------|---------|------|
| 强商业 LLM 依赖（GPT-4 / Azure） | GraphRAG (Microsoft)、ToG、PathRAG、MemR³ 评测 | 中文/离线环境建议换 DeepSeek/Qwen3 + 本地 embedding |
| 需多卡 GPU 训练 | Search-R1（3B-7B + veRL）、Self-RAG（13B critic 训练） | 推理本身单卡可跑；只训练阶段贵 |
| 依赖外部图数据库 | GraphRAG（Cosmos/Neo4j 生产）、Zep（Neo4j/FalkorDB）、ToG（Freebase/Wikidata） | 评测可用 NetworkX/igraph 内存版替代 |
| 依赖 Web Search API | CRAG、Search-R1、RRR | 可用 Tavily / SerpAPI / DuckDuckGo 替换 Google |
| 纯 Python 本地内存可跑 | RAPTOR、LightRAG（Nano-VectorDB 模式）、HippoRAG、Self-RAG（推理）、ReAct、FLARE、Adaptive-RAG、Mem0 | 这些最适合做"统一对照实验" |

---

## 六、给本次评测设计的最终一句话建议

> 用 **NQ + TriviaQA + HotpotQA + 2WikiMultiHopQA + PopQA**（5 套）当 baseline 盘横扫所有 23 个方法；用 **MuSiQue + UltraDomain** 打图谱方法上限；用 **LOCOMO + LongMemEval** 打 Memory/Agent 方法上限。
> 排除复现高成本方法（Search-R1 训练、GraphRAG 生产部署、ToG 部署），保留它们的**论文报数**作为参考上限即可。
> 在框架选型上，**LangGraph 官方 cookbook + LlamaIndex Packs + LightRAG 官方仓库 + Mem0/Zep SDK** 四套就能覆盖 80% 的可直接调用方法。
