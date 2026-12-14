# 代码仓库整理：待讨论问题

> 历史记录：文中提及的 `scripts/run_graphrag_bench.py` 已从当前整合版移除。

本文记录整个仓库整理过程中尚待确认的设计、复现与工程问题。以下先记录 InstructRAG / EFS 相关发现；后续问题继续追加。

> 下列较早条目保留当时的调查记录，其中路径和“当前”状态可能已经变化；以本节和现行代码为准。

## 2026-12-14：整合调整与真实模型待验证清单

### 已完成的结构调整

- 方法入口统一为 `run_<method>_<benchmark>.py`；DocQA、LoCoMo、MAB-LME 和覆盖多个 benchmark 的入口按用途命名。`run.py` 登记 32 个方法/实例名、232 个组合，其中四个 TCR 配置只登记两个 memory benchmark，符合当前论文范围。
- MAGMA 的 LoCoMo/MAB-LME 入口和 StepSearch 的 memory 入口各自构造对应方法，再调用 `run_memory_benchmark`；不再转发到 A-Mem/Search-R1 的 runner。TCR 四个配置及 RSR/RSR-Truncate 的会话入口也分别在各自目录编排运行，并继续复用已有方法实现。
- 删除旧 GraphRAG 评测、参考、恢复与仅针对旧参考入口的测试；当前 GraphRAG 实际使用的 Local 查询适配器迁到 `src/ragbench/methods/graphrag/graphrag_local_query.py`。
- 本地 embedding API 只保留 `scripts/serve_openai_embeddings.py`，采用原 memory 版本的输出方式，同时提供 `/health`、`/v1/models` 和 `/v1/embeddings`。GraphRAG 支持 `services.graphrag_embedding_base_url` 和 `--embedding-base-url`，与 Zep/Letta 可配置为同一个本地服务。
- InstructRAG 系列使用共享 benchmark 加载入口，不再依赖独立的 `instructrag_suite.py`；旧的固定样本数检查、问题重编号和独立 manifest 已移除。LoCoMo 和 MAB-LME 的会话级与问题级数据形态仍分别保留。
- MemoryBank-SC、已废弃的 Zep 实例、Recall@K 评测代码、旧分类兼容模块与已排除 benchmark 的相关实现已清理。RAPTOR 的旧远程 embedding 客户端已移除，当前入口直接加载本地 embedding 模型。

### 真实 LLM / 服务测试前需核对

1. **依赖来源与 submodule**：当前工作区六个 submodule（A-Mem、Graphiti、Letta、MAGMA、Mem0、Mem0-G）尚未初始化。`/home/lhz/code/LLM-KnowledgeArena` 中六者 HEAD 与本仓库 gitlink 一致，但远端是否都能获取固定提交尚未联网验证；MAGMA 的 `/home` checkout 当前为 detached HEAD，本地原始远端跟踪分支未包含该提交，本仓库配置的是另一个 fork。初始化前核对远端与必要 patch，避免误用其他 checkout。先前用户要求暂不改变现有 Zep 环境的 Graphiti 指向。
2. **MAGMA、StepSearch、TCR、RSR 入口**：对 LoCoMo 和 MAB-LME 各用一小份样本、对应真实依赖和模型运行，核对方法构造、prepare、检索、答案、trace、输出路径及 checkpoint/快照参数；与旧 runner 的同配置输出对照。代码层模拟测试通过不代表真实调用通过。
3. **GraphRAG、Zep、Letta embedding**：启动同一个本地 embedding 服务，核对 `/v1/models` 和 `/v1/embeddings`、模型维度及各自 URL，再分别做小样本端到端运行。GraphRAG 查询适配器已迁移，需检查索引、Local Search 与构建/查询时 embedding 一致性。保留的参考评测脚本已删除，不能再用其旧命令验证。
4. **InstructRAG 和变体**：使用有 `bm25s` 与方法原始依赖的环境核对八个 benchmark 的数据、BM25 检索和 prompt；特别关注移除旧 suite 后问题 ID 和默认样本数量的变化。历史 IR-FR/EFS 配对请求缓存未迁移，独立运行不能宣称与配对执行完全相同。
5. **Memory-R2 与 agentic RAG**：Memory-R2 需要部署匹配的 manager/answer checkpoint；ReasonRAG、Search-R1、StepSearch 使用各自的专门权重及配置。检查服务模型、tokenizer、checkpoint 和实际请求，不能只替换通用 LLM 地址。
6. **经典 RAG HotpotQA provenance**：当前工作区有对 `docs/main_table_methods_provenance.json` 的独立删除变动，而四个经典 RAG 的 HotpotQA 配置默认选择 `retrieval_mode: reuse` 并引用该文件；若删除保留，默认复用会失败。待确认是否改为新鲜检索或恢复必要 provenance，切勿将路径存在测试视为运行验证。
7. **InstructRAG 模型/服务与其它第三方路径**：确认示例配置、demos、模型地址以及 DRAG、GraphRAG 的第三方目录均指向实际可用位置；`third_party/Debate-Augmented-RAG` 和 `third_party/MS-GraphRAG` 在当前工作区默认路径下不存在，可通过机器配置核实实际路径。

上述测试不得覆盖历史结果；按用户要求，正式长时间实验需另行明确指示。

## InstructRAG / EFS：已核对的历史行为

- 论文分类：InstructRAG baseline 属于 non-agentic RAG；IR-PR、IR-FR 和 EFS
  属于 agentic RAG。基线位于 `methods/classic/instructrag.py`，三个控制变体
  位于 `methods/agentic/instructrag_controlled.py`。

- 主表 InstructRAG 适配器与 I05、I06、I07 实验共用 agentic suite 样本准备逻辑。
- 同一语料的 BM25 索引按 corpus hash 在方法对象内部缓存；不同语料或不同
  worker 分别构建，缓存淘汰或进程退出后可能重新构建。
- 历史完整实例运行中，IR-FR（I06）和 EFS（I07）按题配对：同一道题的
  完全相同模型请求复用响应；不同请求或不同题不复用。逻辑 token 按每种方法
  分别计数，物理请求 token 单独统计。该机制影响实际请求数和耗时。
- 上述两种缓存用途不同：索引缓存用于复用语料索引，请求缓存用于历史配对比较。

历史来源：`runs/agentic_suite_20260918/data.py`、`adapters.py` 和
`runs/instructrag_instances_full_20260922/run.py`。它们位于合作者的原始
实验工作区。原始运行的配对方式和指标口径
应保留在复现记录中，不能仅通过改写 runner 追溯性地改变。

## InstructRAG 类关系与待确认问题

- 历史主表实际运行类是 `runs/agentic_suite_20260918/adapters.py` 中的
  `CachedICL`，它继承早期 `InstructRAGICL` 并加入 BM25 语料缓存、提示长度
  修正和长答案配置。历史主表 worker 直接创建 `CachedICL`。
- 后来的 `PublishedICL` 是为实例实验整理的主表基线兼容实现；实例的
  `ControlledInstructRAG` 继承它。旧兼容脚本针对 HotpotQA、NQ-REAR 和
  Medical 部分样本核对过检索与 prompt；不等于全量模型输出验证。
- 当前整理后，non-agentic baseline 使用 `methods/classic/instructrag.py` 的
  `InstructRAGICL`，三个 agentic 实例使用 `ControlledInstructRAG` 的
  `planned`、`feedback`、`adaptive` 模式。前述历史类名不再作为独立方法。
- 本次整理前后做过单题对照：使用真实 tokenizer、BM25 和模拟模型响应，
  比较了 baseline 的检索、索引缓存、prompt、调用和输出，以及三个实例的
  调用与结果；均一致。未做真实模型端到端或全量 benchmark 等价验证。
- 待与合作者确认：历史主表及实例各数据集使用的最终运行脚本、模型和
  prompts；特别是 27B 实验曾额外调整 assistant prefix。之后用相同样本、
  参数和语料实际运行整理前后版本，比较检索、prompt、原始输出、指标和
  成本；相同请求的生成波动与历史配对缓存应单独说明。

## InstructRAG / EFS：待讨论

1. **数据共享接口。** 基线与实例原则上共享样本、语料及检索范围。现有
   历史 `src/ragbench/data/instructrag_suite.py` 曾是迁移中的适配层（现已删除），复用既有 loader，
   负责样本选择、语料范围、corpus hash 等元数据；最终应核对如何并入共享
   benchmark 层，避免另一套方法专属数据流程。LoCoMo、MAB-LME、NQ-REAR、
   HotpotQA 的全量问题 ID、问题、答案和语料 hash 已与历史入口核对一致；
   其余数据集以及模型输入与输出仍需核对。
2. **运行入口与串行执行。** 当前整理方向是 baseline、IR-PR、IR-FR 和 EFS
   都可作为独立方法运行，先支持串行，优先复用项目已有的 `run_method` 和
   benchmark pipeline。InstructRAG 系列现通过 `create_instructrag_method`
   分别构造，并使用共享 `run_method` 串行执行；当前仍为初步入口，
   需要继续核对准备失败处理、数据适配及成本统计。
3. **IR-FR / EFS 配对机制。** 历史上配对并复用同题完全相同请求是有意义的，
   可以减少生成波动，便于比较。当前先支持各方法独立运行；后续再决定配对
   是否作为可选模式，或 IR-FR 与 EFS 的正式对照是否必须配对。无论选择哪种，
   都应标注配置，区分逻辑与实际调用；配对缓存下的耗时不能当作独立运行耗时。
4. **历史结果与重新运行。** 如果将来采用独立运行，其结果不能被直接称为
   历史配对运行的精确复现。应保留旧配置及产物来源，并在相同数据、模型、
   prompt 与评价口径下做对照；重复生成可能引入输出波动。
5. **路径和必需输入。** 将模型、数据、InstructRAG 上游 checkout、demos 和
   输出目录集中配置。示例配置不内置本机绝对路径。demonstrations 是方法输入，
   不是重跑自然生成的产物，需明确其来源及可公开的获取方式。

当前仅迁出了数据适配和小规模入口；完整历史批量 runner 的断点恢复、配对
统计和评测发布流程尚未统一迁移。不要把当前入口标为完整论文复现。

## Pipeline 职责与整合检查

- `run_method`：逐题调用通用 `RAGMethod`，保存预测、trace 和 QA EM/F1；
  当前 `prepare_sample` 在异常捕获之外，行为与其他入口不完全相同。
- `run_document_qa_benchmark`：逐样本准备 document-QA 方法，记录准备成本、
  预测、trace 和 QA EM/F1，适合问题局部语料。
- `run_document_qa_global`：共享语料准备一次，再逐题回答，另计算长文本
  指标；适合共享语料，但各方法对于样本级与语料级生命周期的需求应核实。
- `run_memory_benchmark`：以会话/用户历史为单位准备一次，再处理其中多个
  问题；本身保存预测与 trace，质量评测由独立脚本完成。

已将各入口完全相同的 JSON 序列化、document-QA 与 memory 的文档 trace
序列化提取至共享模块；各入口的准备粒度、输出字段与运行流程仍保留。

这些入口存在可共享的输出、异常和统计逻辑，但准备粒度不同。统一时应保留
逐样本、共享语料与会话级三种语义，核对每种方法的索引复用、错误和成本
后再收敛接口；不应只按代码相似度合并。

## 评价口径核对

- 当前 `ragbench.metrics.em_f1` 与合作者 main 的实现一致；QA runner 使用
  `best_score` 对参考答案分别取 EM 和计数型 token F1 最大值。
- MSRS-Story 的 QA EM/F1 沿用该实现；共享语料入口现在对 MSRS 选择所有
  参考答案中的最高 ROUGE-L。非 MSRS 入口的长文本评分默认仍取首个参考答案。
  已用 260 条历史预测比对一组已有 all-reference 报告，ROUGE-L 均值一致。
- memory 分支的历史评估器曾使用集合 F1，但后来的重评分脚本已经将保存的
  简化答案按普通 QA 的 `best_score` 重算。集成版现在让评估器原有的
  `lexical.exact_match` 和 `lexical.f1` 直接使用该口径，多个参考答案逐项
  取最大值；复用旧报告时也重新计算这两个字段。其他 NLP/语义指标不变。
- 代码更新不会改变先前生成的报告或论文数字；已经保存的简化答案可用
  重评分脚本重算。后续仍需核对表格构建、实例 runner、LLM judge 输入及所有
  方法和数据集的完整结果。

## 主表 RAG 协议：待作者确认

1. **RAT 的文档 QA 每步 top-k。** 可读到的 HotpotQA 专用 runner 默认
   `top_k=3`；通用 `run_graphrag_bench.py` 也支持 RAT，并默认 `top_k=5`。
   `runs/shared7b_20260912/job.py` 对通用 benchmark 调用该 runner 的
   `_build_method`，因此 NQ-REAR、GraphRAG-Bench、2Wiki 和 MSRS 的历史执行
   很可能继承 top-5；HotpotQA 则走专用 top-3 runner。RAT 会按草稿部分多次
   生成查询、检索和修订，`top_k` 是每一步的文档数，不是整个问题的总数。
   请主分支作者确认这些历史主表单元格的真实参数，以及后续统一协议应选
   文档 QA 每步 top-3 还是 top-5。当前统一配置暂定所有文档 QA 每步 top-3，
   LOCOMO/MAB-LME top-10；这统一了协议，但非 HotpotQA 文档 QA 可能不同于
   历史通用 runner 的 top-5。

   核对线索：`scripts/run_rat_hotpotqa.py`、
   `scripts/run_graphrag_bench.py`、
   `runs/shared7b_20260912/job.py`、
   `docs/main_table_methods_plain_guide.md`。

2. **RAPTOR 是否使用 no-guess prompt。** 当前可读的 `scripts/run_raptor_eval.py`
   使用 `You are a helpful assistant.` system prompt 和短答案问题模板，没有显式
   的 no-guess 指令；主表说明也称 no-guess 并非所有方法共用。不过，后来的
   `runs/raptor_unknown_all_20261019/config.json` 明确配置了回答不足时输出
   `unknown`，统一配置中的 `qa_tree_manifests` 路径也指向该批次的 manifests。
   这条线索尚不足以确定主表 RAPTOR 答案是否使用过 no-guess，也不能仅凭
   manifest 路径推断历史答案 prompt。请另一位作者核对主表运行记录对应的
   config、trace 或 prompt hash，再决定当前 RAPTOR 配置应保留普通提示词还是
   no-guess 版本；确认前当前统一配置保留普通提示词。

   核对线索：`scripts/run_raptor_eval.py`、
   `runs/raptor_unknown_all_20261019/config.json`、
   `configs/experiments/raptor_rag.yaml` 和
   `docs/main_table_methods_plain_guide.md`。
