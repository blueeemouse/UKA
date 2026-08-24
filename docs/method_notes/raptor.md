# RAPTOR

## MAB LME（7B 正式运行）

```bash
.venv-raptor/bin/python scripts/run_raptor_longmemeval.py \
    --config configs/experiments/raptor_mab_lme.yaml
```

端口：8006。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
RID=raptor__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260729-0516
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "$R/predictions/$RID.jsonl" \
  --simplify \
  --simplify-base-url http://localhost:8006/v1
```

## 状态

本文档记录 RAPTOR 迁移到当前 memory benchmark 框架的实现口径和第一版实现。
当前已完成 RAPTOR 专用环境、官方 submodule、main 本地 patch、adapter、配置和
memory benchmark runner；正式大规模评估尚未开始。

第一版的目标是：直接沿用 main 当前使用的 RAPTOR tree construction、clustering、
summary 和 retrieval 核心，只适配当前框架的 `RAGMethod`、memory benchmark
sample 粒度、LLM/embedding 接口、配置和 trace 输出。

## 来源和 provenance

main worktree 当前 commit：

```text
75a2ba704d7aac32633f90efd3dfc3dc37482a31
```

main 的 RAPTOR runner 是：

```text
/home/lhz/code/LLM-KnowledgeArena-main/scripts/run_raptor_eval.py
```

这个 runner 本身不是 RAPTOR tree 算法的实现，而是从外部 package 导入：

```python
from raptor import RetrievalAugmentation, RetrievalAugmentationConfig
```

当前机器上的 reference clone 是：

```text
/raid5/zhiyangli/CompareMethod/raptor
```

其 upstream remote 是：

```text
https://github.com/parthsarthi03/raptor.git
```

该仓库 README 也使用这个地址作为 RAPTOR 官方开源仓库。当前 clone 的 HEAD 是：

```text
7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767
```

但当前 clone 存在未提交修改。检查 diff 后，真正影响算法行为的修改只有一处：

```diff
- reduction_dimension=10
+ reduction_dimension=2
```

该修改位于 `raptor/cluster_tree_builder.py`，会影响 UMAP 降维维度、聚类结果和最终
tree 结构。其它被标记为 modified 的文件主要是 executable bit 变化；二进制文件也
没有内容级 diff。因此正式迁移前必须：

1. 对当前 clone 的工作区 diff 做 provenance 检查；
2. 确认 main 实际实验使用的是 upstream commit 还是这些本地修改；
3. 以确认后的版本作为 `third_party/raptor` submodule 的固定 commit；
4. 将 `reduction_dimension=2` 作为 main 实际实验行为单独保存为 patch，并在本文档
   记录该 upstream 差异；文件权限变化不作为方法逻辑迁移。

当前项目不应继续硬编码 `/raid5/zhiyangli/CompareMethod/raptor` 路径。

## 第三方代码引入方式

计划使用官方仓库作为 submodule，并通过 parent repository 的 patch 保留当前 main
实验所需的本地行为：

```text
third_party/raptor/
```

adapter 只从 `third_party/raptor` import。RAPTOR 核心文件尽量保持原样，不在
adapter 迁移过程中修改以下逻辑：

- `RetrievalAugmentation` 和 `RetrievalAugmentationConfig`；
- `ClusterTreeBuilder` 和 RAPTOR clustering；
- `TreeRetriever` 的 collapsed-tree / layer retrieval；
- `TreeBuilder` 的 text splitting、leaf node 和 summary node 构造；
- RAPTOR 原始的 summary 和 QA model 接口。

具体构建方式：

1. `third_party/raptor` 指向官方仓库的 upstream commit
   `7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767`；
2. 在当前项目增加
   `patches/third_party/raptor-reduction-dimension-2.patch`；
3. 安装/运行环境初始化时应用这个最小 patch；
4. 不把 `/raid5` clone 的 dirty working tree 直接复制成 submodule，也不保留无关的
   executable bit 变化。

这样 submodule 仍然来源于官方仓库并固定 upstream commit，同时能够复现 main 当前
runner 实际 import 到的 `reduction_dimension=2` 行为。若后续确认该改动并非实验设计、
而只是临时本地修改，则应移除 patch，并改回 upstream 默认值 `10`。

当前框架只提供外围 adapter：

- 将 `LLMClient` 封装成 RAPTOR 的 `BaseSummarizationModel` 和 `BaseQAModel`；
- 将当前本地 SentenceTransformer embedding 封装成 RAPTOR 的 embedding 接口；
- 将 `Document` 列表转换成 main runner 使用的输入文本；
- 将 RAPTOR 返回结果转换成 `Answer` 和 `Trace`。

## Sample 生命周期

main 的 `scripts/run_raptor_eval.py` 在 sample 循环内部重新创建对象：

```python
for sample in samples:
    ra = RetrievalAugmentation(config=config)
    ra.add_documents(context_text)
    prediction, layer_information = ra.answer_question(...)
```

因此 tree 是 sample-local 的，不会跨 sample 持久复用。下一个 sample 会重新
创建 `RetrievalAugmentation`，上一棵 tree 不再被使用。

当前 adapter 应保持相同生命周期：

```text
prepare_sample(sample)
    └── 创建新的 RetrievalAugmentation
    └── 用当前 sample 的 context_docs 建 tree

answer(query)
    └── 在当前 sample 的 tree 上进行问题级 retrieval 和 QA
```

LOCOMO 一个 `Sample` 包含一个 conversation 和多个 QA，因此同一 conversation
只建一次 tree，多个 QA 复用它。LongMemEval 一个 `Sample` 是一个 question-specific
haystack，通常只有一个 QA，因此每个问题各自建 tree。

RAPTOR 不需要实现 `cleanup_sample()`。当前 Naive RAG、IRCoT、RAT、SubQuery
RAG 和 Adaptive RAG 也没有这个 hook；它们在 `prepare_sample()` 中覆盖 sample-local
index。RAPTOR 则在 `prepare_sample()` 中重新赋值 adapter 内部的 `ra` 引用即可。

## LOCOMO 和 LongMemEval 的问题字段

LOCOMO loader 将一个 conversation 建模为一个 `Sample`：

```text
Sample.question = ""
Sample.context_docs = 整个 conversation 的 turn-level documents
Sample.qa_items = 该 conversation 下的多个问题
```

真正的问题位于 `sample.qa_items[i]["question"]`，runner 随后为每个 QA 创建
`Query.question`。这是为了让 memory/RAG 方法能对一段 conversation 只做一次 ingest
或建索引，然后回答多个问题。

LongMemEval 是 question-level sample，loader 会填充 `Sample.question`，因此可以
使用 sample-level question 做预处理。

## Preselection 口径

main runner 中存在 `--preselect-top-docs`，但默认值是 `None`。不传这个参数时，
RAPTOR 使用全部 `context_docs` 建 tree。

该参数是 RAPTOR tree 构建前的外围预筛选：

```text
context_docs
    └── 用 sample.question 与每个 doc 做 embedding 相似度
    └── 保留 top-N docs
    └── 只用这些 docs 构建 RAPTOR tree
```

`N` 是文档数，不是 token 数，也不是 tree 层数。如果原始文档数少于 N，则全部
保留。main 中部分 GraphRAG-Bench、Frames、2Wiki shell 实验显式传了
`--preselect-top-docs 8`，对应 run id 中的 `pre8`；普通 HotpotQA/TriviaQA
RAPTOR run 没有传入该参数。

第一版当前项目统一默认关闭：

```yaml
preselect_top_docs: null
```

LOCOMO 和 LongMemEval 的第一版 experiment 都不启用。参数仍然保留，以便后续
在 LongMemEval 上单独做 sample-level preselection 实验。

第一版不做 question-level preselection：那会导致同一个 conversation 的每道题
重新筛选并重建 tree，不符合 conversation-level memory 的自然使用方式，也会失去
LOCOMO 多问题复用 tree 的优势。未来可以研究基于多个 QA 问题的 union/multi-query
sample-level preselection，但这是新的变体，不改变第一版默认行为。

配置上由 experiment YAML 控制，而不是在方法类中硬编码 dataset 名称：

```yaml
# 默认关闭
method:
  ref: configs/methods/raptor.yaml
  overrides:
    preselect_top_docs: null
```

未来实验若要打开，再显式设置例如 `preselect_top_docs: 100`。

### 按数据集选择 pre-selection

可以只对 LongMemEval 开启，而不需要在 RAPTOR 方法类中硬编码
`if dataset == ...`。`scripts/run_raptor_memory.py` 会先读取公共
`configs/methods/raptor.yaml`，再把 experiment 的 `method.overrides` 合并进去，
最后用合并后的字典构造 `RAPTORConfig`。因此公共配置继续保持关闭，LOCOMO 不写
override，只有 LongMemEval experiment 覆盖即可：

```yaml
# configs/methods/raptor.yaml：公共默认值
config:
  preselect_top_docs: null

# configs/experiments/raptor_locomo.yaml：继承 null，不启用
method:
  ref: configs/methods/raptor.yaml

# configs/experiments/raptor_longmemeval.yaml：只对 LME 启用
method:
  ref: configs/methods/raptor.yaml
  overrides:
    preselect_top_docs: 100
```

命令行的 `--preselect-top-docs N` 也会在 YAML 之后覆盖该值，但正式实验建议把
数据集差异放在 experiment YAML 中，这样 resolved config 和 run provenance 会明确
记录下来。当前代码的执行位置是 `RAPTOR.prepare_sample()`：
`_selected_docs(sample, embedding_model, top_n)` 先用 `Sample.question` 对所有
`context_docs` 做 embedding 相似度排序，再把选中的 docs 交给
`RetrievalAugmentation.add_documents()` 建 tree。LongMemEval loader 在
`Sample.question` 中填充原始问题，且每个 sample 只有一个 QA，所以这里是一个
sample-level、同时也是该 benchmark 单题粒度的 pre-selection；它不会在同一个
sample 内为多道 QA 重建 tree。LOCOMO 的 `Sample.question` 为空且一个 sample 包含
多个 QA，因此保持关闭。

需要注意：当前实现为了完成预筛选，仍会为所有原始 docs 计算 embedding；节省的主要
是后续 tree 的 leaf/chunk、聚类和 summary LLM 调用，不是全部预筛选成本。因此
`top100` 的收益不能简单按文档数线性折算，必须先用小规模 pilot 实测。

建议的 LME 变体先固定为 `preselect_top_docs: 100`，先跑 3 个 sample，记录
`tree_doc_count`、`tree_node_count`、`tree_build_latency_ms` 和 tree/answer token
usage，再决定是否进行 500-sample 全量。该变体应使用新的 run id（例如包含
`pre100`），不能覆盖 all-doc baseline。

本次按用户要求先跑了 2 个 sample 的 pilot，run id 为
`raptor__longmemeval__qwen25-7b__llm8007__pre100__s2`。实际结果如下：

| sample | 原始 docs | tree docs | tree nodes | tree 构建时间 |
|---|---:|---:|---:|---:|
| `e47becba` | 550 | 100 | 393 | 7.57 分钟 |
| `118b2229` | 485 | 100 | 799 | 14.50 分钟 |

两个 sample 的 tree 构建平均为 11.04 分钟，总 wall-clock 为 22.08 分钟；两条
prediction 和 trace 均已写出，preselection trace reason 均为
`sample_level_embedding_similarity`。以该平均值线性外推 500 个 sample，约为
91.9 小时，即 3.83 天；相较此前 all-doc 实测平均 70.79 分钟/sample，粗略约为
6.4 倍加速。由于 pilot 只有 2 个 sample，且 tree nodes 已从 393 到 799 变化较大，
3.83 天只能作为当前规划估算，正式全量仍应继续观察前几个 sample。

随后在同一个 `exp:raptor-lme-8007` window 中，用命令行
`--preselect-top-docs 8` 跑了相同的 2 个 sample，run id 为
`raptor__longmemeval__qwen25-7b__llm8007__pre8__s2`：

| sample | tree docs | 覆盖 session 数 | tree nodes | tree 构建时间 |
|---|---:|---:|---:|---:|
| `e47becba` | 8 | 5 | 45 | 1.29 分钟 |
| `118b2229` | 8 | 5 | 57 | 1.13 分钟 |

pre8 总 wall-clock 为 2.43 分钟，平均约 1.21 分钟/sample；按这两个 sample 外推
约为 10.1 小时/500 sample，相较 all-doc 约 24.6 天、pre100 粗估约 3.83 天，
速度收益明显。两个 sample 的
LME `answer_session_ids` 都至少有一个 session 被选中的 turn 覆盖（2/2），但它们
都属于 `single-session-user`，这个结果不能代表多 session 或更复杂问题类型。还需
继续检查 evidence recall 和答案质量后，才能决定是否把 8 从 ablation 提升为正式值。

上述 pre8 是命令行临时覆盖，当前 `raptor_longmemeval.yaml` 仍保留
`preselect_top_docs: 100` 作为候选正式配置。

## LongMemEval 全量运行时间与数据规模估算

以下是 2026-07-27 对当前 7B、GPU embedding、8007 LLM endpoint、`tree_max_tokens=150`、
`tree_num_layers=5`、不启用 pre-selection 的实际运行观测，不是理论 benchmark：

| 项目 | 当前观测/估算 |
|---|---:|
| LME 总 sample 数 | 500 |
| 已完成 sample 数 | 11 / 500（2.2%） |
| 每个 sample 的 context docs | 469–616，约 500 |
| 每个 sample 的 tree nodes | 约 3,953–4,209 |
| tree 构建时间 | 67.97–73.28 分钟，平均 70.79 分钟 |
| 当前运行已耗时 | 约 13 小时 47 分钟 |
| all-doc 全量预计耗时 | 约 24.6 天，实际按约 25 天规划 |

当前 trace 的 11 个 sample 均无错误；预测文件尚未写出内容，是因为
`run_memory_benchmark()` 按 sample/QA 持有输出文件并在进程结束前没有 flush，trace
则已经保留了已完成 sample 的记录。当前 full-run 仍然是 all-doc baseline，
`preselect_top_docs=null`。

对 `preselect_top_docs: 100` 的数据量可以做如下确定性估算：每个 LME sample 的
tree 输入从约 500 docs 降到最多 100 docs，tree 输入文档量约降到原来的 20%，
500-sample 全量的 tree 输入约从 25 万 docs 降到最多 5 万 docs；但预筛选仍需扫描
并 embedding 原始约 25 万 docs。tree nodes 和 LLM summary 次数预计会明显下降，
但在没有 3-sample pilot 的实测前，不把“约 20% 的时间”当作有效结论。正式时间
估算应以 pilot 的平均 `tree_build_latency_ms` 外推：

```text
预计全量小时数 = pilot 平均每 sample 秒数 × 500 / 3600
```

这也记录了为什么先做 LME-only pre100 pilot：它能解决当前 all-doc 全量约 25 天
不可接受的问题，同时保留与默认 all-doc RAPTOR 结果的可比 baseline。

## 参数对齐

main 的 `answer_question(max_tokens=3500)` 中的 `max_tokens` 是检索上下文预算，
不是最终回答长度。当前 adapter 将两者拆开：

| 参数 | 第一版建议值 | 语义 |
|---|---:|---|
| `top_k` | 10 | 对齐 memory benchmark 的 retrieval 口径；main 普通 QA 默认 5 |
| `retrieval_max_tokens` | 3500 | RAPTOR 返回给 QA 的上下文 token 上限 |
| `answer_max_tokens` | 128 | 最终回答最大 token，对齐当前 memory RAG 方法 |
| `summary_max_tokens` | 100 | RAPTOR summary 输出长度，沿用 main 配置 |
| `tree_max_tokens` | 150 | RAPTOR leaf chunk/tree builder 配置 |
| `tree_num_layers` | 5 | RAPTOR tree 层数配置 |
| `collapse_tree` | true | 沿用 main 默认 retrieval 行为 |
| `leaf_only` | false | 保留 main 的可选 ablation |
| `temperature` | 0.0 | summary/QA 的默认温度 |
| `preselect_top_docs` | null | 第一版默认关闭 |

Summary prompt 和最终 QA prompt 继续使用 main runner 的职责划分和文本语义；
只将调用后端替换成当前框架的 `LocalVLLMClient`。

## 环境需求

### PyTorch、GPU 与 UnifiedQA 说明

官方 RAPTOR 的 `QAModels.py` 提供了一个可选的 `UnifiedQAModel`，它基于
T5，在本地执行“问题 + 上下文”的问答生成。它只是官方实现支持的一条本地 QA
路径；当前 adapter 没有实例化它，摘要和最终回答都通过框架注入的远程 vLLM
LLM 完成。

当前实际运行路径中，PyTorch 只用于 `sentence-transformers` embedding 模型的
推理：

- 文档和 RAPTOR tree 节点 embedding 可使用 GPU；
- 不进行训练、反向传播、optimizer 更新或参数保存；
- 摘要和最终回答由 8007 的 vLLM 服务完成，不使用本地 PyTorch QA 模型；
- UMAP、GMM 和 tree construction 使用 NumPy、UMAP 和 scikit-learn，主要在 CPU 上执行。

此前为了复现 main historical environment，Python 3.11 RAPTOR venv 使用了
`torch==1.13.1+cu117`。该版本在 RTX 5090 上可以完成简单 embedding 推理，但不
原生支持 `sm_120`；对一个 LOCOMO sample 的 419 个文档进行 embedding 时，得到
了 74 个全零 embedding 行，随后 UMAP 聚类收到 NaN 并失败。CPU 对照结果没有
全零行。

因此当前实际运行环境将 PyTorch 单独调整为 `torch==2.12.0+cu130`，其它 RAPTOR
直接依赖保持与 main historical environment 对齐。升级后的 GPU embedding 检查中
419 行全部有限、非零且互不相同；随后完成的真实 GPU smoke 已通过 leaf embedding、
UMAP/GMM clustering、5 层 tree construction、summary 和最终 QA 请求，未再出现
旧 torch 导致的 NaN 问题。

`envs/raptor-main.txt` 保留 main 的 Python 3.8 historical 版本，其中仍记录
`torch==1.13.1+cu117`；当前机器上的正式 RAPTOR venv 按 `envs/raptor311.txt`
创建，使用 GPU-compatible PyTorch。

当前项目当前主环境使用 Python 3.11。RAPTOR upstream 的 `requirements.txt` 是面向其原始
环境的旧版依赖集合，包含例如 `numpy==1.26.3`、`openai==1.3.3`、
`sentence-transformers==2.2.2`、`transformers==4.38.1` 等固定版本。不能直接用它
覆盖当前框架环境，因为当前框架已经使用较新的这些依赖。

标准 `raptor` package 的 `__init__.py` 会 eagerly import `FaissRetriever`、
`QAModels` 和 clustering modules，因此即使 adapter 只使用
`RetrievalAugmentation`，import 阶段仍需要以下依赖可用：

- 当前框架已有或应继续复用：`numpy`、`openai`、`faiss-cpu`、
  `sentence-transformers`、`tenacity`、`torch`、`transformers`；
- RAPTOR 额外需要显式声明：`tiktoken`、`umap-learn`、`scikit-learn`、`scipy`。

当前 `.venv` 已有大部分基础依赖，但缺少 `tiktoken` 和 `umap-learn`，所以直接
import reference RAPTOR package 目前会失败。

需要区分 upstream requirements 和 main 的实际运行环境。main 的 shell runner 实际
调用的是：

```text
/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python
Python 3.8.20
```

该环境并不等于 upstream `requirements.txt` 的精确安装结果。例如当前检查到的版本
包括 `numpy==1.24.4`、`scipy==1.10.1`、`scikit-learn==1.3.2`、
`sentence-transformers==3.2.1`、`torch==1.13.1+cu117`、`transformers==4.46.3`
和 `openai==2.2.0`。main runner 还会在 import 失败时注入 `umap`、`tiktoken`、
`faiss` compatibility stub；当前 adaptiverag 环境实际没有可用的 faiss import。

因此环境现在分成两个用途：`raptor-main.txt` 保留 main historical reproduction
环境；实际在当前 RTX 5090 上运行完整 tree 的 Python 3.11 venv 使用 GPU-compatible
PyTorch。除 PyTorch/CUDA wheel 外，其余直接运行依赖仍保持与 main historical
环境一致。

当前已验证的环境布局和创建方式如下。正式 venv 与 uv cache 都放在 `/raid5`，仓库中
只保留软链接，和 A-MEM 的环境约定一致：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
git submodule update --init --recursive third_party/raptor
git -C third_party/raptor apply ../../patches/third_party/raptor-reduction-dimension-2.patch
mkdir -p /raid5/lhz/venvs/LLM-KnowledgeArena /raid5/lhz/uv-cache
mkdir -p /raid5/lhz/numba-cache
mkdir -p /raid5/lhz/tiktoken-cache
mkdir -p /raid5/zhiyangli/model/huggingface-cache

UV_CACHE_DIR=/raid5/lhz/uv-cache \
  uv venv /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-raptor --python 3.11
ln -sfn /raid5/lhz/venvs/LLM-KnowledgeArena/.venv-raptor .venv-raptor

UV_CACHE_DIR=/raid5/lhz/uv-cache UV_HTTP_TIMEOUT=600 \
  uv pip install --index-strategy unsafe-best-match \
  --python .venv-raptor/bin/python -r envs/raptor311.txt
```

上面的环境只用于 RAPTOR 的 adapter、memory runner 和小规模 smoke test；正式
memory evaluation 仍使用项目约定的 `.venv-eval`。`envs/raptor-main.txt` 记录
main 实际环境中与 RAPTOR 运行链路相关的历史版本。`envs/raptor311.txt` 是当前
Python 3.11 实际运行文件：除为 RTX 5090 必须调整的 PyTorch/CUDA wheel 外，
应尽量与 main 版本一致。所有调整都要记录在本文档和最终 freeze 中。

这两个 txt 的 package pin 基本相同；差异主要是用途和 Python 版本注释。Python
版本不写在 requirements txt 里，而是在 uv venv 创建命令中指定：

- raptor-main.txt：从 main 实际使用的 adaptiverag 环境导出的 Python 3.8.20
  historical reference；
- raptor311.txt：Python 3.11 的实际运行环境；除 PyTorch 外复用 main 的直接依赖版本，
  PyTorch 使用 `2.12.0+cu130` 以支持 RTX 5090。

raptor-main.txt 不是 RAPTOR upstream requirements，也不是 adaptiverag 环境完整的
121-package freeze；它是从
/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python 的实际 pip freeze 中筛选出的
20 个 RAPTOR 运行链路相关包。当前 RAPTOR venv 另外解析出的传递依赖不作为 main
版本复现依据。

实际安装时必须保留 `--index-strategy unsafe-best-match`：requirements 同时使用
PyPI 和 PyTorch CUDA 13.0 index，而 uv 默认会在第一个命中 package 的 index 中
停止搜索，导致它在 PyTorch index 中找不到 `tqdm`、`numpy` 等普通 PyPI 包。这个
选项只改变多 index 的解析方式，不改变任何固定版本。

这里的 unsafe-best-match 表示让 uv 在所有配置的 index 中寻找满足约束的最佳版本，
而不是只使用第一个命中的 index。它的 unsafe 含义是多个 index 若提供同名 package，
理论上存在依赖混淆风险；本项目使用它是因为 torch==2.12.0+cu130 只需要从 PyTorch
CUDA index 获取，而普通依赖需要从 PyPI 获取。

运行 RAPTOR 前还应把运行时 cache 放到 `/raid5`：

```bash
export HF_HOME=/raid5/zhiyangli/model/huggingface-cache
export NUMBA_CACHE_DIR=/raid5/lhz/numba-cache
export TIKTOKEN_CACHE_DIR=/raid5/lhz/tiktoken-cache
```

`NUMBA_CACHE_DIR` 很重要。没有它时，`umap-learn==0.5.5` 在当前通过软链接访问的
venv 下会尝试在 `/home` 的 package 路径写 Numba cache，并报
`cannot cache function 'rdist': no locator available`；指定 `/raid5` 后 UMAP 可以
正常 import。Transformers/HuggingFace 模型 cache 也不要回落到用户 home。
RAPTOR import 还会初始化 `tiktoken` 的 `cl100k_base` 编码，因此首次运行需要把
`TIKTOKEN_CACHE_DIR` 指到 `/raid5`，避免下载 tokenizer 数据到用户 home。

Python 3.11 venv 初始安装解析了 48 个 package；随后仅替换 PyTorch 栈为
`torch==2.12.0+cu130` 及其 CUDA 13.0 依赖。`umap==0.5.5`、
`sentence-transformers==3.2.1` 和 `transformers==4.46.3` 保持不变。

旧的 `torch==1.13.1+cu117` 在 RTX 5090 上虽然能完成简单 embedding 推理，但
419 个 LOCOMO 文档中有 74 个 embedding 行变成全零，导致 RAPTOR 的 UMAP 聚类
收到 NaN 并失败。升级后 GPU embedding 数值正常，完整 tree 和真实 LLM smoke 均
成功；因此当前问题不是 RAPTOR 核心或 8007 接口，而是旧 PyTorch wheel 与 RTX 5090
的兼容性。

在 8007 不可用期间，使用 mock LLM 做了完整 GPU tree 隔离测试：真实 LOCOMO sample
的 419 个文档、GPU embedding、UMAP/GMM clustering 和 RAPTOR retrieval 均通过，
并成功完成一次回答；mock 摘要很短，tree 因自然停止条件构建到 2 层，这是测试替身
输出导致的预期行为。恢复 8007 后的真实 GPU smoke（1 个 LOCOMO sample、1 个 QA）
已完成：419 个原始文档构建出 250 个 tree nodes、5 层 tree；preselection 保持关闭；
summary 和最终回答请求均返回 HTTP 200。该次运行耗时约 203.5 秒，tree build 使用
37,561 prompt / 11,784 completion tokens，最终 QA 使用 970 / 29 tokens。预测本身
没有命中该题的日期答案，这属于当前 7B 模型/检索质量问题，不影响本次实现链路验证。
结果位于 `/tmp/raptor-locomo-smoke-gpu-final/`。

## 与 main 实际环境的版本核对

核对对象不是 upstream requirements.txt，而是 main 实际启动脚本所使用的：

    /raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python
    Python 3.8.20

对 RAPTOR 运行链路的直接包逐项读取两个环境的
importlib.metadata.version()。除为 RTX 5090 调整的 PyTorch/CUDA 栈外，其余关键
直接依赖保持一致：

    numpy==1.24.4
    scipy==1.10.1
    scikit-learn==1.3.2
    umap-learn==0.5.5
    tiktoken==0.7.0
    sentence-transformers==3.2.1
    torch==2.12.0+cu130  # operational venv; main historical env remains 1.13.1+cu117
    transformers==4.46.3
    openai==2.2.0
    tenacity==9.0.0
    PyYAML==6.0.3
    tqdm==4.67.3
    pandas==2.0.3
    numba==0.58.1
    llvmlite==0.41.1
    tokenizers==0.20.3
    safetensors==0.5.3
    joblib==1.4.2
    threadpoolctl==3.5.0

main 的完整环境共有约 121 个 package，而 RAPTOR 专用 venv 当前解析了 48 个
package。两者不是完整环境逐包复制：main 里还有与其它实验相关的包，RAPTOR
只固定和 RAPTOR import、tree construction、embedding、LLM 调用直接相关的版本；
其余传递依赖由 Python 3.11 下的 uv 解析。若以后需要完整 closure 级别的复现，
再基于本 venv 生成专用 lock/freeze，不把 main 的全部实验依赖混入 RAPTOR 环境。

```text
numpy==1.24.4
scipy==1.10.1
scikit-learn==1.3.2
umap-learn==0.5.5
tiktoken==0.7.0
sentence-transformers==3.2.1
torch==2.12.0+cu130
transformers==4.46.3
openai==2.2.0
tenacity==9.0.0
PyYAML==6.0.3
tqdm==4.67.3
pandas==2.0.3
numba==0.58.1
llvmlite==0.41.1
tokenizers==0.20.3
safetensors==0.5.3
joblib==1.4.2
threadpoolctl==3.5.0
```

main 的 adaptiverag 环境没有 `faiss`，因为 main runner 会在 import 失败时注入
faiss stub；当前 adapter 可以安装兼容的 `faiss-cpu`，但必须在 lock 和方法文档中
记录这与 main historical environment 的差异。安装完成后记录完整 `uv pip freeze`，
作为当前 RAPTOR 专用 lock/provenance。

安装后需要验证：

```bash
HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
NUMBA_CACHE_DIR=/raid5/lhz/numba-cache \
  .venv-raptor/bin/python -c "import tiktoken, umap, sklearn, scipy; import torch; import transformers; print(torch.__version__, torch.cuda.is_available())"
```

正式运行仍需要当前框架使用的本地 vLLM OpenAI-compatible endpoint，以及配置中的
SentenceTransformer embedding model。RAPTOR 的 summary 和最终 answer 共用当前
框架注入的 answer LLM 后端，不额外启动一套 OpenAI 云端服务。

## 已新增的框架文件

```text
third_party/raptor/
patches/third_party/raptor-reduction-dimension-2.patch
src/ragbench/methods/structure/raptor.py
configs/methods/raptor.yaml
configs/experiments/raptor_locomo.yaml
configs/experiments/raptor_longmemeval.yaml
scripts/run_raptor_memory.py
scripts/run_raptor_locomo.py
scripts/run_raptor_longmemeval.py
tests/unit/test_methods/test_raptor.py
```

`structure/__init__.py` 增加 `RAPTOR` 和 `RAPTORConfig` 导出。

adapter 只在第一次 `prepare_sample()` 时把 `third_party/raptor` 加入 import path，
并将当前框架的 `LLMClient`、SentenceTransformer retriever 封装成 RAPTOR 原生的
QA、summary 和 embedding model。RAPTOR 的 tree construction、clustering、tree
retrieval 和 `answer_question()` 调用仍由 submodule 执行。`answer_max_tokens` 只
控制最终 QA，`retrieval_max_tokens` 传给 RAPTOR 的 context budget；LOCOMO 默认不
启用 `preselect_top_docs`。

运行示例：

```bash
HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
NUMBA_CACHE_DIR=/raid5/lhz/numba-cache \
TIKTOKEN_CACHE_DIR=/raid5/lhz/tiktoken-cache \
  .venv-raptor/bin/python scripts/run_raptor_locomo.py \
  --config configs/experiments/raptor_locomo.yaml

HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
NUMBA_CACHE_DIR=/raid5/lhz/numba-cache \
TIKTOKEN_CACHE_DIR=/raid5/lhz/tiktoken-cache \
  .venv-raptor/bin/python scripts/run_raptor_longmemeval.py \
  --config configs/experiments/raptor_longmemeval.yaml
```

正式实验使用独立的 RAPTOR venv，并将运行时缓存显式放到 `/raid5`，避免默认
落到用户 home。当前正式启动命令如下；两个实验可以在 `exp` tmux session 的
独立 window 中并行运行：

```bash
# LOCOMO / 8005
tmux new-window -t exp -n raptor-locomo-8005
tmux send-keys -t exp:raptor-locomo-8005 \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   export HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
          NUMBA_CACHE_DIR=/raid5/lhz/numba-cache \
          TIKTOKEN_CACHE_DIR=/raid5/lhz/tiktoken-cache \
          CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. && \
   .venv-raptor/bin/python scripts/run_raptor_locomo.py \
     --config configs/experiments/raptor_locomo.yaml \
     --llm-base-url http://localhost:8005/v1 --device cuda:0 \
     --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
     --run-id raptor__locomo__qwen25-7b__llm8005__full' C-m

# LongMemEval / 8007
tmux new-window -t exp -n raptor-lme-8007
tmux send-keys -t exp:raptor-lme-8007 \
  'cd /home/lhz/code/LLM-KnowledgeArena && \
   export HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
          NUMBA_CACHE_DIR=/raid5/lhz/numba-cache \
          TIKTOKEN_CACHE_DIR=/raid5/lhz/tiktoken-cache \
          CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. && \
   .venv-raptor/bin/python scripts/run_raptor_longmemeval.py \
     --config configs/experiments/raptor_longmemeval.yaml \
     --llm-base-url http://localhost:8007/v1 --device cuda:0 \
     --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
     --run-id raptor__longmemeval__qwen25-7b__llm8007__full' C-m
```

如果只在当前 shell 中执行而不设置这些变量，HuggingFace 默认会使用
`~/.cache/huggingface`（通常即 `/home/...`），Numba 会尝试在 Python package
附近或用户缓存目录写编译缓存，tiktoken 也会使用其默认缓存位置。对于本项目，
`NUMBA_CACHE_DIR` 是 RAPTOR/UMAP 最关键的额外设置；`HF_HOME` 和
`TIKTOKEN_CACHE_DIR` 主要用于避免 home 空间和缓存位置不一致。其它实验不一定
需要显式设置它们，是因为它们通常不导入 UMAP/Numba，或者复用了已经准备好的
共享环境和缓存。

两个 memory runner 遵循现有 RAT/Naive RAG runner 风格，使用
`run_memory_benchmark()`，不复用 main 面向 HotpotQA/TriviaQA 的单问题 runner。

## Trace、provenance 和统计

每次 `answer()` 的 `Trace` 应记录：

- 最终 QA prompt 和 raw completion；
- prompt/completion token usage；
- 选中的 RAPTOR node 和 layer information；
- tree 配置和 preselection 状态；
- sample/context 文档数量；
- RAPTOR retrieval context。

RAPTOR 的 summary node 原生只保存 node index 和 children，不直接保存当前框架
的 `Document.doc_id`。adapter 需要通过 leaf node 的 children 关系尽可能映射回原始
`context_docs`，并在 trace metadata 中记录这种映射。若 summary 无法精确映射，
必须区分 RAPTOR node id 和原始 source doc id，不能伪装成精确 turn-level provenance。

tree 构建发生在 `prepare_sample()`，最终回答发生在 `answer()`。正式实现时需要
单独记录 tree build latency/token usage，避免 LOCOMO 多 QA 重复计算 tree 构建成本。

## 验证顺序

1. 使用 mock embedding/LLM 验证 tree 构建和 QA adapter 接口；
2. 验证一个 LOCOMO sample 的多个 QA 只调用一次 tree construction；
3. 验证 LongMemEval sample 的 tree 与下一个 sample 隔离；
4. 验证 `answer_max_tokens` 和 `retrieval_max_tokens` 没有混用；
5. 跑 LOCOMO、LongMemEval 各一个小样本，确认 predictions/traces/metrics 格式；
6. 再进行正式 7B/14B 实验。

## Llama 3 70B-Instruct LOCOMO（正式运行）

本次 MAB 多 query 经验同样适用：不启用 query-dependent preselect，避免用单一问题过滤 conversation 的 tree 输入。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-raptor/bin/python scripts/run_raptor_locomo.py --config configs/experiments/raptor_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

多 query context 不启用 query-dependent preselect。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-raptor/bin/python scripts/run_raptor_longmemeval.py --config configs/experiments/raptor_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`raptor__locomo__meta-llama-3-70b-instruct__seed42__top10__20260801-0123`；MAB-LME RID：`raptor__mab_lme__meta-llama-3-70b-instruct__seed42__top10__20260801-2204`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

answer LLM 为 Qwen2.5-14B-Instruct @ `8007`；本地 embedding 固定 GPU 0；LoCoMo 仅 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-raptor/bin/python scripts/run_raptor_longmemeval.py --config configs/experiments/raptor_mab_lme_14b.yaml --device cuda:0
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-raptor/bin/python scripts/run_raptor_locomo.py --config configs/experiments/raptor_locomo_14b.yaml --device cuda:0
```

正式 RID：MAB-LME `raptor__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-0944`；LoCoMo `raptor__locomo__qwen2.5-14b-instruct__seed42__top10__20260813-1929`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/raptor__mab_lme__qwen2.5-14b-instruct__seed42__top10__20260813-0944.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/raptor__locomo__qwen2.5-14b-instruct__seed42__top10__20260813-1929.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
