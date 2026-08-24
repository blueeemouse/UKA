# Microsoft GraphRAG

## MAB LME（7B 正式运行）

```bash
PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_memory.py \
  --config configs/experiments/graphrag_ms_mab_lme.yaml
```

端口：LLM `8004`，专用 embedding `7998`。每个 MAB conversation 建立一个 sample-local GraphRAG index，
之后复用该 index 回答该 conversation 的全部 query。

### MAB LME 评测

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
RID=graphrag_ms__mab_lme__qwen2.5-7b-instruct__seed42__20260729-0856
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "$R/predictions/$RID.jsonl" \
  --simplify \
  --simplify-base-url http://localhost:8006/v1
```

## 当前状态

本文档记录将 main worktree 中的 Microsoft GraphRAG 实现迁移到当前 memory
benchmark 框架的环境、运行口径和实施计划。

当前已完成第一版 adapter、运行脚本、实验配置和单元级 smoke 测试；尚未连接实际
LLM/embedding 服务跑完整 benchmark。

main 的实际 GraphRAG 实验 profile 为：

~~~
index-method: fast
skip-community-reports: true
query-method: hybrid
sync_ms_input: false for the current migration
~~~

main 代码仍然支持 local、global、basic 和 hybrid，但现有正式运行脚本和结果主要使用
fast + skip-community-reports + hybrid。第一版迁移沿用该 profile。

## Reference 来源

main worktree 的主要入口：

~~~
/home/lhz/code/LLM-KnowledgeArena-main/scripts/run_graphrag_eval.py
~~~

main 的 GraphRAG 环境来自外部 conda 环境：

~~~
/raid5/zhiyangli/anaconda3/envs/graphrag
~~~

当前项目不修改该外部环境。其只读 pip freeze 已导出到：

~~~
envs/graphrag-main-freeze.txt
~~~

本项目自己的 GraphRAG venv 为：

~~~
/home/lhz/code/LLM-KnowledgeArena/.venv-graphrag
~~~

## 环境创建完整命令

以下命令是在当前项目中实际执行并验证通过的完整流程。

### 1. 进入当前项目

~~~
cd /home/lhz/code/LLM-KnowledgeArena
~~~

### 2. 查看 main 环境依赖

这条命令只读取外部环境，不修改它：

~~~
/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python \
  -m pip freeze
~~~

导出的结果保存为：

~~~
envs/graphrag-main-freeze.txt
~~~

main 环境关键版本：

~~~
Python 3.11.0
graphrag 3.1.0
graphrag-cache 3.1.0
graphrag-chunking 3.1.0
graphrag-common 3.1.0
graphrag-input 3.1.0
graphrag-llm 3.1.0
graphrag-storage 3.1.0
graphrag-vectors 3.1.0
litellm 1.86.2
lancedb 0.24.3
pyarrow 22.0.0
pandas 2.3.3
numpy 2.4.6
openai 2.40.0
tiktoken 0.13.0
~~~

### 3. 创建项目自己的 Python 3.11 venv

系统默认 Python 版本过新，因此显式指定 Python 3.11。UV_CACHE_DIR 放到 /tmp
是为了避免 uv 写入不可写的用户缓存目录。

~~~
UV_CACHE_DIR=/tmp/codex-uv-cache-graphrag \
  uv venv .venv-graphrag --python 3.11
~~~

### 4. 安装 main 的冻结依赖

~~~
UV_CACHE_DIR=/tmp/codex-uv-cache-graphrag \
  uv pip install \
  --python .venv-graphrag/bin/python \
  -r envs/graphrag-main-freeze.txt
~~~

如果包源访问受限，需要在允许访问 PyPI 的环境中执行同一条命令。不要对外部
/raid5/.../envs/graphrag 执行安装、升级或降级。

### 5. 验证环境

~~~
UV_CACHE_DIR=/tmp/codex-uv-cache-graphrag \
  uv pip check --python .venv-graphrag/bin/python

.venv-graphrag/bin/python - <<'PY'
import sys
import importlib.metadata as metadata
import graphrag
import litellm
import lancedb

print("python:", sys.version.split()[0])
print("executable:", sys.executable)
print("graphrag module:", graphrag.__file__)
for name in ("graphrag", "litellm", "lancedb", "pyarrow", "pandas", "numpy", "openai"):
    print(f"{name}: {metadata.version(name)}")
PY

.venv-graphrag/bin/graphrag --help
~~~

当前验证结果为：129 个包依赖一致，GraphRAG、LiteLLM、LanceDB 可以导入，
graphrag CLI 的 index 和 query 命令可用。

## Workspace 和 index 生命周期

GraphRAG index 按 sample 隔离，不把不同 conversation 合并到一个 index。建议的
目录结构为：

~~~
/raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag-workspaces/
  {dataset}/
    {run_id}/
      run_manifest.json
      samples/
        {safe_sample_id}/
          input/
          output/
          output/lancedb/
          cache/
          logs/
          prompts/
          settings.yaml
          manifest.json
~~~

run_memory_benchmark 每个 Sample 调用一次 prepare_sample，因此方法内部应当：

~~~
prepare_sample(sample)
  -> 根据 dataset/run_id/sample_id 定位 workspace
  -> 检查 manifest 和配置 fingerprint
  -> 已存在且匹配时复用 index
  -> 否则写 input 并运行 graphrag index

answer(query)
  -> 只使用当前 sample 的 workspace
  -> 运行 main 的 hybrid query
~~~

LOCOMO 一个 sample 下的多个 QA 复用同一个 index。LongMemEval 通常一个 sample
只有一个 QA，因此多数情况下会是一问一 index，但仍然保留 index 以支持断点恢复和
结果审计。

main worktree 当前已经存在 HotpotQA/TriviaQA 的历史 workspace，但它们不直接作为
LOCOMO/LongMemEval 的 index 使用。当前分支默认使用
/raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag-workspaces 根目录，并通过 dataset、
run_id 和 sample_id 避免覆盖历史内容。

sync_ms_input 只会把 input 复制到外部 MS-GraphRAG/input，不是 GraphRAG 算法的一部分。
由于该路径是共享目录，当前 sample-local 迁移默认关闭，不调用该同步函数。

## 参数口径

GraphRAG 核心 settings 和 workflow 尽量沿用 main。只有最终回答的外层参数对齐当前
框架：

~~~
answer_max_tokens -> 当前框架配置，默认 128
temperature       -> 当前框架配置，默认 0.0
~~~

其它 GraphRAG 内部参数继续参考 main，包括：

~~~
chunk_size / chunk_overlap
extract_graph.max_gleanings
summarize_descriptions.max_length
community_reports.max_length
community_reports.max_input_length
entity_types
prune_graph
cluster_graph
LanceDB vector store
GraphRAG prompts
~~~

第一版默认使用 main 的 fast、关闭 community reports、hybrid 查询 profile。

## Trace 旁路信息

Trace 补充只用于观测和离线评估，不改变 GraphRAG 的 index、query、prompt 或 LLM
调用流程。

当前 Trace 记录 workspace、index 是否复用、index fingerprint、索引耗时、选中的
source document、graph entity/relationship id、来源分组、最终回答 token usage 以及
answer_max_tokens/temperature。这些字段都在现有 Trace 的 extra/retrieved_docs 旁路
中，不会改变方法核心流程。

## 当前实现入口

~~~
src/ragbench/methods/structure/graphrag_ms.py
configs/methods/graphrag_ms.yaml
scripts/run_graphrag_ms_memory.py
scripts/run_graphrag_ms_locomo.py
scripts/run_graphrag_ms_longmemeval.py
~~~

例如先用一个 sample、一个问题做服务连通性和索引 smoke：

~~~
.venv-graphrag/bin/python scripts/run_graphrag_ms_memory.py \
  --config configs/experiments/graphrag_ms_locomo.yaml \
  --n-samples 1 --max-questions 1
~~~

实际索引构建仍依赖 main 中相同的 LiteLLM/OpenAI chat endpoint 和 embedding
endpoint。当前机器已有本地 all-MiniLM 服务在
http://localhost:7999/v1；方法配置默认使用它，若切换到 main 的 8003 服务可通过
--embed-base-url 覆盖。上述命令会把索引写到配置指定的 workspace，不会调用 main 的
sync_ms_input，也不会覆盖外部共享 MS-GraphRAG workspace。

LongMemEval 全量运行命令：

~~~
cd /home/lhz/code/LLM-KnowledgeArena
PYTHONUNBUFFERED=1 .venv-graphrag/bin/python \
  scripts/run_graphrag_ms_memory.py \
  --config configs/experiments/graphrag_ms_longmemeval.yaml \
  --llm-base-url http://localhost:8005/v1 \
  --embed-base-url http://localhost:7999/v1 \
  --run-id graphrag_ms__longmemeval__qwen25-7b__llm8005__full \
  --workspace-root /raid5/zhiyangli/LLM-KnowledgeArena-Results/graphrag-workspaces \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --index-timeout 600
~~~

计划在 Trace.extra 中记录：

~~~
workspace
sample_id
index_method
query_method
skip_community_reports
index_latency_ms
query_latency_ms
text_unit_count
entity_count
relationship_count
community_count
~~~

如果能够从 text units 反查原始 turn/session 来源，再增加：

~~~
text_unit_source_id_groups
entity_source_id_groups
relationship_source_id_groups
community_source_id_groups
~~~

这些字段用于后续分别计算不同 GraphRAG 结果粒度的 retrieval recall，不参与最终
answer prompt。

## 下一步实施顺序

### 第一步：实现 workspace/index 管理器

先从 main 的 workspace 准备逻辑中抽出 adapter 内部组件，负责：

~~~
sample -> input
sample -> settings.yaml
sample -> manifest.json
sample -> sample-local workspace
workspace -> fast index
~~~

这一步先不接完整 benchmark runner，先用一个 LOCOMO sample 验证 index 能生成。

### 第二步：接入 hybrid query

新增 MicrosoftGraphRAG RAGMethod，保留 main 的 hybrid context 选择和 prompt，
只把最终回答接到当前框架的 answer_llm，使用 answer_max_tokens 和 temperature。

### 第三步：补 Trace 和 resume

完成：

~~~
retrieved_docs
prompt
raw_completion
token_usage
index/query/answer latency
workspace manifest
~~~

并验证 index 已存在时不会重复构建。

### 第四步：接入配置和运行脚本

新增：

~~~
configs/methods/graphrag_ms.yaml
configs/experiments/graphrag_ms_locomo.yaml
configs/experiments/graphrag_ms_longmemeval.yaml
scripts/run_graphrag_ms_locomo.py
scripts/run_graphrag_ms_longmemeval.py
~~~

运行入口使用 run_memory_benchmark，不复用 main 的普通 QA runner。

### 第五步：逐级 smoke

验证顺序：

~~~
1 sample：能建 index、能回答 1 个 QA
5 samples：检查 sample 隔离和 workspace 复用
完整 LOCOMO：检查多 QA 复用同一 index
LongMemEval sample：检查一问一 index 的耗时和失败恢复
~~~

native local/global/basic 查询先不作为第一版默认入口；等 hybrid adapter 稳定后，
再评估是否需要补齐它们的原生 Trace 和 token usage 采集。

## Llama 3 70B-Instruct LOCOMO（正式运行）

使用已启动的 embedding API `7999`；不在本进程加载本地 embedding 模型。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_memory.py --config configs/experiments/graphrag_ms_locomo_llama3_70b_instruct.yaml
```

## Llama 3 70B-Instruct MAB LME（正式运行）

使用共享 embedding API `7999`；`run_graphrag_ms_longmemeval.py` 是同一通用 runner 的 MAB 入口。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_longmemeval.py --config configs/experiments/graphrag_ms_mab_lme_llama3_70b_instruct.yaml
```
## Llama 3 70B-Instruct 结果评估

对任一 70B LOCOMO 或 MAB-LME run，填写实际的 `RID` 与 `BENCHMARK`（`locomo` 或 `mab_lme`）后运行：

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; RID=<run_id>; BENCHMARK=<locomo|mab_lme>; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh --benchmark "$BENCHMARK" --predictions "$R/predictions/$RID.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```

### 2026-08-10：已选 70B run 的 simplified 重评估

LoCoMo（C1--C4）RID：`graphrag_ms__locomo__meta-llama-3-70b-instruct__seed42__20260801-0457`；MAB-LME RID：`graphrag_ms__mab_lme__meta-llama-3-70b-instruct__seed42__20260802-1924`。用 8009 Qwen2.5-7B-Instruct 的 `--simplify` 重新评估；仅 LoCoMo 加 `--categories 1,2,3,4`。

## 2026-08-14：Qwen2.5-14B 刷新（MAB-LME + LoCoMo）

answer LLM 为 Qwen2.5-14B-Instruct @ `8007`；独立 embedding API 为 `7996`（GPU 0）；LoCoMo 仅 C1--C4。

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_longmemeval.py --config configs/experiments/graphrag_ms_mab_lme_14b.yaml
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 .venv-graphrag/bin/python scripts/run_graphrag_ms_locomo.py --config configs/experiments/graphrag_ms_locomo_14b.yaml
```

正式 RID：MAB-LME `graphrag_ms__mab_lme__qwen2.5-14b-instruct__seed42__20260814-0631`；LoCoMo `graphrag_ms__locomo__qwen2.5-14b-instruct__seed42__20260814-0655`。

```bash
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions "$R/predictions/graphrag_ms__mab_lme__qwen2.5-14b-instruct__seed42__20260814-0631.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results; TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 bash scripts/eval_memory_predictions.sh --benchmark locomo --predictions "$R/predictions/graphrag_ms__locomo__qwen2.5-14b-instruct__seed42__20260814-0655.jsonl" --output-dir "$R" --simplify --simplify-base-url http://localhost:8009/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
