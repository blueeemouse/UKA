# 环境搭建说明

本项目使用 `uv` 创建和管理 Python 虚拟环境。实际的虚拟环境目录放在项目根目录下，例如 `.venv`、`.venv-agent`；`envs/` 目录只用于记录可复现的环境搭建命令，以及后续可能生成的 lock 文件。

## Python 版本

默认使用 Python 3.11。只有当某些方法的特殊依赖明确要求时，才单独使用 Python 3.10。

暂时避免使用 Python 3.13+，因为当前 ML/RAG 相关生态对过新 Python 版本的支持不一定稳定。

## 基础开发环境

用于框架开发、测试、基础 RAG 方法和 notebook。

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
```

交互式开发时激活环境：

```bash
source .venv/bin/activate
```

## 图方法环境

用于图相关方法，以及 NetworkX、igraph、Neo4j client 等依赖。

```bash
uv venv .venv-graph --python 3.11
uv pip install --python .venv-graph/bin/python -e ".[dev,graph]"
```

需要时激活环境：

```bash
source .venv-graph/bin/activate
```

## Agent 环境

用于基于 LangChain、LangGraph、LlamaIndex 的 agentic 方法。

```bash
uv venv .venv-agent --python 3.11
uv pip install --python .venv-agent/bin/python -e ".[dev,agent]"
```

需要时激活环境：

```bash
source .venv-agent/bin/activate
```

## 本地 LLM 环境

用于本地模型服务或推理相关依赖，例如 vLLM 和 Transformers。这个环境需要单独隔离，因为这些包经常会约束 CUDA、PyTorch 和 Python 版本。

当前可用的本地 LLM 版本记录：

```text
vllm 0.13.0
flashinfer-cubin 0.5.3
```

默认先使用 Python 3.11：

```bash
uv venv .venv-local-llm --python 3.11
uv pip install --python .venv-local-llm/bin/python -e ".[dev,local-llm]"
```

如果 vLLM 或其它本地推理包出现兼容性问题，则删除并用 Python 3.10 重建：

```bash
rm -rf .venv-local-llm
uv venv .venv-local-llm --python 3.10
uv pip install --python .venv-local-llm/bin/python -e ".[dev,local-llm]"
```

如果 vLLM / flashinfer-cubin 需要按当前机器状态重新对齐版本，可先在 `.venv-local-llm` 里升级或降级到可启动组合，再重装本项目依赖。

本次可启动组合已记录为：`vllm==0.13.0`、`flashinfer-cubin==0.5.3`。

如果下载包时网络超时，可以临时加长 uv 的 HTTP timeout 后重试：

```bash
UV_HTTP_TIMEOUT=600 uv pip install --python .venv-local-llm/bin/python -e ".[dev,local-llm]"
```

需要时激活环境：

```bash
source .venv-local-llm/bin/activate
```

## Memory benchmark 与 Mem0 环境

用于 LOCOMO / LongMemEval 这类 memory benchmark，以及第一阶段计划接入的 Mem0 方法。

框架代码仍通过本项目安装，Mem0 源码按项目 README 的第三方方法约定放到 `third_party/mem0` 作为 git submodule。这样可以锁定具体 commit；如果后续需要修改 Mem0 源码，也可以切到 fork 或维护自己的 submodule commit。

第一阶段参考 `/home/lhz/code/Memory-in-the-LLM-Era/code/Method/mem0/main.py`：它使用 `mem0.Memory.from_config`、FAISS vector store 和可选 Neo4j graph store，没有使用 `mem0ai[nlp]` / spaCy / BM25 hybrid 能力。因此先安装基础 Mem0 源码环境，不启用 `[nlp]` extra。

```bash
git submodule update --init --recursive third_party/mem0
uv venv .venv-mem0 --python 3.11
uv pip install --python .venv-mem0/bin/python -e "third_party/mem0" -e .
```

上面的环境只用于运行方法和生成 predictions/traces/runtime metrics，不安装完整评估依赖。这样可以避免不同 memory 方法环境和评估环境混在一起。

如果后续要复现 Mem0 官方 README 中提到的 enhanced hybrid search、BM25 keyword matching 或 entity extraction，再单独安装 NLP extra 和 spaCy 模型：

```bash
uv pip install --python .venv-mem0/bin/python -e "third_party/mem0[nlp]"
.venv-mem0/bin/python -m spacy download en_core_web_sm
```

## 公共评估环境

用于读取 predictions/traces 并计算 memory benchmark 指标，例如 lexical F1、ROUGE、METEOR、semantic similarity、BERTScore、category/overall/sample 汇总。LLM judge 和这些 NLP metrics 分开运行，避免把确定性/模型编码器指标与需要 LLM API 调用的评审指标混在同一个步骤里。

`Memory-in-the-LLM-Era/code/eval.py` 和独立 `MemOS/evaluation/scripts/{locomo,longmemeval}` 的 semantic 评测都使用 `Qwen/Qwen3-Embedding-0.6B` 做 sentence embedding cosine similarity，并使用 BERTScore 的 `bert_f1`。本项目默认使用本地路径 `/raid5/zhiyangli/model/Qwen3-Embedding-0.6B`；运行正式评估前需要先把该 SentenceTransformer 兼容模型下载到这个目录。

```bash
uv venv .venv-eval --python 3.11
uv pip install --python .venv-eval/bin/python -e ".[memory-eval]"
```

## 模型下载环境

下载 Hugging Face 模型不直接依赖评估环境；可以单独创建轻量环境，只安装下载工具。模型文件统一放 `/raid5/zhiyangli/model`，HF cache 也放到该目录下，避免写入用户 home cache。

```bash
uv venv .venv-model-download --python 3.11
uv pip install --python .venv-model-download/bin/python "huggingface_hub[cli]" transformers sentence-transformers
mkdir -p /raid5/zhiyangli/model/huggingface-cache
export HF_HOME=/raid5/zhiyangli/model/huggingface-cache
export HF_HUB_CACHE=/raid5/zhiyangli/model/huggingface-cache/hub
export TRANSFORMERS_CACHE=/raid5/zhiyangli/model/huggingface-cache/transformers
```

下载 Qwen3 embedding 评测模型：

```bash
HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
HF_HUB_CACHE=/raid5/zhiyangli/model/huggingface-cache/hub \
TRANSFORMERS_CACHE=/raid5/zhiyangli/model/huggingface-cache/transformers \
  .venv-model-download/bin/hf download Qwen/Qwen3-Embedding-0.6B \
  --local-dir /raid5/zhiyangli/model/Qwen3-Embedding-0.6B
```

BERTScore 会通过 Transformers 加载英文默认模型。不要在评测代码里改 `bert_score(..., lang="en", rescale_with_baseline=True)` 的默认模型选择；只通过 cache 环境变量控制模型落盘位置：

```bash
HF_HOME=/raid5/zhiyangli/model/huggingface-cache \
HF_HUB_CACHE=/raid5/zhiyangli/model/huggingface-cache/hub \
TRANSFORMERS_CACHE=/raid5/zhiyangli/model/huggingface-cache/transformers \
  .venv-model-download/bin/python - <<'PY'
from transformers import AutoModel, AutoTokenizer
AutoTokenizer.from_pretrained("roberta-large")
AutoModel.from_pretrained("roberta-large")
PY
```

Memory benchmark 的 lexical metrics 使用 NLTK tokenizer。NLTK 的 `punkt`、`punkt_tab`、`wordnet` 是运行评估时需要的 tokenizer / lexical resources，不是项目源码，也不提交 Git。统一放到 `/raid5` 的实验结果资源目录：

```bash
mkdir -p /raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data
NLTK_DATA=/raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data \
  .venv-eval/bin/python -m nltk.downloader \
  -d /raid5/zhiyangli/LLM-KnowledgeArena-Results/resources/nltk_data \
  punkt punkt_tab wordnet
```

Memory benchmark 的运行和评估命令记录在 `docs/benchmark_notes/memory_benchmarks_plan.md`。`envs/README.md` 只记录环境、资源和模型准备方式。

需要时激活环境：

```bash
source .venv-eval/bin/activate
```

## 方法专用环境

部分方法预计需要单独环境，因为它们的依赖较重，或者与基础环境存在版本冲突。目前这些环境在仓库中还没有完整定义，建议等对应方法真正实现或接入时再创建。

规划中的例子：

```text
.venv-search-r1   # Search-R1 / veRL / 训练相关重依赖
.venv-graphrag    # Microsoft GraphRAG 及其锁定依赖栈
.venv-letta       # MemGPT / Letta 及数据库 client 依赖
```

## 可选 Lock 文件

当前依赖定义的来源是 `pyproject.toml`。现在仍处于环境准备和实验规划阶段，依赖后续可能继续调整，因此暂时不强制生成 lock 文件。

当某个环境真正用于实验报数、论文结果或长期复现时，再生成对应 lock 文件更有意义。lock 文件用于记录一次解析后的精确包版本，而不是像 `pyproject.toml` 那样只记录版本范围。

后续可用命令示例：

```bash
uv pip compile pyproject.toml --extra dev -o envs/base.lock
uv pip compile pyproject.toml --extra dev --extra graph -o envs/graph.lock
uv pip compile pyproject.toml --extra dev --extra agent -o envs/agent.lock
uv pip compile pyproject.toml --extra dev --extra local-llm -o envs/local-llm.lock
```

后续从 lock 文件重建环境：

```bash
uv venv .venv-agent --python 3.11
uv pip sync --python .venv-agent/bin/python envs/agent.lock
```
