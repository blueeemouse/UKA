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

如果下载包时网络超时，可以临时加长 uv 的 HTTP timeout 后重试：

```bash
UV_HTTP_TIMEOUT=600 uv pip install --python .venv-local-llm/bin/python -e ".[dev,local-llm]"
```

需要时激活环境：

```bash
source .venv-local-llm/bin/activate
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
