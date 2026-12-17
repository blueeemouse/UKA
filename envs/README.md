# 环境搭建说明

本项目使用 `uv` 在仓库根目录创建和管理按方法隔离的 Python 虚拟环境（`.venv*`），依赖兼容的方法共用同一个环境。`envs/` 目录保存从实际产出论文结果的历史环境中导出的可移植版本锁定文件（已移除本机绝对路径）。

环境依赖按原实验分支划分：
- **Memory 方法（17 个）与 3 个 training-based agentic RAG（`reasonrag`、`stepsearch`、`search_r1`）**：对齐原 `memory-benchmarks-schema` 分支的实际运行环境。
- **其余 RAG 方法（12 个）**：对齐原 `main` 分支的实际运行环境。

运行入口、机器配置与评估协议分别见 [`docs/unified_runner.md`](../docs/unified_runner.md)、[`docs/portability_and_services.md`](../docs/portability_and_services.md) 和 [`docs/evaluation.md`](../docs/evaluation.md)。整理过程中发现的环境不确定项与待确认问题记录在 [`docs/repository_cleanup_questions.md`](../docs/repository_cleanup_questions.md)。

---

## 1. 方法与虚拟环境总览

下表覆盖 `python run.py --list` 注册的全部 **32** 个方法：

| 虚拟环境 | Python | 锁定文件 | 对应方法 | 来源分支 | 第三方源码 / 关键外部服务 |
|---|---|---|---|---|---|
| `.venv` | 3.11 | [`base-freeze.txt`](base-freeze.txt) | `reasonrag`, `stepsearch`, `search_r1`, `memory_r2`（及 `run.py` 调度、LLM-as-a-Judge） | `memory-benchmarks-schema` | 各自微调 checkpoint 需通过 `.venv-local-llm` 的 vLLM 服务暴露 |
| `.venv-mem0` | 3.11 | [`mem0-docqa-freeze.txt`](mem0-docqa-freeze.txt) | `mem0`, `memorybank`, `ssr`, `rsr`, `rsr_truncate`, `memoryos` | `memory-benchmarks-schema` | `third_party/mem0`（submodule）；`rsr` 需本地 `bge-reranker-v2-m3` |
| `.venv-mem0_g` | 3.11 | [`mem0-g-docqa-freeze.txt`](mem0-g-docqa-freeze.txt) | `mem0_g` | `memory-benchmarks-schema` | `third_party/mem0-g`（submodule）、Neo4j、支持 tool calling 的 LLM 服务 |
| `.venv-amem` | 3.11 | [`amem-docqa-freeze.txt`](amem-docqa-freeze.txt) | `amem`, `magma`, `memochat`, `tcr`, `tcr_amem_prompt`, `tcr_no_link`, `tcr_no_link_per_query` | `memory-benchmarks-schema` | `third_party/a-mem`、`third_party/magma`（submodule）；PyTorch 为 CPU 版 |
| `.venv-letta` | 3.11 | [`letta-freeze.txt`](letta-freeze.txt) | `memgpt` | `memory-benchmarks-schema` | `third_party/letta`（submodule）、PostgreSQL+pgvector、Letta REST server、OpenAI-compatible embedding 服务、支持 tool calling 的 LLM 服务 |
| `.venv-zep` | 3.12 | [`zep-freeze.txt`](zep-freeze.txt) | `zep` | `memory-benchmarks-schema` | `third_party/graphiti`（submodule）、Neo4j、OpenAI-compatible embedding 服务 |
| `.venv-raptor` | 3.11 | [`raptor-main-freeze.txt`](raptor-main-freeze.txt) | `naive_rag`, `rerank_rag`, `subquery_rag`, `adaptive_rag`, `rat`, `raptor` | `main`（conda `raptor`） | `third_party/raptor`（已随仓库提交）；`rerank_rag` 需本地 `bge-reranker-v2-m3` |
| `.venv-graphrag` | 3.11 | [`graphrag-main-freeze.txt`](graphrag-main-freeze.txt) | `graphrag` | `main`（conda `graphrag`） | OpenAI-compatible embedding 服务 |
| `.venv-drag` | 3.12 | [`drag-requirements.txt`](drag-requirements.txt) | `drag` | `main`（`.venv-drag`） | `third_party/Debate-Augmented-RAG`（已随仓库提交）、DRAG E5 服务（`intfloat/e5-base-v2`） |
| `.venv-instructrag` | 3.12 | [`instructrag-requirements.txt`](instructrag-requirements.txt) | `instructrag`, `ir_pr`, `ir_fr`, `efs` | `main`（`.venv-arm`） | `third_party/InstructRAG`（含 2Wiki `demos.json`） |

辅助环境（推理服务、评估、下载）：

| 虚拟环境 | Python | 锁定文件 | 用途 |
|---|---|---|---|
| `.venv-local-llm` | 3.11 | [`local-llm-freeze.txt`](local-llm-freeze.txt) | 标准 vLLM 推理服务（Qwen2.5-7B/14B/32B/72B、Llama-3-70B、ReasonRAG、StepSearch、Search-R1、Memory-R2） |
| `.venv-qwen35-vllm` | 3.11 | [`qwen35-vllm-nightly.txt`](qwen35-vllm-nightly.txt) | Qwen3.5 专用 vLLM nightly 推理服务（如 `Qwen3.5-27B`） |
| `.venv-eval` | 3.11 | [`eval-freeze.txt`](eval-freeze.txt) | 公共 NLP 与语义评估（EM/F1、ROUGE、METEOR、BERTScore、`Qwen3-Embedding-0.6B`） |
| `.venv-model-download` | 3.11 | 见第 6 节 | 可选轻量 Hugging Face 模型下载工具环境 |

---

## 2. 准备工作

在创建具体方法环境前，如需运行依赖 Git submodule 的 memory 方法（`mem0`、`mem0_g`、`amem`、`magma`、`memgpt`、`zep`），先初始化对应子模块：

```bash
git submodule update --init --recursive
```

如遇网络下载超时，可临时设置 `UV_HTTP_TIMEOUT=600`。建议将 `UV_CACHE_DIR`、`HF_HOME` 等缓存目录指向大容量数据盘。

---

## 3. 基础与推理/评估环境

### 3.1 基础运行环境（`.venv`）

用于 `reasonrag`、`stepsearch`、`search_r1`、`memory_r2` 的 benchmark runner，以及 `run.py` 调度、测试和 LLM-as-a-Judge 评测。

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r envs/base-freeze.txt
uv pip install --python .venv/bin/python --no-deps -e .
```

- `reasonrag`、`stepsearch`、`search_r1`、`memory_r2` 均采用“推理服务 + runner 分离”模式：runner 仅需 `.venv`（含 `transformers` 与 `pyarrow` 用于 tokenizer 计数和 parquet 读取），模型权重通过 `.venv-local-llm` 的 vLLM 服务提供，不需要单独的训练环境（如 veRL）。
- 其中 `memory_r2` 需要同时启动两个 vLLM 端点（memory manager 模型与 answer 模型）。

### 3.2 标准 vLLM 推理环境（`.venv-local-llm`）

用于部署 Qwen2.5 系列、Llama-3-70B 以及 ReasonRAG / StepSearch / Search-R1 / Memory-R2 的微调 checkpoint（关键版本：`vllm==0.13.0`、`transformers==4.57.6`、`torch==2.9.0`、`flashinfer-cubin==0.5.3`）：

```bash
uv venv .venv-local-llm --python 3.11
UV_HTTP_TIMEOUT=600 uv pip install --python .venv-local-llm/bin/python -r envs/local-llm-freeze.txt
```

> 说明：原 `main` 分支侧的 vLLM 服务实际运行在独立的 conda `vllm` 环境（Python 3.10.20、`vllm==0.19.0`、`torch==2.10.0`、`transformers==4.57.6`）。两者均提供标准 OpenAI-compatible `/v1` 接口；本仓库默认以 `.venv-local-llm` 作为统一标准推理环境，版本差异已记录在 [`docs/repository_cleanup_questions.md`](../docs/repository_cleanup_questions.md)。

启动脚本位于 `scripts/services/`：
- 通用模型：`scripts/services/start_llm.sh`
- 启用 tool calling（`memgpt`、`mem0_g` 需要）：`scripts/services/start_llm_with_tool.sh`（对 Qwen2.5 需加 `--enable-auto-tool-choice --tool-call-parser hermes`）
- Training-based agentic RAG 专用 checkpoint：`scripts/services/start_training_model.sh`
- Judge 模型：`scripts/services/start_qwen25_32b_judge.sh`

### 3.3 Qwen3.5 专用 vLLM 环境（`.venv-qwen35-vllm`）

旧版 `.venv-local-llm`（`vllm==0.13.0` / `transformers==4.57.6`）无法识别 `qwen3_5` 架构，也不支持 `--language-model-only`。运行 Qwen3.5（如 `Qwen3.5-27B`）必须单独创建 vLLM nightly 环境，参考版本清单见 [`envs/qwen35-vllm-nightly.txt`](qwen35-vllm-nightly.txt)（`vllm==0.30.1rc1.dev144+g5ff3bbfb0`、`transformers==5.17.0`、`torch==2.13.0+cu130`、`flashinfer-python==0.7.0`）：

```bash
uv venv .venv-qwen35-vllm --python 3.11
UV_HTTP_TIMEOUT=600 uv pip install \
  --python .venv-qwen35-vllm/bin/python \
  -U vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly
```

**CUDA 13 / FlashInfer JIT 兼容配置**：若新机器上 FlashInfer 报 CUDA linker / JIT 或 `Engine core initialization failed`，将 `CUDA_HOME` 指向 venv 内的 `nvidia/cu13`，并补齐软链接：

```bash
CUDA_ROOT=.venv-qwen35-vllm/lib/python3.11/site-packages/nvidia/cu13
ln -sfn lib "$CUDA_ROOT/lib64"
ln -sfn libcudart.so.13 "$CUDA_ROOT/lib/libcudart.so"
```

启动脚本：
- 标准服务：[`scripts/services/start_llm_qwen35_27b_4gpu.sh`](../scripts/services/start_llm_qwen35_27b_4gpu.sh)（TP=4、`--max-model-len 32768`、`--reasoning-parser qwen3`、`--language-model-only`）
- Tool-call / Letta / Mem0-G 服务：[`scripts/services/start_llm_qwen35_27b_tool_4gpu.sh`](../scripts/services/start_llm_qwen35_27b_tool_4gpu.sh)（额外启用 `--enable-auto-tool-choice`、`--tool-call-parser qwen3_coder`、`--default-chat-template-kwargs '{"enable_thinking": false}'`）

### 3.4 公共评估环境（`.venv-eval`）

用于读取 predictions/traces 并计算 lexical EM/F1、ROUGE、METEOR、BERTScore 及 `Qwen3-Embedding-0.6B` 语义相似度（关键版本：`bert-score==0.3.13`、`nltk==3.9.4`、`rouge-score==0.1.2`、`sentence-transformers==5.5.1`）：

```bash
uv venv .venv-eval --python 3.11
uv pip install --python .venv-eval/bin/python -r envs/eval-freeze.txt
uv pip install --python .venv-eval/bin/python --no-deps -e .
```

> 说明：如只需要按 `pyproject.toml` 宽松版本安装，也可用 `uv pip install --python .venv-eval/bin/python -e ".[memory-eval]"`。另需准备 `Qwen3-Embedding-0.6B`、`roberta-large` 缓存及 NLTK 数据（见第 6 节）。

---

## 4. Memory 方法环境（来自 `memory-benchmarks-schema`）

### 4.1 `.venv-mem0`（`mem0`, `memorybank`, `ssr`, `rsr`, `rsr_truncate`, `memoryos`）

使用 `third_party/mem0` 子模块，包含 GPU 版 PyTorch（`torch==2.12.0`）、FAISS、SentenceTransformers 和 `pyarrow==22.0.0`（支持 DocQA parquet 数据）。最终版 `memoryos`（`memoryin-aligned` 重跑）、`memorybank`、`ssr` 及带 CrossEncoder 重排的 `rsr`/`rsr_truncate` 均复用此环境。

```bash
git submodule update --init --recursive third_party/mem0
uv venv .venv-mem0 --python 3.11
uv pip install --python .venv-mem0/bin/python -r envs/mem0-docqa-freeze.txt
uv pip install --python .venv-mem0/bin/python --no-deps -e third_party/mem0 -e .
```

> `rsr` 需本地 `bge-reranker-v2-m3` 权重，路径在 `configs/user.yaml` 的 `models.reranker` 中配置。

### 4.2 `.venv-mem0_g`（`mem0_g`）

使用独立的 `third_party/mem0-g` 子模块（与 `third_party/mem0` 同名导入 `mem0`，因此必须与 `.venv-mem0` 隔离），并包含 `neo4j==5.28.1`。

```bash
git submodule update --init --recursive third_party/mem0-g
uv venv .venv-mem0_g --python 3.11
uv pip install --python .venv-mem0_g/bin/python -r envs/mem0-g-docqa-freeze.txt
uv pip install --python .venv-mem0_g/bin/python --no-deps -e third_party/mem0-g -e .
```

外部服务依赖：
1. **Neo4j**（Bolt 端口按实验配置或 `configs/user.yaml` 的 `services.config_overrides` 指定）。
2. **支持 tool calling 的 LLM 服务**（如 `scripts/services/start_llm_with_tool.sh`），未开启时实体关系抽取会报 HTTP 400。

### 4.3 `.venv-amem`（`amem`, `magma`, `memochat`, `tcr`, `tcr_amem_prompt`, `tcr_no_link`, `tcr_no_link_per_query`）

包含 NetworkX、FAISS、SentenceTransformers、SciPy/scikit-learn、`pyarrow==22.0.0` 及 `torch==2.4.1+cpu`。`magma` 与四个 `tcr*` 变体固定复用此环境，无需另建 `.venv-magma`。

```bash
git submodule update --init --recursive third_party/a-mem third_party/magma
uv venv .venv-amem --python 3.11
uv pip install --python .venv-amem/bin/python --index-strategy unsafe-best-match -r envs/amem-docqa-freeze.txt
uv pip install --python .venv-amem/bin/python --no-deps -e .
```

> 注意：`envs/amem-docqa-freeze.txt` 中锁定的是 `torch==2.4.1+cpu`（通过文件内的 `--extra-index-url https://download.pytorch.org/whl/cpu` 拉取），安装时必须带上 `--index-strategy unsafe-best-match`。

### 4.4 `.venv-letta`（`memgpt`）

使用 `third_party/letta` 子模块。依赖较重且需运行独立 REST server，必须隔离。

```bash
git submodule update --init --recursive third_party/letta
uv venv .venv-letta --python 3.11
uv pip install --python .venv-letta/bin/python -r envs/letta-freeze.txt
uv pip install --python .venv-letta/bin/python --no-deps -e third_party/letta -e .
```

外部服务依赖（按顺序启动）：

1. **PostgreSQL + pgvector（Docker）与 schema 迁移**：
   ```bash
   export LETTA_PG_DATA_DIR="${LETTA_PG_DATA_DIR:-$PWD/data/letta-pgvector}"
   export LETTA_PG_PORT="${LETTA_PG_PORT:-5432}"
   mkdir -p "$LETTA_PG_DATA_DIR"

   docker run -d \
     --name letta-pgvector \
     -e POSTGRES_USER=letta \
     -e POSTGRES_PASSWORD=letta \
     -e POSTGRES_DB=letta \
     -p 127.0.0.1:${LETTA_PG_PORT}:5432 \
     -v "${LETTA_PG_DATA_DIR}:/var/lib/postgresql/data" \
     pgvector/pgvector:pg16

   docker exec letta-pgvector \
     psql -U letta -d letta -c "CREATE EXTENSION IF NOT EXISTS vector;"

   LETTA_PG_URI="postgresql://letta:letta@localhost:${LETTA_PG_PORT}/letta" \
     .venv-letta/bin/alembic upgrade head
   ```

2. **Letta REST server**（默认端口 `8283`）：
   ```bash
   LETTA_PG_URI="postgresql://letta:letta@localhost:${LETTA_PG_PORT}/letta" \
   OPENAI_API_KEY='EMPTY' \
     .venv-letta/bin/letta server --host 127.0.0.1 --port 8283
   ```

3. **本地 OpenAI-compatible embedding 服务**（默认端口 `7999`，供 Letta 调用 `/v1/embeddings`）：
   ```bash
   EMBEDDING_MODEL="${EMBEDDING_MODEL:-./models/all-MiniLM-L6-v2}"
   .venv-letta/bin/python scripts/services/serve_openai_embeddings.py \
     --model "$EMBEDDING_MODEL" \
     --host 127.0.0.1 \
     --port 7999
   ```
   健康检查：`curl http://127.0.0.1:7999/health`。

4. **支持 tool calling 的 LLM 服务**（如 vLLM 启用 `--enable-auto-tool-choice --tool-call-parser hermes` 或 Qwen3.5 的 `qwen3_coder`）。

### 4.5 `.venv-zep`（`zep`）

使用 `third_party/graphiti` 子模块，要求 **Python 3.12**（`falkordblite` 等依赖约束）。

```bash
git submodule update --init --recursive third_party/graphiti
uv python install 3.12
uv venv .venv-zep --python 3.12
uv pip install --python .venv-zep/bin/python -r envs/zep-freeze.txt
uv pip install --python .venv-zep/bin/python --no-deps -e third_party/graphiti -e .
```

外部服务依赖：
1. **Neo4j**（Bolt 端口按实验配置或 `configs/user.yaml` 指定）。
2. **本地 OpenAI-compatible embedding 服务**（可直接用 `.venv-zep/bin/python scripts/services/serve_openai_embeddings.py` 启动，与 Letta / GraphRAG 共用同一服务协议）。

---

## 5. RAG 方法环境（来自 `main`）

### 5.1 `.venv-raptor`（`naive_rag`, `rerank_rag`, `subquery_rag`, `adaptive_rag`, `rat`, `raptor`）

原 `main` 分支中，这 6 个方法（含文档 QA 与 LoCoMo/MAB-LME）均运行在同一个 conda `raptor` 环境（Python 3.11、`torch==2.12.0`、`transformers==4.38.1`、`sentence-transformers==2.2.2`、`faiss-cpu==1.14.2`、`umap-learn==0.5.5`、`openai==2.38.0`、`pyarrow==24.0.0`、`fastapi==0.141.1`、`uvicorn==0.52.4`）。本仓库已将其导出为可移植锁文件 [`envs/raptor-main-freeze.txt`](raptor-main-freeze.txt)：

```bash
uv venv .venv-raptor --python 3.11
uv pip install --python .venv-raptor/bin/python -r envs/raptor-main-freeze.txt
uv pip install --python .venv-raptor/bin/python --no-deps -e .
```

- `raptor` 上游源码已直接包含在 `third_party/raptor`（非 submodule），无需额外克隆。
- `rerank_rag` 需本地 `bge-reranker-v2-m3` 权重。
- 该环境也包含 `fastapi`/`uvicorn`，可直接运行 `scripts/services/serve_openai_embeddings.py`。

### 5.2 `.venv-graphrag`（`graphrag`）

复现原 `main` 分支的 conda `graphrag` 环境（Python 3.11、`graphrag==3.1.0`、`litellm==1.86.2`、`lancedb==0.24.3`、`pyarrow==22.0.0`），锁定文件为 [`envs/graphrag-main-freeze.txt`](graphrag-main-freeze.txt)：

```bash
uv venv .venv-graphrag --python 3.11
uv pip install --python .venv-graphrag/bin/python -r envs/graphrag-main-freeze.txt
uv pip install --python .venv-graphrag/bin/python --no-deps -e .
```

外部服务依赖：
- **本地 OpenAI-compatible embedding 服务**（`scripts/services/serve_openai_embeddings.py`，可在 `.venv-raptor`、`.venv-zep` 或 `.venv-letta` 中启动，在 `configs/user.yaml` 的 `services.graphrag_embedding_base_url` 中配置）。
- 当前整合版配置使用 `index_method: standard`、`skip_community_reports: false`、`query_method: local`。

### 5.3 `.venv-drag`（`drag`）

基于独立 Python 3.12 环境，依赖清单 [`envs/drag-requirements.txt`](drag-requirements.txt) 按 `main` 分支历史运行版本锁定（其中 `datasets==3.2.0` 与 `pyarrow==19.0.1` 兼容，`flashrag-dev==0.1.4.dev20250111` 需使用 `--no-deps` 单独安装以跳过其上游元数据中无 Python 3.12 wheel 的 `spacy==3.6.1` 及未使用的 UI 依赖）。

```bash
uv python install 3.12
uv venv .venv-drag --python 3.12
uv pip install --python .venv-drag/bin/python -r envs/drag-requirements.txt
uv pip install --python .venv-drag/bin/python --no-deps flashrag-dev==0.1.4.dev20250111
uv pip install --python .venv-drag/bin/python --no-deps -e .
```

- 上游源码已快照至 `third_party/Debate-Augmented-RAG`（commit `c035ee1b7e6bc9fa67d5a104df1c2175a8300666`）。
- 需启动专用 **DRAG E5 embedding 服务**（需自行下载 `intfloat/e5-base-v2`，详情见 [`third_party/README.md`](../third_party/README.md)）：
  ```bash
  .venv-drag/bin/python scripts/services/serve_drag_e5.py \
    --model /path/to/e5-base-v2 \
    --device cuda:0 \
    --host 127.0.0.1 \
    --port 7027
  ```
  注意：该服务返回缓存数组的本地文件路径，因此 E5 服务与 DRAG runner 必须共享同一文件系统（默认缓存目录 `results/drag_e5_cache`）。

### 5.4 `.venv-instructrag`（`instructrag`, `ir_pr`, `ir_fr`, `efs`）

基于独立 Python 3.12 环境，依赖清单 [`envs/instructrag-requirements.txt`](instructrag-requirements.txt) 按 `main` 分支历史运行版本锁定（移除了原 `.venv-arm` 中与 InstructRAG 无关的 MIP/SQL 求解器包）。

```bash
uv python install 3.12
uv venv .venv-instructrag --python 3.12
uv pip install --python .venv-instructrag/bin/python -r envs/instructrag-requirements.txt
uv pip install --python .venv-instructrag/bin/python --no-deps -e .
```

- 上游源码与 2Wiki rationale demos 已快照至 `third_party/InstructRAG`（commit `8147bbc6a4794b15145183cb8b26761b74efed76`，demos 位于 `third_party/InstructRAG/dataset/2WikiMultiHopQA/demos.json`）。
- 当远端 API 模型名不是本地路径时，通过 `--tokenizer-model` 指定匹配的本地 tokenizer 路径。

---

## 6. 模型与评测资源准备

下载 Hugging Face 模型可使用独立轻量环境（避免污染运行/评估环境），并将模型和缓存放在统一目录（示例用 `$MODEL_ROOT`）：

```bash
export MODEL_ROOT="${MODEL_ROOT:-$PWD/models}"
export HF_HOME="${MODEL_ROOT}/huggingface-cache"
export HF_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
mkdir -p "$HF_HOME"

uv venv .venv-model-download --python 3.11
uv pip install --python .venv-model-download/bin/python "huggingface_hub[cli]" transformers sentence-transformers
```

1. **通用检索与重排模型**：
   - Dense / Memory / GraphRAG / Letta / Zep 检索：`sentence-transformers/all-MiniLM-L6-v2`
   - Rerank RAG / RSR 重排：`BAAI/bge-reranker-v2-m3`
   - DRAG 检索：`intfloat/e5-base-v2`
2. **Training-based Agentic RAG 专用 checkpoint**（供 `.venv-local-llm` 部署）：
   - ReasonRAG：`Qwen2.5-7B-Instruct-ReasonRAG`
   - StepSearch：`Zill1/StepSearch-7B-Instruct`
   - Search-R1：`SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3`
3. **语义评估模型（`Qwen/Qwen3-Embedding-0.6B`）**：
   ```bash
   .venv-model-download/bin/hf download Qwen/Qwen3-Embedding-0.6B \
     --local-dir "${MODEL_ROOT}/Qwen3-Embedding-0.6B"
   ```
4. **BERTScore 默认英文模型缓存（`roberta-large`）**：
   不要修改代码中 `bert_score(..., lang="en", rescale_with_baseline=True)` 的默认模型选择，仅通过 HF cache 预热下载：
   ```bash
   .venv-model-download/bin/python - <<'PY'
   from transformers import AutoModel, AutoTokenizer
   AutoTokenizer.from_pretrained("roberta-large")
   AutoModel.from_pretrained("roberta-large")
   PY
   ```
5. **NLTK 词法资源（`punkt`, `punkt_tab`, `wordnet`）**：
   ```bash
   export NLTK_DATA="${NLTK_DATA:-$PWD/workspaces/nltk_data}"
   mkdir -p "$NLTK_DATA"
   NLTK_DATA="$NLTK_DATA" .venv-eval/bin/python -m nltk.downloader \
     -d "$NLTK_DATA" punkt punkt_tab wordnet
   ```
   并在 `configs/user.yaml` 的 `artifacts.nltk_data_dir` 中配置对应路径。
