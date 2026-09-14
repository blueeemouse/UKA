# A-MEM Document-QA 变体

本文件记录 `amem_docqa`；原 `amem` conversation-memory 方法及其 LoCoMo/MAB-LME 复现路径不变。通用迁移
原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 实现与隔离

- 实现：`src/ragbench/methods/memory/amem_document_qa.py:AMemDocumentQAMethod`；
- 配置：`configs/methods/amem_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`。

每题的 documents 转为中性 `role=document` notes，保留 title/source metadata，不伪造 speaker、用户偏好或事件时间。
每个 QA sample 都创建新的 A-MEM memory system，不能跨题继承 notes。

## Answer protocol

最终 answer 对齐 main 分支 Naive RAG：`top_k=5`、`temperature=0`、`max_tokens=128` 与
`system + Context / Question / Answer` QA prompt。A-MEM 的 dense note retrieval 与可选 link expansion 仍按方法自身
配置执行。回答前会使用目标回答模型 tokenizer 对完整 chat request 做输入预算检查；当前
`answer_input_budget_tokens=28000`，为 32K serving context 预留回答和格式开销。超限时只从检索结果尾部
丢弃 evidence，必要时对第一个超限文档做 prefix 截断，不改变 A-MEM 的检索、note 添加或 link expansion。
完整检索结果仍保留在 trace 中，并记录实际发送文档及 token 截断审计信息。

## Ingestion 语义

A-MEM 上游的首个 LLM 调用为 generic `Content for analysis` → `KEYWORDS / CONTEXT / TAGS`，后续 evolve prompts
只处理 notes 与邻居，并未假设 user/assistant conversation 或 user profile。因此 DocQA 变体不需要、也不应为了表面
统一而改动 third-party A-MEM prompt；标题与来源由 adapter 的文档内容和 metadata 保留。

## 结果状态

2026-08-17 的旧 A-MEM DocQA 队列在完成前已中断，且使用旧 `top_k=10` / answer prompt；partial artifact 不作为
正式结果。应按当前对齐配置重跑。

## Embedding 设备

当前 `.venv-amem` 中的 A-MEM 运行进程未获得可用 CUDA embedding 路径，因此其 `SentenceTransformer` embedding
实际运行在 CPU。该行为来自该专用环境，而非本次 Document-QA adapter 有意指定 CPU；正式结果应据此记录其时间开销。
为避免在正式队列运行中改变环境或引入不可比性，当前不在运行时强行切换设备。相比之下，同批的 Mem0 与 Mem0-G
embedding 自动使用空闲的 GPU 0。

## 7B 正式运行（n1000）

HotpotQA 与 TriviaQA 均由共享 dataset YAML 固定为与 main RAG 相同的前 1,000 题。使用同一服务串行运行：

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1 &&
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## MSRS-Story 重跑（2026-09-13，Qwen2.5-7B，8007）

此前误用 `.venv-mem0` 运行 A-MEM；该环境没有 A-MEM 上游无条件导入的
`litellm`，因此在 `prepare_corpus` 初始化阶段失败。A-MEM 应继续使用其既有的
`.venv-amem` 环境。该环境的 PyTorch 为 CPU 版，所以本次 SentenceTransformer
embedding 按既有 A-MEM 运行约定使用 CPU；`CUDA_VISIBLE_DEVICES` 不会将 CPU-only
环境变为 GPU embedding。

本次只重跑 A-MEM，使用独立 retry run ID；MSRS-Story test split 为 260 queries，
共享 corpus 为 1,138 个 documents，LLM 使用 `8007`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir "$R" \
  --run-id amem_docqa__msrs_story__qwen25-7b__full__8007__20260913_retry \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1 \
  2>&1 | tee /tmp/amem-msrs-story-8007-retry.log
```

## MSRS-Story 重跑：A-MEM token fitting 后接 Mem0（2026-09-13，8007）

本轮使用回答前完整 prompt token fitting。A-MEM 仍使用 `.venv-amem`；该环境为 CPU-only PyTorch，
因此不强制切换 embedding 设备。随后串行运行 Mem0，使用 `.venv-mem0` 和本地 `all-MiniLM-L6-v2`，
通过 `CUDA_VISIBLE_DEVICES=7` 让其在 CUDA 可用时使用 GPU7。Mem0 使用 FAISS 本地存储，不需要额外的
embedding API、Neo4j 或 Docker 服务。两个任务共用 8007，但严格串行。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
status=0
.venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir "$R" \
  --run-id amem_docqa__msrs_story__qwen25-7b__full__8007__20260913_tokenfit \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1 \
  2>&1 | tee /tmp/amem-msrs-story-8007-tokenfit.log || status=$?
if [ "$status" -eq 0 ]; then
  CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
    --config configs/experiments/mem0_docqa_msrs_story.yaml \
    --n-samples 260 --scope shared \
    --output-dir "$R" \
    --run-id mem0_docqa__msrs_story__qwen25-7b__full__8007__20260913_gpu7 \
    --llm-base-url http://localhost:8007/v1 \
    --memory-llm-base-url http://localhost:8007/v1 \
    2>&1 | tee /tmp/mem0-msrs-story-8007-gpu7.log || status=$?
fi
echo "SERIAL_QUEUE_EXIT=$status"
echo "Session intentionally kept open"
```

## MSRS-Story 长答案正式重跑（2026-09-14，8006，GPU7）

该轮与 Mem0、MemoryOS 串行执行；完整 queue 命令记录在
`docs/benchmark_notes/msrs_story.md`。A-MEM 使用 `.venv-amem`，本地 embedding
绑定 GPU7，no-tool-call Qwen2.5-7B 使用 `http://localhost:8006/v1`：

```bash
CUDA_VISIBLE_DEVICES=7 .venv-amem/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/amem_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id amem_docqa__msrs_story__qwen25-7b__longform__8006__20260914_gpu7 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```

## 7B 正式运行：2WikiMultihopQA dev（n1000）

2Wiki 每题独立处理 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。A-MEM 在 8006 队列先运行，随后
依次运行 MemoChat 与 Letta；同一端口内严格串行。

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## FRAMES localwiki 正式运行（n172，8008 队列）

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

使用 `.venv-amem`、8006，两个 subset 串行执行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

`--scope shared` 与 main 分支的全局 corpus 协议一致：每个方法只 ingest 一次共享文档库，随后回答全部 1,000 个问题。
A-MEM 使用既有 `.venv-amem` 的本地 embedding，不占用 embedding API 端口；Zep 与 mem0_g 暂不加入本轮。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

NQ-HTML 每题使用自己的完整 HTML 文档；A-MEM 使用既有 `.venv-amem` 的本地 embedding，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

使用独立的 14B experiment YAML，answer/memory LLM 均指向无 tool-call 的 `8007`。A-MEM 继续使用
`.venv-amem` 和本地 CPU embedding，不需要额外 embedding API 或 Docker 服务；正式结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/amem_docqa_twowikimultihopqa_14b.yaml`，answer/memory LLM 均指向无
tool-call 的 Qwen2.5-14B 服务 `8007`。A-MEM 继续使用 `.venv-amem` 的本地 CPU embedding，不需要额外
embedding API 或 Docker 服务；run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/amem_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```
