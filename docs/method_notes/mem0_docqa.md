# Mem0 Document-QA 变体

本文件记录 `mem0_docqa`；原 `mem0` conversation-memory 方法及其 LoCoMo/MAB-LME 复现路径不变。通用迁移
原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 实现与隔离

- 实现：`src/ragbench/methods/memory/mem0_document_qa.py:Mem0DocumentQAMethod`；
- 配置：`configs/methods/mem0_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`；
- 每题创建独立 Mem0 runtime，使用 `{qid}::documents` 作为局部 namespace；不同 QA 不共享 memory。

每个 `context_doc` 独立调用一次 Mem0 ingestion。trace 保存实际检索到的 facts、其 source metadata、add/search
计数与 ingestion 截断信息。

## Answer protocol

最终 answer 对齐 main 分支 Naive RAG：`top_k=5`、`temperature=0`、`max_tokens=128`，并复用
`system + Context / Question / Answer` QA prompt。Mem0 检索到的 facts 是该 context 的内容，保留 title/source id。

## Ingestion 语义适配

Mem0 官方 `Memory.add(str)` 会将字符串转为 `role=user` message，并套用 conversation-oriented additive
extraction prompt。DocQA 变体通过官方公开的 `Memory.add(..., prompt=...)` per-call hook 传入
`document_qa_factual_source_v1`：本次 new-message content 是 factual QA 的 reference source，抽取应为原子、
自包含、受原文证据约束的事实，并避免 user/speaker attribution 与无根据的 preference/intent inference。

该 instruction 是与上游 system prompt 兼容的输入语义补充，不替换或修改 `third_party/mem0`。正式运行前应 smoke
确认它减少 `User shared ...` 式事实表述，且不损失关键实体、日期、数值与关系。

## 结果状态

2026-08-17 的 HotpotQA / TriviaQA 初跑使用旧 `top_k=10` 和旧 answer prompt，保留用于诊断 extraction，不能作为
与 main RAG 横向比较的正式结果。启用当前对齐 answer protocol 与 extraction instruction 后需要重跑。

## 7B 正式运行（n1000）

HotpotQA 与 TriviaQA 均由共享 dataset YAML 固定为与 main RAG 相同的前 1,000 题。使用同一服务串行运行：

```bash
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-mem0/bin/python scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-mem0/bin/python scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## 7B 正式运行：2WikiMultihopQA dev（n1000）

2Wiki 的每题有独立的 10 篇 Wikipedia paragraphs；dataset YAML 固定读取 dev split 前 1,000 题。
本次与 MemoryOS、MemoryBank 同属 8008 队列，端口内串行执行：

```bash
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 --memory-llm-base-url http://localhost:8008/v1
```

## FRAMES localwiki 正式运行（n172，8006 队列）

```bash
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_frames_localwiki.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## GraphRAG-Bench medical / novel（共享 corpus，n1000）

使用 `.venv-mem0`、8006，两个 subset 串行执行：

```bash
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_graphrag_bench_medical.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1 &&
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_graphrag_bench_novel.yaml --scope subset --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## MultiHop-RAG 正式运行（共享 corpus，n1000，Qwen 7B）

MultiHop-RAG 按 main 分支协议使用一个全局 corpus；`--scope shared` 会先完成一次全局 ingest，再回答 1,000 个问题。
Mem0 使用本地 `all-MiniLM-L6-v2`，不占用 embedding API 端口。Zep 与 mem0_g 不在本轮队列中。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_multihoprag.yaml --n-samples 1000 --scope shared --output-dir "$R" --llm-base-url http://localhost:8009/v1 --memory-llm-base-url http://localhost:8009/v1
```

## NQ-HTML 正式运行（n1000，Qwen 7B）

NQ-HTML 每题使用自己的完整 HTML 文档；Mem0 使用本地 `all-MiniLM-L6-v2`，不需要 embedding API。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_nq_html.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1 --memory-llm-base-url http://localhost:8006/v1
```

## NQ-REAR 全量运行（2026-09-10，Qwen 7B）

NQ-REAR 使用 HippoRAG2/REAR 的 9,633 条 shared passages 和 1,000 条 query；
`scope=shared` 只 prepare 一次 corpus。Mem0 使用 `.venv-mem0` 本地加载
`all-MiniLM-L6-v2`，`SentenceTransformer` 自动使用 CUDA，不需要 embedding API、Neo4j 或 reranker。
本次 LLM 使用端口 `8008`，run ID 为
`mem0_docqa__nq_rear__qwen25-7b__full__8008__20260910`。

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__nq_rear__qwen25-7b__full__8008__20260910 \
  --llm-base-url http://localhost:8008/v1 \
  --memory-llm-base-url http://localhost:8008/v1
```

## Qwen2.5-14B HotpotQA 正式运行（n1000）

本轮使用独立的 `configs/experiments/mem0_docqa_hotpotqa_14b.yaml`，answer/memory LLM 均指向无
tool-call 的 Qwen2.5-14B 服务 `8007`。Mem0 使用本地 `all-MiniLM-L6-v2`，不需要额外 embedding API
或 Docker 服务；正式结果写入统一结果目录，run ID 自动生成。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_hotpotqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## Qwen2.5-14B 2WikiMultihopQA-dev 正式运行（n1000）

本轮使用 `configs/experiments/mem0_docqa_twowikimultihopqa_14b.yaml`，answer/memory LLM 均指向无
tool-call 的 Qwen2.5-14B 服务 `8007`。Mem0 使用本地 `all-MiniLM-L6-v2`，不需要额外 embedding API
或 Docker 服务；run ID 自动生成，结果写入统一结果目录。

```bash
cd /home/lhz/code/LLM-KnowledgeArena && export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 && R=/raid5/zhiyangli/LLM-KnowledgeArena-Results && .venv-mem0/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_docqa_twowikimultihopqa_14b.yaml --output-dir "$R" --llm-base-url http://localhost:8007/v1 --memory-llm-base-url http://localhost:8007/v1
```

## 2026-09-12：NQ-REAR 全量运行（Qwen2.5-7B，8009，embedding GPU7）

本轮使用与当前 2Wiki 实验相同的 Qwen2.5-7B-Instruct 服务 `8009` 作为 answer/memory LLM；
Mem0 为 vector-only 配置（`enable_graph=false`），使用本地 `all-MiniLM-L6-v2` 和 FAISS，
不需要 Neo4j、embedding API 或 reranker。NQ-REAR 使用 `scope=shared`，只 prepare 一次 shared corpus；
本地 embedding 绑定物理 GPU7。

```bash
CUDA_VISIBLE_DEVICES=7 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
  .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_nq_rear.yaml \
  --n-samples 1000 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__nq_rear__qwen25-7b__full__8009__20260912 \
  --llm-base-url http://localhost:8009/v1 \
  --memory-llm-base-url http://localhost:8009/v1 \
  2>&1 | tee /tmp/mem0-nq-rear-8009-gpu7.log
```

## MSRS-Story（2026-09-13，Qwen2.5-7B，8007，GPU7）

使用 `configs/experiments/mem0_docqa_msrs_story.yaml`，test split 取 260 题，`scope=shared`，
共享 1,138 个 documents。Mem0 使用 `.venv-mem0`、本地 `all-MiniLM-L6-v2` 和 FAISS；通过
`CUDA_VISIBLE_DEVICES=7` 请求 GPU7，若 CUDA 可用则 SentenceTransformer 使用该卡。不需要 Neo4j 或额外
embedding 服务。该任务与 A-MEM token-fitting 重跑共用 8007，但由同一个 tmux shell 串行执行。

```bash
CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__msrs_story__qwen25-7b__full__8007__20260913_gpu7 \
  --llm-base-url http://localhost:8007/v1 \
  --memory-llm-base-url http://localhost:8007/v1
```

## MSRS-Story 长答案正式重跑（2026-09-14，8006，GPU7）

该轮与 A-MEM、MemoryOS 串行执行；完整 queue 命令记录在
`docs/benchmark_notes/msrs_story.md`。Mem0 使用 `.venv-mem0`、本地 embedding
和 GPU7，no-tool-call Qwen2.5-7B 使用 `http://localhost:8006/v1`：

```bash
CUDA_VISIBLE_DEVICES=7 .venv-mem0/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_docqa_msrs_story.yaml \
  --n-samples 260 --scope shared \
  --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results \
  --run-id mem0_docqa__msrs_story__qwen25-7b__longform__8006__20260914_gpu7 \
  --llm-base-url http://localhost:8006/v1 \
  --memory-llm-base-url http://localhost:8006/v1
```
