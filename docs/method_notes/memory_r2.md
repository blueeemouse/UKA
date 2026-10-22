# Memory-R2

## 状态

Memory-R2 是训练型的 agentic memory 方法。项目接入的是公开的
LoGo-GRPO memory-manager checkpoint，而不是重新训练该方法；因此 adapter
运行时的 `requires_training` 为 `false`。

- 上游代码：https://github.com/ahmedehabb/Memory-R2
- 上游权重：https://huggingface.co/ahmedehabb/Memory-R2
- 基座：`Qwen/Qwen2.5-7B-Instruct`
- 权重许可证与上游代码许可证：Apache-2.0
- 本地权重目录：`/raid5/lhz/models/Memory-R2`

下载命令：

```bash
.venv-model-download/bin/hf download \
  ahmedehabb/Memory-R2 \
  --local-dir /raid5/lhz/models/Memory-R2 \
  --max-workers 4
```

启动 Memory-R2 vLLM 服务（使用项目本地 `.venv-local-llm` 环境；GPU 和端口可按需覆盖）：

```bash
CUDA_VISIBLE_DEVICES=1 /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/python \
  -m vllm.entrypoints.openai.api_server \
  --model /raid5/lhz/models/Memory-R2 \
  --host 0.0.0.0 \
  --port 8015
```

同样的命令保存在 `scripts/start_memory_r2_vllm.sh` 供后续参考；可通过 `CUDA_VISIBLE_DEVICES` 和 `PORT` 环境变量覆盖默认 GPU 与端口。命令省略 `--dtype`，由 vLLM 按默认 `auto` 选择模型 dtype；不覆盖 served model 名称，因此 vLLM 默认暴露的本地模型路径与 runner 的 `manager_model` 一致。启动后检查 `/v1/models`，并用一次短请求确认生成可用。模型目录完整性可先用 `model.safetensors.index.json` 核对四个分片和所有 tensor key；最终仍以 vLLM 成功加载为运行验证。

## 方法机制

上游将 Memory-R2 checkpoint 定位为外部记忆管理器，论文中最终答案由单独的 answer agent 生成。本项目按当前实验约定，将 manager client 和 answer client 都指向 8015 上的同一个 Memory-R2 checkpoint；两阶段仍是独立调用。这个答案模型选择是本项目的实验设置，不代表上游 benchmark 的 answer-agent 配置。

每个 sample 依次经过两阶段：

```text
conversation turns
  -> stage 1 extractor: atomic facts
  -> stage 2 manager: INSERT / UPDATE / DELETE
  -> sample-local memory store
  -> semantic retrieval + answer LLM call (same checkpoint in current configs)
```

### 阶段 1：事实抽取

memory extractor 从当前 session 的对话块中产生 JSON：

```json
{"facts": [{"speaker": "John", "dia_id": "D1:2", "fact": "John likes chess"}]}
```

事实应是原子、带显式主体、可独立理解且有来源 `dia_id` 的长期信息。

### 阶段 2：记忆维护

manager 接收既有记忆、上述事实及每项事实的语义候选记忆 ID，返回：

```json
{"operations": [
  {"operation": "INSERT", "speaker": "John", "content": "John likes chess", "dia_id": "D1:2"},
  {"operation": "UPDATE", "memory_id": "existing-id", "content": "...", "dia_id": "D2:4"},
  {"operation": "DELETE", "memory_id": "obsolete-id"}
]}
```

`UPDATE` 只能补充或修正同一事实，不能丢失旧事实；`DELETE` 只能处理明确矛盾。

本项目直接使用上游 `prompt/math/multi_turn_mamrp.py` 中的
`MEMORY_REASONER_PROMPT` 和 `MEMORY_EXECUTOR_PROMPT`，以
`memory_r2_upstream_prompts.py` 保留其原文。两者只依赖统一的
`speaker`、`text`、`dia_id` 对话字段及 `{memories, facts}` 操作输入，因而同样适用于
LoCoMo 和 LongMemEval 语义兼容的 MAB-LME；不包含特定 benchmark 的 QA wording。

Document QA 的输入是参考文档而非个人对话，smoke 显示通用 Qwen 使用官方
`MEMORY_REASONER_PROMPT` 时会对部分文档返回空 facts，导致 Executor 不运行。
因此 DocQA profile 使用 `DOCUMENT_QA_REASONER_PROMPT` 抽取来源支持的事实，Executor
仍使用官方 `MEMORY_EXECUTOR_PROMPT`。memory benchmark 继续逐字使用官方 Reasoner。

## 本项目实现

实现入口：

- `src/ragbench/methods/memory/memory_r2.py`
- `configs/methods/memory_r2.yaml`
- `scripts/run_memory_r2_locomo.py`
- `configs/experiments/memory_r2_locomo.yaml`

`prepare_sample(sample)` 初始化 sample-local memory store，并按 session 依次完成两阶段写入。
`answer(query)` 对该 sample 的 memory store 做语义检索，构造 `Document` evidence 并调用框架注入的 answer LLM。Memory bench 使用与 MemoryOS 对齐的 MemoryData 短回答模板；Document QA 使用项目共享 DocQA prompt，MSRS-Story 使用长回答 profile。每条记忆都保留 `speaker`、`session_time(s)` 和 `dia_ids`，用于 trace 与溯源。LoCoMo 和 MAB-LME loader 均将 session 时间戳放入每个 turn；Reasoner 输入带有该字段，INSERT 将其存入记忆，UPDATE 会合并新来源时间。memory-benchmark 最终回答 prompt 也显式呈现 speaker 和 session time，供时间相关问题作答。DocQA 没有对话 session 时间语义时不造时间戳。

若输入 sample 没有 `conversation_turns` 而有 `context_docs`，adapter 会将每篇文档标准化为
一个 `Document` speaker 的 turn，再沿用对应的文档抽取器与官方 Executor 写入流程；
MSRS-Story 的最终回答预算应在其 experiment config 中覆盖为
`answer_max_tokens: 1024`，与现有 document-QA 约定一致。

不同 sample 不共享 memory store，因此不会出现跨 conversation 泄漏。

## 参数边界

### 参数与项目统一口径

下面列出当前 YAML 默认值以及正式实验中的覆盖。配置值会进入每次运行的 resolved config，便于和现有方法一样复现实验；smoke 的命令行覆盖也会写入该 resolved config。端口属于可临时覆盖的服务位置，不改变方法参数语义。

| 参数 | Memory bench | DocQA | 含义/记录口径 |
|---|---:|---:|---|
| `chunk_turns` | 0 | 0 | 自动按 session 切块；不设置固定 turn 数 |
| `max_chunks_per_session` | 4 | 4 | 每个 session 最多切成的 extractor/manager 块数 |
| `candidate_top_k` | 20 | 20 | manager 更新阶段最多提供的语义候选记忆数（内部参数） |
| `operation_similarity_threshold` | 0.1 | 0.1 | 更新操作候选记忆的最低余弦相似度 |
| `retrieval_similarity_threshold` | 0.0 | 0.0 | answer 检索的最低相似度；低于阈值的结果不返回 |
| `top_k` | 10 | 5 | 最终回答检索的记忆数上限；这是 retrieval top-k，不是生成采样 top-k |
| `extraction_max_tokens` | 2048 | 2048 | 阶段 1 facts JSON 的生成上限 |
| `operation_max_tokens` | 1024 | 1024 | 阶段 2 operations JSON 的生成上限 |
| `answer_max_tokens` | 128 | 128；MSRS-Story 1024 | 最终回答生成上限；MSRS-Story 按该 bench 的长回答需求显式覆盖 |
| `temperature` | 0.0 | 0.0 | manager 两阶段和最终回答都使用项目统一 temperature |
| `seed` | 42 | 42 | 数据抽样及 Python/NumPy/PyTorch 随机种子 |
| embedding | 本地 `all-MiniLM-L6-v2`, `cuda` | 同左 | SentenceTransformers 在 runner 进程内加载，不是独立 API；resolved config 记录模型路径和设备 |

项目的 `LLMClient.complete()` 显式接收 `temperature`、`max_tokens` 和 `stop`，但没有 generation `top_k` 参数；因此生成采样 top-k 沿用服务端默认值，不能把表中的 retrieval `top_k` 理解为采样参数。若之后需要固定采样 top-k，应在统一 LLM client 配置中显式支持并记录，而不是只改 Memory-R2。

manager 与最终回答当前均使用公开 Memory-R2 checkpoint。其 `model` 与服务地址分别记录在 method config、answer LLM config 中；LoCoMo/MAB-LME 的 resolved config 包含 method/dataset/LLM 配置、seed、PyTorch seed 信息和 git revision，DocQA 的 `.config.json` 包含 method/dataset/LLM/embedder 配置及完整 argv。`--llm-base-url` 与 `--manager-llm-base-url` 可在启动时覆盖 endpoint，覆盖值随 resolved config 保存。

候选和 answer-stage 检索使用本地 `all-MiniLM-L6-v2` embedding；不使用 hashing fallback。上游 LongMemEval 代码使用 OpenAI embedding，这是实现差异，正式实验的 resolved config 会记录本项目实际使用的本地模型与设备。

memory benchmark 的最终 answer prompt 对齐项目其他 memory 方法的 MemoryData 简短回答模板；LoCoMo 和 MAB-LME 共用该模板。上游提供 LoCoMo 与 LongMemEval 流程，可作为方法输入与数据字段的参考；MAB-LME 是 LongMemEval-S 子集，因此采用同一 memory-benchmark prompt。DocQA 与 MSRS-Story 使用项目共享回答模板。

## 正式运行命令

以下命令使用完整 experiment 配置，不传 smoke 限制参数。runner 默认将结果写入配置中的
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`，并保存 predictions、metrics、trace/metadata
与 resolved config。按顺序串行运行，避免多个任务同时占用 GPU 和模型服务：

```bash
set -e
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml

.venv/bin/python scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_hotpotqa.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml

.venv/bin/python scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml
```

模型服务端口变更时，LoCoMo/MAB-LME runner 和 DocQA runner 都支持分别传入
`--llm-base-url` 与 `--manager-llm-base-url`；答案与 manager checkpoint 也可用
`--llm-model`、`--manager-llm-model` 覆盖。override 会写入 resolved config。运行前按 GPU
占用设置 `CUDA_VISIBLE_DEVICES`，它同时决定本地 embedding 所见的 CUDA 设备。

## 上游源码与 submodule

当前运行时不依赖上游源码仓库：已发布的 HF checkpoint 可由本项目的
`LLMClient` / vLLM 服务加载，Memory-R2 的外部 memory store 也由本项目 adapter
维护。因此本阶段不新增 `third_party/Memory-R2` submodule。

若后续要复现 LoGo-GRPO 训练、直接运行上游 OOD 评测脚本，或需要逐字复用上游 prompt
生成器，再将仓库作为 submodule 固定到明确 commit；届时需同步记录 commit、patch 与环境。

## 验证

单元测试：

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/unit/test_methods/test_memory_r2.py
```

该测试覆盖 extractor 事实输出、manager INSERT 操作、sample-local memory 写入，以及
answer 阶段从 memory evidence 回答的问题路径。

Prepare metadata 同时暴露通用汇总字段 `prepare_llm_call_count`、
`prepare_llm_latency_ms` 和 `prepare_llm_*_tokens`，以及 Memory-R2 专属的
`memory_llm_*_tokens`，供 benchmark metrics 汇总与 trace 审计使用。

本地公开权重核对记录：目录包含 tokenizer/config/generation config、`model.safetensors.index.json` 和 index 指定的 4 个权重分片；目录约 29G。静态检查确认清单和文件齐全，但不替代服务端实际加载验证。
