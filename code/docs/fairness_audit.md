# 方法公平性与超参数一致性审计清单

> 审计范围：`code/methods/`、`code/configs/{methods,experiments,datasets}/`、`code/utils/llm/`、`code/run.py`，并对照 `/raid5/zhiyangli/LLM-KnowledgeArena-Results/latex-ustc/docs/manifest/main_runs.json`（7B 主表）。
> 目的：区分**合理的方法/实例设计差异**与**需要统一修复的不公平/不一致项**，供后续统一重跑使用。

---

## 一、需要重点统一的公平性问题（高优先级）

### 1. 回答 Prompt 与“拒答 (`unknown`)”指令不统一
- **现状**：
  - **带强拒答约束**（`"Do not guess. If the context is insufficient to support an answer, reply only with 'unknown'."`）：
    - 四个经典 RAG：`naive_rag`（`methods/naive_rag/naive_rag.py:27`）、`rerank_rag`（`methods/rerank_rag/rerank_rag.py:25`）、`subquery_rag`（`methods/subquery_rag/subquery_rag.py:38`）、`adaptive_rag`（`methods/adaptive_rag/adaptive_rag.py:82`）
    - `raptor`（`methods/raptor/raptor.py:41`）
  - **弱拒答约束**：`zep`（`methods/zep/_run_zep_async.py:13`）写的是 `"If the context is insufficient, abstain."`，未指定固定输出词。
  - **无拒答约束**（不确定时会继续猜答）：`amem`、`magma`、`mem0`、`mem0_g`、`memgpt`、`memochat`、`memory_r2`、`memorybank`、`memoryos`、`rat`、`drag`、`graphrag`、`instructrag`、`reasonrag`、`search_r1`、`stepsearch` 等。
- **影响**：有 `unknown` 约束的方法在证据略不足时会直接拒答拿 0 分，而无约束方法会凭借参数知识猜答，直接影响 EM/F1/LLM-Judge 的公平性。
- **建议**：统一规定所有方法在同类任务上采用一致的拒答策略（全部启用或全部取消 `no_guess / unknown` 约束）。

### 2. 非 MSRS 任务的 `max_tokens` 输出预算不统一
- **现状**：
  - `128`：所有 Memory 方法、`raptor`、`rat`、经典 RAG 的 Memory 入口（LoCoMo / MAB-LME）
  - `192`：四个经典 RAG 的 DocQA 入口（`naive_rag_docqa.yaml` 等）
  - `1024`：`graphrag`（`configs/experiments/graphrag_rag.yaml`，**全任务默认 1024**）
  - `min(4096, 4096 - prompt_tokens)`：`instructrag`（`methods/instructrag/instructrag.py:122`）
  - 公共客户端默认值：`LocalVLLMClient` 为 `256`（`utils/llm/local_vllm.py:55`），`LocalCompletionClient` 为 `300`。
- **建议**：非 MSRS 短答任务统一 `answer_max_tokens`（例如全部设为 `128` 或 `192`）；MSRS-Story 统一 `1024`（仅对带 `<think>` 推理链的 agentic 方法区分 `max_generation_tokens` 与最终回答长度）。

### 3. `memgpt` 的 `max_steps` 与默认路由配置不一致
- **现状**（已核对新仓库与旧仓库 `/home/lhz/code/LLM-KnowledgeArena/configs/methods/`）：
  - `memgpt_agentloop_docqa_qwen25_7b.yaml`（新仓库新增）：`top_k=5, max_steps=10`
  - `memgpt_agentloop_docqa_qwen35_27b.yaml`（新旧仓库均有）：`top_k=5, max_steps=30`
  - `memgpt_agentloop_msrs_story_qwen35_27b.yaml`：又通过 `overrides` 把 `max_steps` 改回 `10`
  - `memgpt_letta.yaml`（LoCoMo / MAB-LME）：`top_k=10, max_steps=30`
  - 且 `code/run.py` 中 `memgpt` 的默认 DocQA/LoCoMo 路由目前指向的是 `*_qwen35_27b.yaml`。
- **上游参考**：上游 Letta 源码 `DEFAULT_MAX_STEPS = 50`（仅作 server 防死循环硬上限），本仓封装层 `methods/memgpt/letta.py:205` 默认值为 `max_steps = 10`。
- **决议**：**统一固定为 `max_steps = 10`**（7B / 27B、DocQA / Memory 一致；**27B 对应结果需按 `max_steps = 10` 重跑**），并同步调整 `run.py` 默认路由。

### 4. Embedder 不一致（`drag` 例外）
- **现状**：绝大多数方法使用 `all-MiniLM-L6-v2`，唯独 `drag`（`configs/experiments/drag_rag.yaml:13`）使用 `intfloat/e5-base-v2`。
- **影响**：`e5-base-v2` 本身检索能力强于 `all-MiniLM-L6-v2`，会引入检索器增益混杂。
- **建议**：在论文/实验说明中明确标注，或重跑时将 DRAG 的 E5 服务也切换为 `all-MiniLM-L6-v2`。

### 5. `top_k` 核对与决议：区分“设计意图”与“实际不一致”

7B 主表（`main_runs.json`）实测去重后平均总检索篇数（`avg_retrieved_docs`）：

| 方法 | 当前 `top_k` | HotpotQA | 2Wiki | NQ-REAR | MSRS-Story | LoCoMo | MAB-LME |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `reasonrag` | DocQA=3 / Mem=3 | 2.87 | 3.82 | 2.71 | 3.90 | 3.52 | 3.53 |
| `search_r1` | DocQA=3 / Mem=3 | 3.70 | 4.50 | 3.13 | 3.86 | 3.38 | 3.37 |
| `stepsearch` | DocQA=3 / Mem=3 | 4.48 | 5.21 | 3.49 | 5.05 | 4.27 | 4.45 |
| `rat` (`max_steps=4`) | DocQA=3 / Mem=10 | 4.56 | 7.37 | 7.17 | **11.38** | **18.50** | **17.52** |

| 方法 / 类别 | DocQA `top_k` | Memory (`locomo`/`mab_lme`) `top_k` | 判定与决议 |
| :--- | :---: | :---: | :--- |
| 经典 RAG & 多数 Memory 方法 | `5`（`rerank_rag`: `10 -> 5`） | `10`（`rerank_rag`: `20 -> 10`） | 基准约定 |
| `rsr` / `rsr_truncate` | `3` | `6` | **设计意图**（面向缩减输入 token 的受控实例），保持不变 |
| `reasonrag` / `search_r1` / `stepsearch` | `3`（每轮） | `3`（每轮） | **DocQA 保持 `top_k=3`**（实测均值 2.7–5.2 篇，与单轮 5 篇持平）；**Memory 侧建议上调至 `5` 或 `6`**（当前仅 3.4–4.5 篇，远低于单轮 10 篇） |
| `rat` | `3`（每步，`max_steps=4`） | `10`（每步，`max_steps=4`） | 当前两侧总检索篇数均偏高；**决议：DocQA 下调至 `top_k=2`（或 `1`），Memory 下调至 `top_k=4` 或 `5`** |
| `ssr` (`memorybank_score_pruning_docqa.yaml`) | **`10`**（仅 `msrs_story` 覆盖为 `5`） | `10` | **疑似配置遗漏**（`memorybank_docqa.yaml` 为 `5`），DocQA 应统一修正为 `5` |
| `raptor` | `0`（按 token 预算动态塞树节点，HotpotQA 实测均值 ~19.7） | `0` | 方法机制决定，需在实验设置中说明 |

---

## 二、MSRS-Story 长答案协议核对

1. **7B 主表（`main_runs.json`）现状**：
   - 核查 22 个方法前 20 题平均字符长度（`291 ~ 1741` 字符），**主表中 22 个方法在 MSRS-Story 上均已使用长答案输出**（并非短答；此前 `rerank_rag` 实测差值来自旧 `20260921` 文件内含两轮 `llm_calls`：首轮短答 + 次轮长答摘要，与当前新单轮长答的 prompt 细节差异）。
2. **当前代码 `answer_max_tokens` 核对**：
   - 统一为 **`1024`**：经典 RAG（4 个）、`raptor`、`rat`、`drag`、`graphrag`、`amem`、`magma`、`mem0`、`mem0_g`、`memgpt`、`memochat`、`memory_r2`、`memorybank`、`memoryos`、`ssr`、`zep`。
   - **例外与决议**：
     - `reasonrag_docqa_msrs_story.yaml`：源码 `methods/reasonrag/reasonrag.py:399-407` 将最终回答与中间推理分离；**决议：最终 `answer_max_tokens` 统一改为 `1024`，中间步骤 `max_generation_tokens` 保留 `2048`**。
     - `search_r1_docqa_msrs_story.yaml` / `stepsearch_docqa_msrs_story.yaml`：单轮生成中 `<think>`、`<search>` 与 `<answer>` 共用 `max_generation_tokens`，**保留 `2048`** 合理。
     - `instructrag`：`min(4096, 4096 - prompt_tokens)`，建议统一收紧。

---

## 三、中低优先级（复现性与工程卫生）

### 6. `temperature` 存在 1 处非零特例
- 全仓其余方法均为 `temperature = 0.0`，唯独 `methods/memoryos/memoryos.py:378` 的 meta-summary 更新硬编码了 `temperature = 0.3`。建议统一为 `0.0`。

### 7. `seed` 未统一透传到 LLM API
- 各入口虽设置了 Python/NumPy/PyTorch `seed=42`，但公共客户端 `utils/llm/local_vllm.py` 调用 OpenAI/vLLM API 时**未传 `seed`**；
- 仅 `methods/drag/run_drag.py:105` 显式传 `seed=2024`，`methods/instructrag/instructrag.py:122` 显式传 `seed=42`。建议在 `LocalVLLMClient` 统一支持并透传 `seed=42`。

### 8. 默认配置残留（已修复部分 + 待清理项）
- **已修复**：四个经典 RAG DocQA YAML（`naive_rag_docqa.yaml`、`rerank_rag_docqa.yaml`、`subquery_rag_docqa.yaml`、`adaptive_rag_docqa.yaml`）中 `default_model` 已从 `./models/Qwen2.5-7B` 改为 `./models/Qwen2.5-7B-Instruct`。
- **待清理**：
  - 四个经典 RAG DocQA YAML 硬编码 `device: cuda:5`（`rerank_rag_docqa.yaml` 还硬编码 `reranker_device: cuda:5`，且 `user.yaml` 未覆盖 `devices.reranker`）；
  - `zep`、`mem0_g`、`rsr` 的部分默认实验 YAML 残留具体机器端口（`8007`/`8008`/`8010`/`7705`）；
  - `configs/experiments/instructrag_suite.example.yaml` 仍为 `/path/to/...` 占位路径。
