# 代码仓库整理：待确认问题

本文记录仓库整理过程中仍需确认或进一步复现验证的事项。历史脚本已从当前整合版移除时，相关描述仅用于说明旧实验行为，可通过 Git 历史查看。

## 1. DRAG 与 RAPTOR 的共享语料准备流程

针对共享语料的 DocQA（NQ-REAR、GraphRAG-Bench Medical/Novel、MSRS-Story），当前仍对每道题调用一次 `prepare_sample`，未整体移到题目循环外（LoCoMo 与 MAB-LME 按会话只 prepare 一次，不涉及此问题）：

- **DRAG：**每题整理文档、算内容 SHA 并重置计时/调用记录，命中进程内 SHA 缓存时复用 E5 文档向量，不会重复编码。
- **RAPTOR：**每题先按题 ID 校验 manifest，未命中时按语料 SHA 复用共享树缓存，通常不会重复建树。

**当前想法：**与 `main` 原调度一致，暂不改动。待确认是否值得改为“共享语料只准备一次、每题只重置查询状态”（若改动需保留逐题计时/调用记录重置及题目级 manifest 行为，且逐题语料仍逐题准备）。

## 2. ReasonRAG 输入长度与截断

- **现状：**`max_context_tokens=8192`（沿用上游 `generator_max_input_len=8192`）是客户端侧单次生成的输入上限（含问题、已有推理与检索内容，不含 system prompt），超限时保留首尾截去中间；它不会修改 vLLM 服务端的 32768 上下文设置。输出预算另由 `max_generation_tokens` / `answer_max_tokens` 控制（MSRS 均为 2048）。
- **实测：**20260919 的 7B 主实验 trace 中，MSRS-Story 260 题仅有 **8 题**触发过截断，其余 7 个 benchmark（LOCOMO 1540、MAB-LME 300 及 5 个 DocQA 各 1000 题）均为 **0**。
- **当前想法：**触发极少，建议保留 8192，不改历史配置。

## 3. InstructRAG / EFS 配对缓存

历史主表的 IR-FR 和 EFS 会对同题、完全相同的模型请求复用响应。当前整合版保留了 BM25 索引/检索缓存，但未保留这层模型请求响应缓存，各实例独立运行。待确认是否需要恢复配对缓存。

## 4. RAT 的 DocQA `top_k` 统一值

- **已核实：**`main` 历史运行中并非全为 3——仅 **HotpotQA 为 `top_k=3`**（`runs/hotpotqa_four_methods_20260916/worker.py`），**其余 5 个 DocQA 均为 `top_k=5`**（`shared7b_20260912` 与 `reused_rerun_20260916` 均继承 `run_graphrag_bench.py` 默认值 `5`，实测 trace `max_docs` 达 17–20），LoCoMo/MAB-LME 为 `10`。
- **当前想法：**因 RAT 按步**多次检索**（`max_steps=4`），当前 `configs/experiments/rat_rag.yaml` 将全部 DocQA 统一为 `3`。请确认对外复现保留 `3`，还是改为与 5 个历史 DocQA 及其他 RAG 一致的 `5`（或仅 HotpotQA 为 `3`）。

## 5. 环境问题：`conda raptor` 部分包权限限制

[`envs/raptor-main-freeze.txt`](../envs/raptor-main-freeze.txt) 中的版本号**已确认与 `main` 一致**（`dist-info` 可读，包括 `huggingface-hub==0.21.4`、`scikit-learn==1.5.2`）。但这两个包的源码目录属主为 `zhiyangli` 且权限为 `drwx------`，当前账号无法直接 import `sentence_transformers` 和 `umap`（也未另建 `.venv-raptor` 跑过 smoke），请 `main` 作者复核确认即可。
