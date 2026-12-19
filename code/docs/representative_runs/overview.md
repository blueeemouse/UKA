# 代表性运行验证：范围与说明

基于重构后的 `code/` 目录架构、vendored `code/methods/*/src/` 源码以及全新创建的 `/raid5/lhz/venvs/UKA/.venv-*` 虚拟环境，使用 `Qwen2.5-7B-Instruct`（远端 vLLM 服务）完成以下 6 组代表性运行，用于验证新架构与新环境的端到端复现性：

| 类别 | 方法 | Benchmark | 覆盖范围 | 验证重点 |
|---|---|---|---|---|
| 全量回归 | `naive_rag` | `2wikimultihopqa` | dev 集前 1,000 题（全量） | 经典 RAG 独立入口 + 逐题语料 |
| 全量回归 | `naive_rag` | `nq_rear` | 1,000 题，共享语料 9,633 条 passage（全量） | 经典 RAG 独立入口 + `prepare_shared` 共享语料 |
| 全量回归 | `adaptive_rag` | `locomo` | C1–C4，10 段对话共 1,540 题（全量） | 经典 RAG Memory 入口 + 动态多步检索 |
| 全量回归 | `rerank_rag` | `msrs_story` | 260 题，共享章节语料（全量） | 本地 `bge-reranker-v2-m3` + MSRS 长答案 4-ref |
| 抽样对照 | `raptor` | `hotpotqa` | 前 50 题 | vendored `methods/raptor/src` 建树聚类 + `tiktoken` 缓存 |
| 抽样对照 | `rat` | `hotpotqa` | 前 50 题 | 高级多步迭代改写 RAG 入口 |

各运行与 7B 主表（`docs/manifest/main_runs.json`）的检索重合率及分数对照见[结果对照](comparison.md)。本地预测、trace、配置快照保存在 `results/uka_verify/`（未纳入 Git）。
