# 代表性全量运行：范围与说明

使用 Qwen2.5-7B-Instruct，完成 Naive RAG、MemoryBank、MemoChat 在三个 benchmark 上的全量运行：

| Benchmark | 覆盖范围 | 方法 |
|---|---|---|
| LoCoMo | C1–C4，共 1,540 个问题 | Naive RAG、MemoryBank、MemoChat |
| 2Wiki | dev 集前 1,000 个问题 | Naive RAG、MemoryBank、MemoChat |
| NQ-REAR | 1,000 个问题，共享语料 9,633 条 passage | Naive RAG、MemoryBank、MemoChat |

各运行的分数和历史结果对照见[结果对照](comparison.md)。本地预测、trace、配置快照和逐题报告未纳入 Git；如需核查执行细节，需从实验机器取得对应产物。
