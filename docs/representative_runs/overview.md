# 代表性全量运行：范围与说明

这组运行用于检查整合后的统一入口能否完成代表性 benchmark，并观察分数与历史 7B 主表结果是否接近。它是迁移核对记录，不替代论文主结果，也不声称逐项复现了历史运行。

## 运行范围

使用 Qwen2.5-7B-Instruct，完成 Naive RAG、MemoryBank、MemoChat 在三个 benchmark 上的全量运行：

| Benchmark | 覆盖范围 | 方法 |
|---|---|---|
| LoCoMo | C1–C4，共 1,540 个问题 | Naive RAG、MemoryBank、MemoChat |
| 2Wiki | dev 集前 1,000 个问题 | Naive RAG、MemoryBank、MemoChat |
| NQ-REAR | 1,000 个问题，共享语料 9,633 条 passage | Naive RAG、MemoryBank、MemoChat |

各运行的分数和历史结果对照见[结果对照](comparison.md)。本地预测、trace、配置快照和逐题报告未纳入 Git；如需核查执行细节，需从实验机器取得对应产物。

## 评分口径

- LoCoMo 预测先由 Qwen2.5-7B-Instruct 简化，再使用统一 QA scorer 计算 EM/F1。历史预测也按同一 scorer 重算；Naive RAG 的旧主表 LoCoMo 分数使用过另一套评分口径，因此不直接拿原表数字比较。
- 2Wiki 和 NQ-REAR 使用原始预测，由统一 QA scorer 计算 EM/F1。
- 本次与历史结果逐题核对了问题和参考答案；本次预测均非空，记录中没有运行错误。

## 解读范围

这些运行说明整合后的数据加载、方法执行和评估流程可以处理完整代表性数据。分数接近历史结果不代表生成内容、检索过程、运行环境和延迟逐项相同。NQ-REAR 的 MemoChat 主题选择会在模型选择和哈希关键词回退之间切换；回退不是 API 错误，细节见[结果对照](comparison.md)。

后续可以在本目录补充其他方法或 benchmark 的全量运行；新增结果应注明模型、样本范围、评分口径及与历史结果的可比条件。
