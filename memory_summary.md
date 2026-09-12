# Memory 方法结果汇总

结果目录：`/raid5/zhiyangli/LLM-KnowledgeArena-Results`

| 方法 | Benchmark | Run ID | 样本/问题数 | 运行状态 | 主要结果 | 备注 |
|---|---|---|---:|---|---|---|
| MemoryOS | NQ-REAR | `memoryos_docqa__nq_rear__qwen25-7b__full__8007__20260911` | 1000 | 正常，`n_errors=0`，`ingest_errors=0` | EM 17.80%，F1 24.23% | 9633 个 shared passages 完成 ingest，得到 5248 memories；可作为正式结果。 |
| MemoryOS | MAB-LME | `memoryos__mab_lme__qwen25-7b__full__8008__20260911` | 5 / 300 questions | 正常，`ingest_errors=0` | 待单独评估 | 5 个 LongMemEval-S 样本全部完成，prediction 300/300，无空输出或运行错误。 |
| MemoryOS | MSRS-Story | `memoryos_docqa__msrs_story__qwen25-7b__test260__8008__20260911` | 260 | 运行正常，`n_errors=0`，`ingest_errors=0` | EM 0.00%，F1 6.79%，ROUGE-L 4.62% | 结果质量很低：shared-corpus 检索大量返回其它故事的 long-term factual knowledge，且 STM 对所有 query 都是同一个 `the_hoofer_2`；应作为低质量诊断结果，不宜归因于运行失败。 |

## 不纳入正式结果的运行

| 方法 | Benchmark | Run ID | 原因 |
|---|---|---|---|
| MemoryOS | HotpotQA | `memoryos_docqa__hotpotqa__qwen25-7b__full__8007__20260911` | 1000 条中 977 条因 GPU OOM 失败；8007 的 vLLM、并行 MAB-LME 进程和 GPU0 embedding 发生显存竞争。该 run 已清理，不纳入结果表。 |

HotpotQA 的重跑以及后续 GraphRAG-Bench medical/novel 队列使用新的 `20260912` run ID，待完成后再追加。
