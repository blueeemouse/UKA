# Adaptive RAG 方法笔记

## 来源

- 原始论文: [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity (Jeong et al., NAACL 2024)](https://arxiv.org/abs/2403.14403)
- 原始实现使用 T5 分类器判断复杂度；本实现使用 LLM 做复杂度分类（简化版）。
- 本迁移基于 main 分支 commit `975e27dd` 的实现（`src/ragbench/methods/process/adaptive_rag.py`）。

## 核心思路

对于每个 question，先用 LLM 判断其复杂度（`simple` / `moderate` / `complex`），然后路由到三种策略：

| 分类 | 策略 | 行为 |
|------|------|------|
| `simple` | No-Retrieval | 不检索，直接凭参数知识回答 |
| `moderate` | Single-step | 单次 dense 检索 → 拼接 context → 回答 |
| `complex` | Multi-step iterative | 多步检索：检索 → 提取证据 → 用证据生成新 query → 再检索 → ... |

理想情况下 LLM 能自主判断是否需要检索及程度，但本实现用固定的分类器 prompt 做一次性的路由决策。

## 实现细节

### 分类器

`CLASSIFY_SYSTEM` / `CLASSIFY_TEMPLATE` 做一次性分类判断，`_parse_classification()` 解析输出为 `ComplexityLevel` enum。

若 LLM 输出无法解析，默认 fallback 为 `MODERATE`。

### Single-step（moderate）

与 naive_rag 相同：dense retrieval → 拼接 context → answer。

### Multi-step iterative（complex）

迭代流程（`multi_step_max_steps=2`）：

1. 用原始 question 检索 → 拼接当前累计 docs → 提取证据句（`EVIDENCE_SYSTEM` / `EVIDENCE_TEMPLATE`）
2. 用证据句生成下一个检索 query（`NEXT_QUERY_SYSTEM` / `NEXT_QUERY_TEMPLATE`）
3. 用新 query 再检索 → 追加到累计 docs → 继续提取证据
4. 任一步返回 `[DONE]` 或达到 `multi_step_max_steps` 则终止
5. 用所有不重复 docs 做最终回答

### No-Retrieval（simple）

不检索，直接回答（`NO_RETRIEVAL_SYSTEM` / `NO_RETRIEVAL_TEMPLATE`）。若分类误判（如 memory question 被判为 simple），则答案缺少对话上下文，这属于方法本身的弱点。

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `top_k` | 10 | 单次检索返回文档数 |
| `chunk_mode` | `"paragraph"` | 使用 loader 提供的 turn-level `context_docs` |
| `max_tokens` | 128 | 最终回答最大 token 数 |
| `temperature` | 0.0 | 最终回答温度 |
| `classify_temperature` | 0.0 | 分类器温度 |
| `multi_step_max_steps` | 2 | 多步迭代最大步数 |

## Memory Bench 迁移适配

迁移到 memory benchmark 时做了以下 prompt 适配：

| Prompt | 适配 |
|--------|------|
| `ANSWER_SYSTEM` / `ANSWER_TEMPLATE` | 替换为 memory-aware 版本（与 naive_rag / rerank_rag / subquery_rag 统一使用 `Conversation history context:`） |
| `CLASSIFY_SYSTEM` / `CLASSIFY_TEMPLATE` | `"external information"` → `"conversation history"`；`"document"` → `"conversation turn"`；强调 memory questions 更可能是 MODERATE/COMPLEX |
| `NO_RETRIEVAL_SYSTEM` / `NO_RETRIEVAL_TEMPLATE` | 不改（无 context 输入，纯参数知识回答） |
| `NEXT_QUERY_SYSTEM` / `NEXT_QUERY_TEMPLATE` | 不改（检索 query 规划，不涉及 conversation 语义） |
| `EVIDENCE_SYSTEM` / `EVIDENCE_TEMPLATE` | 不改（从检索文档提取证据，不涉及 conversation 语义） |

## 运行命令

```bash
source .venv/bin/activate

# LOCOMO
python scripts/run_adaptive_rag_locomo.py \
  --config configs/experiments/adaptive_rag_locomo.yaml

# LongMemEval sample100
python scripts/run_adaptive_rag_longmemeval.py \
  --config configs/experiments/adaptive_rag_longmemeval_sample100.yaml

# LongMemEval 全量
python scripts/run_adaptive_rag_longmemeval.py \
  --config configs/experiments/adaptive_rag_longmemeval.yaml
```

## 评估结果

| Benchmark | F1 | EM | BERT_F1 | 运行时间 |
|-----------|-----|------|---------|---------|
| LME sample100 | TBD | TBD | TBD | TBD |
| LME full (500) | TBD | TBD | TBD | TBD |
| LOCOMO | TBD | TBD | TBD | TBD |
