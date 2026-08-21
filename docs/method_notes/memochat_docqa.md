# MemoChat Document-QA 变体

本文记录独立的 `memochat_docqa`。原有 `memochat` conversation-memory adapter 不修改，LoCoMo/MAB-LME 的
复现路径与 prompt 保持不变。通用适配原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 适配判断

MemoChat 的核心机制并不要求 personal conversation：recent buffer、topic segmentation、topic memory、topic
selection、fallback retrieval 和 recent evidence 都可以作用于一题的 reference documents。因此本变体复用这些
机制，只替换 conversation 语义层。

它没有独立的 user profile、assistant knowledge 或 personality extraction 分支；本次不需要额外禁用高层画像。

## 具体替换

- 每个 QA sample 创建独立 runtime；每个 source document 作为一个输入单元，source id 为原始 document id。
- 输入格式改为 `Title + Source + document text`，不伪造 speaker、timestamp 或 dialog id。
- topic segmentation prompt 将 `Task Conversation` / user-bot / chat range 改为 reference documents、文档序号范围和
  factual topic；summary 保留实体、日期、数字、关系及限定条件。
- topic selection 保留 MemoChat 的 option-number 输出协议，仅改为从 reference-document topics 中选择。
- recent buffer 仍保留，作为尚未归纳的 recent documents；它不表示连续对话。
- 最终回答使用统一的 `DOCUMENT_QA_SYSTEM_PROMPT` 与 `DOCUMENT_QA_ANSWER_PROMPT`，不再提示 two speakers、User
  Input、timestamps 或 dialog IDs。
- `retrieved_docs` 仍记录 topic summary、topic documents、recent documents，并保留 `source_ids` provenance。

不修改 `src/ragbench/methods/memory/memochat.py`，不修改第三方代码。

## 参数与长度

当前配置沿用已验证的 Qwen2.5-7B MemoChat 参数：topic summary / selection 的内部温度与 token 上限保持原值，
DocQA 只新增 `top_k=5` 和 `ingest_document_token_budget=28000`。后者使用目标模型 tokenizer 约束单篇渲染文档，
并将截断 source id、原始 token 数和发送 token 数写入 trace；它不声称精确覆盖 MemoChat 私有 prompt。

`memory_context_window=32768` 是 Qwen2.5-7B 的当前实验设置；换模型时应在 experiment/method variant 中单独调整，
不能将它视为所有模型的固定值。

## 验证与正式命令

先用 HotpotQA、TriviaQA 各做有文档、空 context、较长文档 smoke，检查 topic 输出、fallback、answer 和 source ids。
正式协议与 main RAG 对齐：每个数据集前 1,000 题、`top_k=5`、回答 `temperature=0`、`max_tokens=128`，结果写入
`/raid5/zhiyangli/LLM-KnowledgeArena-Results`。正式运行应串行使用一个 LLM 端口：

```bash
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_hotpotqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1 && \
.venv-amem/bin/python scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_triviaqa.yaml --output-dir "$R" --llm-base-url http://localhost:8008/v1
```

本轮正式队列使用 `docqa-formal:memochat-8008-n1000`，不手动指定 run ID；实际 run ID 会自动包含
`memochat_docqa`、数据集名、模型名、`n1000`、`seed42` 和 `top5`。

### 2WikiMultihopQA dev（n1000）

2Wiki 每题独立 ingest 10 篇 Wikipedia paragraphs，dataset YAML 固定 dev 前 1,000 题。本次位于 8006 队列，
在 A-MEM 后、Letta 前运行：

```bash
.venv-amem/bin/python -u scripts/run_document_qa_memory.py --config configs/experiments/memochat_docqa_twowikimultihopqa.yaml --output-dir "$R" --llm-base-url http://localhost:8006/v1
```
