# A-MEM Document-QA 变体

本文件记录 `amem_docqa`；原 `amem` conversation-memory 方法及其 LoCoMo/MAB-LME 复现路径不变。通用迁移
原则见 [memory_to_document_qa.md](memory_to_document_qa.md)。

## 实现与隔离

- 实现：`src/ragbench/methods/memory/amem_document_qa.py:AMemDocumentQAMethod`；
- 配置：`configs/methods/amem_docqa.yaml`；
- runner：`scripts/run_document_qa_memory.py`。

每题的 documents 转为中性 `role=document` notes，保留 title/source metadata，不伪造 speaker、用户偏好或事件时间。
每个 QA sample 都创建新的 A-MEM memory system，不能跨题继承 notes。

## Answer protocol

最终 answer 对齐 main 分支 Naive RAG：`top_k=5`、`temperature=0`、`max_tokens=128` 与
`system + Context / Question / Answer` QA prompt。A-MEM 的 dense note retrieval 与可选 link expansion 仍按方法自身
配置执行。

## Ingestion 语义

A-MEM 上游的首个 LLM 调用为 generic `Content for analysis` → `KEYWORDS / CONTEXT / TAGS`，后续 evolve prompts
只处理 notes 与邻居，并未假设 user/assistant conversation 或 user profile。因此 DocQA 变体不需要、也不应为了表面
统一而改动 third-party A-MEM prompt；标题与来源由 adapter 的文档内容和 metadata 保留。

## 结果状态

2026-08-17 的旧 A-MEM DocQA 队列在完成前已中断，且使用旧 `top_k=10` / answer prompt；partial artifact 不作为
正式结果。应按当前对齐配置重跑。
