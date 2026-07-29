# Naive RAG 方法笔记

## MAB LME（7B 正式运行）

```bash
.venv/bin/python scripts/run_naive_rag_longmemeval.py \
    --config configs/experiments/naive_rag_mab_lme.yaml
```

端口：8010，与其它快速方法串行复用。结果输出到 `/raid5/zhiyangli/LLM-KnowledgeArena-Results`，不手动指定 `run_id`。

### MAB-LME 评测

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
bash scripts/eval_memory_predictions.sh --benchmark mab_lme --predictions /raid5/zhiyangli/LLM-KnowledgeArena-Results/predictions/naive_rag__mab_lme__qwen2.5-7b-instruct__seed42__top10__20260728-1041.jsonl --output-dir /raid5/zhiyangli/LLM-KnowledgeArena-Results --simplify --simplify-base-url http://localhost:8006/v1 --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
```
