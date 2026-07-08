#!/usr/bin/env bash

source /home/lhz/code/LLM-KnowledgeArena/.venv-local-llm/bin/activate

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-72B-Instruct \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 3 \
    --port 8010 \
    --host 0.0.0.0
