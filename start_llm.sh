#!/usr/bin/env bash

CUDA_VISIBLE_DEVICES=1 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
    --port 8000 \
    --host 0.0.0.0
