# export VLLM_USE_V1=0
CUDA_VISIBLE_DEVICES=5 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct \
    --port 8002 \
    --host 0.0.0.0