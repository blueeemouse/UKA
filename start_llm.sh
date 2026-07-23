CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Qwen2.5-14B-Instruct \
    --tensor-parallel-size 2 \
    --port 8010 \
    --host 0.0.0.0