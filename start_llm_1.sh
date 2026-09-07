CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m vllm.entrypoints.openai.api_server \
    --model /raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct \
    --host 0.0.0.0 \
    --port 8010 \
    --tensor-parallel-size 8 \