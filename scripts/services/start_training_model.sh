#!/usr/bin/env bash
set -euo pipefail

# Shared vLLM template for ReasonRAG, Search-R1, StepSearch and Memory-R2.
# Usage: bash scripts/services/start_training_model.sh <checkpoint> <served-model-name> <port>
# Set CUDA_VISIBLE_DEVICES and PYTHON_BIN for the local machine if needed.
# Memory-R2 can require separate manager and answer-agent services: start each
# checkpoint separately and configure both model names and endpoints.
if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <checkpoint> <served-model-name> <port>" >&2
  exit 2
fi

exec "${PYTHON_BIN:-python}" -m vllm.entrypoints.openai.api_server \
  --model "$1" \
  --served-model-name "$2" \
  --port "$3" \
  --host 0.0.0.0 \
  --max-model-len 32768
