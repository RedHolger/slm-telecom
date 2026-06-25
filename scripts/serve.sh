#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-./models/finetuned/qwen3-32b-grpo}"
HOST="${VLLM_HOST:-0.0.0.0}"
PORT="${VLLM_PORT:-8000}"
TP_SIZE="${VLLM_TP_SIZE:-2}"
MAX_LEN="${VLLM_MAX_LEN:-4096}"

echo "Starting vLLM server..."
echo "  Model: $MODEL_PATH"
echo "  Host: $HOST:$PORT"
echo "  Tensor Parallel: $TP_SIZE"
echo "  Max Length: $MAX_LEN"

vllm serve "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --max-model-len "$MAX_LEN" \
    --trust-remote-code \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching
