#!/usr/bin/env bash
set -euo pipefail

export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:?SERVED_MODEL_NAME is required}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
DTYPE="${DTYPE:-bfloat16}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}"
REASONING_PARSER="${REASONING_PARSER:-}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-}"
VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-}"
VLLM_WORKER_CLS="${VLLM_WORKER_CLS:-}"

EXTRA_ARGS=()
if [[ "$TRUST_REMOTE_CODE" == "1" ]]; then
  EXTRA_ARGS+=(--trust-remote-code)
fi
if [[ -n "$REASONING_PARSER" ]]; then
  EXTRA_ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi
if [[ -n "$KV_CACHE_DTYPE" ]]; then
  EXTRA_ARGS+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
fi
if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
  EXTRA_ARGS+=(--language-model-only)
fi
if [[ -n "$VLLM_EXTRA_ARGS" ]]; then
  read -r -a USER_EXTRA_ARGS <<<"$VLLM_EXTRA_ARGS"
  EXTRA_ARGS+=("${USER_EXTRA_ARGS[@]}")
fi
if [[ -n "$VLLM_MAX_NUM_SEQS" ]]; then
  EXTRA_ARGS+=(--max-num-seqs "$VLLM_MAX_NUM_SEQS")
fi
if [[ -n "$VLLM_GPU_MEMORY_UTILIZATION" ]]; then
  EXTRA_ARGS+=(--gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
fi
if [[ -n "$VLLM_MAX_NUM_BATCHED_TOKENS" ]]; then
  EXTRA_ARGS+=(--max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS")
fi
if [[ -n "$VLLM_WORKER_CLS" ]]; then
  EXTRA_ARGS+=(--worker-cls "$VLLM_WORKER_CLS")
fi

SERVER_COMMAND=(python -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH")
if [[ "${VLLM_USE_RUST_FRONTEND:-0}" == "1" ]]; then
  SERVER_COMMAND=(python -m vllm.entrypoints.cli.main serve "$MODEL_PATH")
fi

"${SERVER_COMMAND[@]}" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --dtype "$DTYPE" \
  --enable-auto-tool-choice \
  --tool-call-parser "$TOOL_CALL_PARSER" \
  "${EXTRA_ARGS[@]}"
