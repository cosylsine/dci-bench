#!/usr/bin/env bash
# Qwen Lite/Full unbudgeted run on four RTX 5090 GPUs. Default: plan only.
set -Eeuo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
BENCH_ENV=/mnt/afs/250010100/miniconda/envs/dci-bench
SERVING_ENV="${SERVING_ENV:-/mnt/afs/250010100/miniconda/envs/dci-vllm-minicpm5}"
BENCH_PY="$BENCH_ENV/bin/python"
SERVING_PY="$SERVING_ENV/bin/python"
SUITE="${BENCHMARK_SUITE:-/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1}"

FULL=0
MODEL_KEY=Qwen3.8-27B
MODE=run
SPLIT=''
SPLIT_SET=0
TASK_ARGS=()
TASK_VALUES=()
REQUESTED_RUN_DIR=''
RESUME_RUN=''
while (( $# )); do
  arg="$1"
  shift
  case "$arg" in
    --model)
      (( $# )) || { echo '--model requires Qwen3.8-27B or Qwen3.6-35B-A3B' >&2; exit 2; }
      case "$1" in
        Qwen3.8-27B|Qwen3.6-35B-A3B) MODEL_KEY="$1" ;;
        *) echo 'Unsupported Qwen model preset' >&2; exit 2 ;;
      esac
      shift ;;
    --full)
      [[ "$SPLIT_SET" == 0 ]] || { echo '--full cannot be combined with --split' >&2; exit 2; }
      FULL=1 ;;
    --split)
      (( $# )) || { echo '--split requires smoke, dev or test' >&2; exit 2; }
      [[ "$FULL" == 0 && "$SPLIT_SET" == 0 ]] || { echo '--split cannot be repeated or combined with --full' >&2; exit 2; }
      case "$1" in smoke|dev|test) SPLIT="$1" ;; *) echo '--split must be smoke, dev or test' >&2; exit 2 ;; esac
      SPLIT_SET=1
      shift ;;
    --tasks|--task)
      TASK_ARGS+=("$arg")
      task_count=0
      while (( $# )) && [[ "$1" != -* ]]; do
        TASK_ARGS+=("$1")
        TASK_VALUES+=("$1")
        task_count=$((task_count + 1))
        shift
      done
      (( task_count > 0 )) || { echo "$arg requires at least one task" >&2; exit 2; }
      ;;
    --run-dir|--resume-run)
      (( $# )) || { echo "$arg requires a directory" >&2; exit 2; }
      if [[ "$arg" == --run-dir ]]; then REQUESTED_RUN_DIR="$1"; else RESUME_RUN="$1"; fi
      shift ;;
    --token-budget)
      echo '--token-budget was removed for unbudgeted document evaluation' >&2
      exit 2 ;;
    --preflight-only|--serving-smoke-only)
      [[ "$MODE" == run ]] || { echo 'Choose one diagnostic mode' >&2; exit 2; }
      MODE="$arg" ;;
    *) echo 'Usage: DRY_RUN=0 bash scripts/launch_benchmark20_qwen38_5090.sh [--model Qwen3.8-27B|Qwen3.6-35B-A3B] [--full | --split smoke|dev|test] [--tasks TASK [...]] [--run-dir DIR | --resume-run DIR] [--preflight-only|--serving-smoke-only]' >&2; exit 2 ;;
  esac
done
if [[ "$FULL" == 1 ]]; then
  SPLIT=test
else
  SPLIT="${SPLIT:-smoke}"
fi
if [[ -n "${DCI_DOCUMENT_TOKEN_BUDGET+x}" ]]; then
  echo 'DCI_DOCUMENT_TOKEN_BUDGET was removed for unbudgeted document evaluation' >&2
  exit 2
fi
if [[ -n "$RESUME_RUN" ]]; then
  [[ -z "$REQUESTED_RUN_DIR" && "$MODE" == run ]] || {
    echo '--resume-run cannot be combined with --run-dir or diagnostics' >&2
    exit 2
  }
fi
CONCURRENCY="${CONCURRENCY:-4}"
case "$CONCURRENCY" in 4|8|16) ;; *) echo 'CONCURRENCY must be 4, 8 or 16' >&2; exit 2 ;; esac
PREFLIGHT_CONCURRENCY="${PREFLIGHT_CONCURRENCY:-4}"
case "$PREFLIGHT_CONCURRENCY" in 1|2|4|8|16) ;; *) echo 'PREFLIGHT_CONCURRENCY must be 1, 2, 4, 8 or 16' >&2; exit 2 ;; esac
INSPECT_PREFLIGHT_TIMEOUT_SECONDS="${INSPECT_PREFLIGHT_TIMEOUT_SECONDS:-600}"
if [[ ! "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo 'INSPECT_PREFLIGHT_TIMEOUT_SECONDS must be a positive integer' >&2
  exit 2
fi

export PATH="$BENCH_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$BENCH_ENV/lib"
export PYTHONPATH="$REPO_DIR" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TSX_DISABLE_CACHE=1
export DCI_EVALUATION_TRACK=document
unset DCI_PROTOCOL_PROFILE DCI_PROTOCOL_CONTRACT_SHA256 DCI_CODE_RUNTIME_CONTRACT
unset PYTHONHOME NODE_PATH NODE_OPTIONS KV_CACHE_DTYPE VLLM_NVFP4_GEMM_BACKEND
export NODE_OPTIONS="--import $REPO_DIR/scripts/node_bridge_fetch_timeout.mjs"
export NO_PROXY="${NO_PROXY:-},localhost,127.0.0.1,::1"
export no_proxy="$NO_PROXY"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MODEL_PATH=/mnt/afs2/202610/Qwen3.8-27B
if [[ "$MODEL_KEY" == Qwen3.6-35B-A3B ]]; then
  export MODEL_PATH=/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Qwen3.6-35B-A3B
fi
export SERVED_MODEL_NAME="$MODEL_KEY"
export TENSOR_PARALLEL_SIZE=4 MAX_MODEL_LEN=65536 DTYPE=bfloat16
export TOOL_CALL_PARSER=qwen3_coder REASONING_PARSER=qwen3 LANGUAGE_MODEL_ONLY=1
export VLLM_HOST=127.0.0.1 VLLM_PORT="${VLLM_PORT:-29099}"
export VLLM_MAX_NUM_SEQS="$CONCURRENCY" VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"
export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE="${VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE:-32}"
# Qwen's GDN layers require aligned state checkpoints for prefix reuse.
if [[ -z "${VLLM_EXTRA_ARGS:-}" ]]; then
  if [[ "$VLLM_ENFORCE_EAGER" == 1 ]]; then
    export VLLM_EXTRA_ARGS='--enforce-eager --enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill'
  else
    export VLLM_EXTRA_ARGS="--enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill --max-cudagraph-capture-size $VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE"
  fi
fi
unset VLLM_WORKER_CLS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset DCI_DOCUMENT_TOKEN_BUDGET
BRIDGE_PORT="${BRIDGE_PORT:-29131}"

[[ -x "$BENCH_PY" && -x "$SERVING_PY" && -f "$MODEL_PATH/config.json" ]]
runner=("$BENCH_PY" scripts/run_benchmark_v2.py --suite "$SUITE" --model "$MODEL_KEY"
        --concurrency "$CONCURRENCY" --bridge-port "$BRIDGE_PORT")
runner+=("${TASK_ARGS[@]}")
runtime_args=()
if [[ -n "${DCI_RUNTIME_CONFIG:-}" ]]; then
  DCI_RUNTIME_CONFIG="$(realpath -e -- "$DCI_RUNTIME_CONFIG")"
  export DCI_RUNTIME_CONFIG DCI_BENCH_PYTHON="$BENCH_PY"
  runtime_args=(--runtime-config "$DCI_RUNTIME_CONFIG")
  runner+=("${runtime_args[@]}")
fi
RUN_KIND="$SPLIT"
if [[ "$FULL" == 1 ]]; then
  RUN_KIND=full
fi
TASK_LABEL=all
if (( ${#TASK_VALUES[@]} )); then TASK_LABEL="${TASK_VALUES[*]}"; fi
printf '[benchmark20] split=%s tasks=%s; unbudgeted\n' "$SPLIT" "$TASK_LABEL"
printf '[benchmark20] TP=4 BF16; context=65536; concurrency=%s; preflight_concurrency=%s\n' "$CONCURRENCY" "$PREFLIGHT_CONCURRENCY"
printf '[benchmark20] enable_prefix_caching=true; mamba_cache_mode=align\n'
if [[ "${DRY_RUN:-1}" != 0 && "$MODE" != --preflight-only ]]; then
  "${runner[@]}" --split "$SPLIT"
  exit 0
fi

RUN_ROOT="$REPO_DIR/results/$MODEL_KEY/benchmark-v2-$RUN_KIND-runs"
mkdir -p "$RUN_ROOT"
if [[ -n "$RESUME_RUN" ]]; then
  RUN_DIR="$(realpath -e -- "$RESUME_RUN")"
  [[ -d "$RUN_DIR" ]] || { echo 'Resume directory does not exist' >&2; exit 2; }
  mkdir -p "$RUN_DIR/resume-attempts"
  ATTEMPT_DIR="$(mktemp -d "$RUN_DIR/resume-attempts/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
else
  if [[ -n "$REQUESTED_RUN_DIR" ]]; then
    RUN_DIR="$(realpath -m -- "$REQUESTED_RUN_DIR")"
    mkdir -p "$(dirname -- "$RUN_DIR")"
    mkdir -- "$RUN_DIR" # Refuse to overwrite an existing run; use --resume-run.
  else
    RUN_DIR="$(mktemp -d "$RUN_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
  fi
  ATTEMPT_DIR="$RUN_DIR"
fi
export RUN_DIR
exec > >(tee "$ATTEMPT_DIR/launcher.log") 2>&1
printf '[benchmark20] output=%s\n' "$RUN_DIR"
printf '[benchmark20] attempt=%s\n' "$ATTEMPT_DIR"
printf '[benchmark20] concurrency=%s; preflight_concurrency=%s; inspect_preflight_timeout_seconds=%s\n' \
  "$CONCURRENCY" "$PREFLIGHT_CONCURRENCY" "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS"
printf '[benchmark20] vllm_extra_args=%s; gpu_memory_utilization=%s; max_num_batched_tokens=%s\n' \
  "$VLLM_EXTRA_ARGS" "$VLLM_GPU_MEMORY_UTILIZATION" "$VLLM_MAX_NUM_BATCHED_TOKENS"
printf '[benchmark20] NODE_OPTIONS=%s\n' "$NODE_OPTIONS"

# Host dependencies, Frozen preparation, and data/bridge checks are one
# agent-preparation block. Serving-only retains its pure service-diagnostic
# semantics and skips the entire block.
if [[ "$MODE" != --serving-smoke-only ]]; then
  DRY_RUN=0 bash scripts/ensure_pool_smoke_tools.sh
  if [[ -n "${DCI_RUNTIME_CONFIG:-}" ]]; then
    export DCI_FROZEN_RUNTIME_PROBE_OUTPUT="$ATTEMPT_DIR/frozen-runtime-preflight.json"
    DRY_RUN=0 bash scripts/prepare_frozen_runtime.sh
  fi
  if [[ -n "$RESUME_RUN" ]]; then
    DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/check_benchmark20_resume.py --run "$RUN_DIR" --suite "$SUITE" \
      --concurrency "$CONCURRENCY" "${runtime_args[@]}" --split "$SPLIT" --model-key "$MODEL_KEY" \
      "${TASK_ARGS[@]}"
  fi
  # Check data and the actual node sandbox before loading any model weights.
  "${runner[@]}" --split "$SPLIT" --preflight-only \
    --preflight-concurrency "$PREFLIGHT_CONCURRENCY" --output "$ATTEMPT_DIR/data-preflight-$SPLIT"
  "$BENCH_PY" - "$ATTEMPT_DIR" <<'PY'
from pathlib import Path
import sys
from scripts.inspect_local_runtime import prepare
prepare(Path(sys.argv[1]) / 'sandbox-tools')
PY
  # This generic transport probe has no pool metadata. Use its default profile;
  # run_benchmark_v2 selects Lite/Full with verified candidate IDs for real tasks.
  "$BENCH_PY" scripts/check_inspect_parallel.py \
    --runtime "$REPO_DIR" --tools-directory "$ATTEMPT_DIR/sandbox-tools" \
    --output "$ATTEMPT_DIR/sandbox-preflight" --max-concurrency "$CONCURRENCY" \
    --sample-timeout-seconds "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS" "${runtime_args[@]}"
  if [[ "$MODE" == --preflight-only ]]; then
    echo '[benchmark20] CPU data and sandbox preflight passed; no GPU/model calls.'
    exit 0
  fi
fi

# Preserve the serving environment separately from the benchmark interpreter.
serving=(env PATH="$SERVING_ENV/bin:$PATH" LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu)
VLLM_VERSION="$("${serving[@]}" "$SERVING_PY" -c 'from importlib.metadata import version; print(version("vllm"))')"
if [[ "$VLLM_VERSION" == "0.17.0" ]]; then
  export VLLM_WORKER_CLS=dci_bench.backends.vllm_gdn_worker.GDNWarmupWorker
else
  unset VLLM_WORKER_CLS
fi
printf '[benchmark20] vllm_version=%s; worker=%s\n' "$VLLM_VERSION" "${VLLM_WORKER_CLS:-upstream}"
"${serving[@]}" "$SERVING_PY" scripts/harness_pilot_runtime.py --output "$ATTEMPT_DIR/runtime.json"
"$BENCH_PY" - "$ATTEMPT_DIR/runtime.json" "$VLLM_PORT" "$BRIDGE_PORT" "$CONCURRENCY" <<'PY'
import json, socket, sys
runtime = json.load(open(sys.argv[1]))
gpus = runtime['cuda']['gpus']
if len(gpus) != 4 or any('5090' not in g['name'] or g['capability'] != [12, 0] for g in gpus):
    raise SystemExit('This launcher requires exactly four visible RTX 5090 / sm120 GPUs')
ports = [int(sys.argv[2]), *range(int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4]))]
if len(set(ports)) != len(ports):
    raise SystemExit('Model and bridge ports overlap')
for port in ports:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
PY
# Compile and execute the failing GDN kernels before reading model weights.
# This separate probe does not populate the worker's in-process autotune cache;
# GDNWarmupWorker repeats warmup inside profiling before KV cache allocation.
"${serving[@]}" "$SERVING_PY" scripts/check_gdn_kernels.py \
  --model-config "$MODEL_PATH/config.json" --tensor-parallel-size 4 \
  --output "$ATTEMPT_DIR/gdn-kernel-preflight.json"
if [[ -n "$RESUME_RUN" && -f "$RUN_DIR/backend.json" ]]; then
  DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/check_benchmark20_resume.py --run "$RUN_DIR" --suite "$SUITE" \
    --concurrency "$CONCURRENCY" "${runtime_args[@]}" --split "$SPLIT" --model-key "$MODEL_KEY" \
    "${TASK_ARGS[@]}" \
    --serving-version "$VLLM_VERSION"
else
  manifest_gen_args=()
  [[ -n "${DCI_TEMPERATURE:-}" ]] && manifest_gen_args+=(--temperature "$DCI_TEMPERATURE")
  [[ -n "${DCI_TOP_P:-}" ]] && manifest_gen_args+=(--top-p "$DCI_TOP_P")
  [[ -n "${DCI_TOP_K:-}" ]] && manifest_gen_args+=(--top-k "$DCI_TOP_K")
  [[ -n "${DCI_PRESENCE_PENALTY:-}" ]] && manifest_gen_args+=(--presence-penalty "$DCI_PRESENCE_PENALTY")
  [[ -n "${DCI_REASONING_EFFORT:-}" ]] && manifest_gen_args+=(--reasoning-effort "$DCI_REASONING_EFFORT")
  if [[ "${DCI_ENABLE_THINKING:-}" == "1" || "${DCI_ENABLE_THINKING:-}" == "true" ]]; then
    manifest_gen_args+=(--enable-thinking)
  elif [[ "${DCI_ENABLE_THINKING:-}" == "0" || "${DCI_ENABLE_THINKING:-}" == "false" ]]; then
    manifest_gen_args+=(--no-enable-thinking)
  fi
  if [[ "${DCI_PARALLEL_TOOL_CALLS:-}" == "1" || "${DCI_PARALLEL_TOOL_CALLS:-}" == "true" ]]; then
    manifest_gen_args+=(--parallel-tool-calls)
  elif [[ "${DCI_PARALLEL_TOOL_CALLS:-}" == "0" || "${DCI_PARALLEL_TOOL_CALLS:-}" == "false" ]]; then
    manifest_gen_args+=(--no-parallel-tool-calls)
  fi
  DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" -m dci_bench.backends.manifest \
    --output "$RUN_DIR/backend.json" --model-key "$MODEL_KEY" --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" --base-url "http://127.0.0.1:$VLLM_PORT/v1" \
    --vllm-version "$VLLM_VERSION" --tool-call-parser "$TOOL_CALL_PARSER" \
    --reasoning-parser "$REASONING_PARSER" --language-model-only --sampling-backend auto \
    --tensor-parallel-size 4 --context-length 65536 --dtype bfloat16 \
    --max-num-seqs "$CONCURRENCY" --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --enable-prefix-caching --mamba-cache-mode align \
    "${manifest_gen_args[@]}" \
    --runtime-info "$ATTEMPT_DIR/runtime.json"
fi

SERVER_PID=''
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
setsid "${serving[@]}" bash scripts/serve_vllm_qwen38.sh > "$ATTEMPT_DIR/server.log" 2>&1 &
SERVER_PID=$!
ready=0
for ((attempt=0; attempt<360; attempt++)); do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo 'vLLM exited; inspect server.log'; exit 1; }
  if curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$VLLM_PORT/v1/models" \
       -o "$ATTEMPT_DIR/models.json" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 5
done
[[ "$ready" == 1 ]] || { echo 'vLLM startup timed out; inspect server.log'; exit 1; }
"$BENCH_PY" - "$ATTEMPT_DIR/models.json" "$SERVED_MODEL_NAME" <<'PY'
import json, sys
assert sys.argv[2] in [row['id'] for row in json.load(open(sys.argv[1]))['data']]
PY
DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/harness_pilot_warmup.py \
  --base-url "http://127.0.0.1:$VLLM_PORT/v1" --model "$SERVED_MODEL_NAME" \
  --output "$ATTEMPT_DIR/warmup.json" --concurrency "$CONCURRENCY" --deadline-seconds 600 --http-timeout-seconds 600 \
  --backend-manifest "$RUN_DIR/backend.json"
if [[ "$MODE" == --serving-smoke-only ]]; then
  echo '[benchmark20] Serving smoke passed: model loaded and synthetic protocol requests passed; benchmark not executed.'
  exit 0
fi
DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/check_model_harness.py \
  --backend-manifest "$RUN_DIR/backend.json" --output "$ATTEMPT_DIR/model-harness-smoke" \
  --concurrency "$CONCURRENCY" --bridge-port "$BRIDGE_PORT" \
  --sample-timeout-seconds "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS" "${runtime_args[@]}"
resume_args=()
if [[ -n "$RESUME_RUN" && -d "$RUN_DIR/$SPLIT" ]]; then resume_args=(--resume); fi
"${runner[@]}" --split "$SPLIT" \
  --backend-manifest "$RUN_DIR/backend.json" --execute --output "$RUN_DIR/$SPLIT" "${resume_args[@]}"
printf '[benchmark20] Finished; inspect %s/%s/summary.json for completed/valid counts.\n' "$RUN_DIR" "$SPLIT"
