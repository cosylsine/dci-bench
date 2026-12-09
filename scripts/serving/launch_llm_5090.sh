#!/usr/bin/env bash
# Unified 4 x RTX 5090 vLLM launcher for registered local LLMs.
# Default is DRY_RUN=1 (plan only). Pass DRY_RUN=0 to launch serving and run evaluation.
set -Eeuo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"
BENCH_ENV="${BENCH_ENV:-/mnt/afs/250010100/miniconda/envs/dci-bench}"
SERVING_ENV="${SERVING_ENV:-}"
BENCH_PY="$BENCH_ENV/bin/python"
SUITE="${BENCHMARK_SUITE:-/mnt/afs2/202611/embedding_models/dci-bench/eval_data/dci_bench_v1}"

export DCI_RUNTIME_CONFIG="${DCI_RUNTIME_CONFIG:-$REPO_DIR/configs/runtime/frozen-debian13.json}"
export DCI_RUNTIME_BUNDLE="${DCI_RUNTIME_BUNDLE:-$REPO_DIR/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar}"

MODEL_KEY=""
TEST_SPLIT=0
MODE=run
SPLIT=""
SPLIT_SET=0
TASK_ARGS=()
TASK_VALUES=()
REQUESTED_RUN_DIR=""
RESUME_RUN=""
while (( $# )); do
  arg="$1"
  shift
  case "$arg" in
    --model)
      (( $# )) || { echo '--model requires a local LLM preset' >&2; exit 2; }
      MODEL_KEY="$1"
      shift ;;
    --test-split)
      [[ "$SPLIT_SET" == 0 ]] || { echo '--test-split cannot be combined with --split' >&2; exit 2; }
      TEST_SPLIT=1 ;;
    --split)
      (( $# )) || { echo '--split requires smoke, dev or test' >&2; exit 2; }
      [[ "$TEST_SPLIT" == 0 && "$SPLIT_SET" == 0 ]] || { echo '--split cannot be repeated or combined with --test-split' >&2; exit 2; }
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
    --preflight-only|--serving-smoke-only)
      [[ "$MODE" == run ]] || { echo 'Choose one diagnostic mode' >&2; exit 2; }
      MODE="$arg" ;;
    *)
      echo "Usage: DRY_RUN=0 bash scripts/serving/launch_llm_5090.sh --model <registered-local-llm> [--test-split | --split smoke|dev|test] [--tasks TASK [...]] [--run-dir DIR | --resume-run DIR] [--preflight-only|--serving-smoke-only]" >&2
      exit 2 ;;
  esac
done

[[ -n "$MODEL_KEY" ]] || { echo '--model is required' >&2; exit 2; }
if [[ "$TEST_SPLIT" == 1 ]]; then
  SPLIT=test
else
  SPLIT="${SPLIT:-smoke}"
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

export PATH="$BENCH_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$BENCH_ENV/lib"
export PYTHONPATH="$REPO_DIR" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TSX_DISABLE_CACHE=1
export DCI_EVALUATION_TRACK=document
unset DCI_PROTOCOL_PROFILE DCI_PROTOCOL_CONTRACT_SHA256 DCI_CODE_RUNTIME_CONTRACT
unset PYTHONHOME NODE_PATH NODE_OPTIONS KV_CACHE_DTYPE VLLM_NVFP4_GEMM_BACKEND
export NODE_OPTIONS="--import $REPO_DIR/scripts/runtime/node_bridge_fetch_timeout.mjs"
export NO_PROXY="${NO_PROXY:-},localhost,127.0.0.1,::1"
export no_proxy="$NO_PROXY"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset DCI_DOCUMENT_TOKEN_BUDGET

# Model identity, parsers and vendor sampling defaults have one source of truth.
# shlex.quote keeps registry strings and explicit environment overrides literal.
model_exports="$("$BENCH_PY" - "$MODEL_KEY" "$SERVING_ENV" <<'PY'
import json
import os
import shlex
import sys
from dci_bench.models.registry import get_model

spec = get_model(sys.argv[1])
if spec.kind != 'local_llm':
    raise SystemExit(f'{spec.name} is not a local LLM')
defaults = spec.defaults
values = {
    'MODEL_KEY': spec.name,
    'SERVED_MODEL_NAME': spec.name,
    'MODEL_PATH': spec.path,
    'SERVING_ENV': sys.argv[2] or spec.serving_env,
    'SERVING_FAMILY': defaults['serving_family'],
    'TOOL_CALL_PARSER': defaults['tool_call_parser'],
    'REASONING_PARSER': defaults.get('reasoning_parser', ''),
    'LANGUAGE_MODEL_ONLY': str(int(defaults.get('language_model_only', False))),
    'TRUST_REMOTE_CODE': str(int(defaults.get('trust_remote_code', False))),
    'MODEL_SERVING_ARGS': defaults.get('vllm_extra_args', ''),
}
if defaults.get('vllm_use_rust_frontend'):
    values['VLLM_USE_RUST_FRONTEND'] = os.environ.get('VLLM_USE_RUST_FRONTEND') or '1'
for key in (
    'temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty',
    'repetition_penalty', 'enable_thinking', 'reasoning_effort',
    'preserve_thinking', 'parallel_tool_calls',
):
    if key in defaults:
        variable = 'DCI_' + key.upper()
        value = defaults[key]
        text = json.dumps(value) if isinstance(value, bool) else str(value)
        values[variable] = os.environ.get(variable) or text
for variable, value in values.items():
    print(f'export {variable}={shlex.quote(value)}')
PY
)"
eval "$model_exports"
SERVING_PY="$SERVING_ENV/bin/python"
if [[ -d "$SERVING_ENV/cuda" ]]; then
  export CUDA_HOME="$SERVING_ENV/cuda" CUDA_PATH="$SERVING_ENV/cuda"
  export PATH="$CUDA_HOME/bin:$PATH"
  export DG_JIT_NVCC_COMPILER="$CUDA_HOME/bin/nvcc"
fi
if [[ -d "$SERVING_ENV/cuda" && -x "$SERVING_ENV/bin/x86_64-conda-linux-gnu-g++" ]]; then
  export CC="$SERVING_ENV/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$SERVING_ENV/bin/x86_64-conda-linux-gnu-g++" CUDAHOSTCXX="$SERVING_ENV/bin/x86_64-conda-linux-gnu-g++"
fi

export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export DTYPE="${DTYPE:-bfloat16}"
export VLLM_HOST=127.0.0.1
export VLLM_MAX_NUM_SEQS="$CONCURRENCY"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.85}"

IS_QWEN_GDN=0
case "$SERVING_FAMILY" in
  gemma4)
    export VLLM_PORT="${VLLM_PORT:-29299}"
    BRIDGE_PORT="${BRIDGE_PORT:-29331}"
    export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-2048}"
    VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-1}"
    ;;
  qwen3)
    export VLLM_PORT="${VLLM_PORT:-29099}"
    BRIDGE_PORT="${BRIDGE_PORT:-29131}"
    export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
    VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
    IS_QWEN_GDN=1
    ;;
  qwen4)
    export VLLM_PORT="${VLLM_PORT:-29099}"
    BRIDGE_PORT="${BRIDGE_PORT:-29131}"
    export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
    VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
    # Rust otherwise times out after 600s, before the launcher's readiness wait.
    export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
    ;;
  minicpm5)
    export VLLM_PORT="${VLLM_PORT:-29499}"
    BRIDGE_PORT="${BRIDGE_PORT:-29531}"
    export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
    # The pinned MiniCPM5 MoE implementation supports breakable CUDA graphs,
    # including the TRITON_ATTN backend used by the 5090 compatibility preset.
    VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
    ;;
  *)
    echo "Unsupported local LLM preset: $MODEL_KEY" >&2
    exit 2 ;;
esac

VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE="${VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE:-32}"
if [[ -z "${VLLM_EXTRA_ARGS:-}" ]]; then
  if [[ "$IS_QWEN_GDN" == 1 ]]; then
    if [[ "$VLLM_ENFORCE_EAGER" == 1 ]]; then
      export VLLM_EXTRA_ARGS='--enforce-eager --enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill'
    else
      export VLLM_EXTRA_ARGS="--enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill --max-cudagraph-capture-size $VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE"
    fi
  else
    if [[ "$VLLM_ENFORCE_EAGER" == 1 ]]; then
      export VLLM_EXTRA_ARGS='--enforce-eager'
    else
      export VLLM_EXTRA_ARGS="--max-cudagraph-capture-size $VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE"
    fi
  fi
fi
if [[ -n "$MODEL_SERVING_ARGS" ]]; then
  # Keep model compatibility defaults when callers add VLLM_EXTRA_ARGS.
  # Explicit caller options come last, so they can override a default.
  export VLLM_EXTRA_ARGS="$MODEL_SERVING_ARGS${VLLM_EXTRA_ARGS:+ $VLLM_EXTRA_ARGS}"
fi
unset VLLM_WORKER_CLS

[[ -x "$BENCH_PY" && -x "$SERVING_PY" ]] || { echo 'Missing benchmark/serving Python environment' >&2; exit 2; }
[[ -f "$MODEL_PATH/config.json" ]] || { echo "Missing model: $MODEL_PATH/config.json" >&2; exit 2; }

runner=("$BENCH_PY" scripts/eval/run_benchmark.py --suite "$SUITE" --model "$SERVED_MODEL_NAME"
        --concurrency "$CONCURRENCY" --bridge-port "$BRIDGE_PORT")
runner+=("${TASK_ARGS[@]}")
runtime_args=()
if [[ -n "${DCI_RUNTIME_CONFIG:-}" && ( "${DRY_RUN:-1}" == 0 || "$MODE" == --preflight-only ) ]]; then
  DCI_RUNTIME_CONFIG="$(realpath -e -- "$DCI_RUNTIME_CONFIG")"
  export DCI_RUNTIME_CONFIG DCI_BENCH_PYTHON="$BENCH_PY"
  runtime_args=(--runtime-config "$DCI_RUNTIME_CONFIG")
  runner+=("${runtime_args[@]}")
fi

if [[ "${DRY_RUN:-1}" != 0 && "$MODE" != --preflight-only ]]; then
  "${runner[@]}" --split "$SPLIT"
  exit 0
fi

serving=(env PATH="$SERVING_ENV/bin:$PATH" LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu)
VLLM_VERSION="$("${serving[@]}" "$SERVING_PY" -c 'from importlib.metadata import version; print(version("vllm"))')"
if [[ "$MODE" != --preflight-only ]]; then
  "${serving[@]}" "$SERVING_PY" - "$MODEL_PATH" <<'PY'
import json
import sys
from pathlib import Path
from vllm import ModelRegistry

architectures = json.loads((Path(sys.argv[1]) / 'config.json').read_text())['architectures']
if not set(architectures).intersection(ModelRegistry.get_supported_archs()):
    raise SystemExit(f'Installed vLLM does not support {architectures}; use SERVING_ENV with the model-card recommended build.')
PY
fi

RUN_ROOT="$REPO_DIR/results/runs/_staging/$MODEL_KEY"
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
    mkdir -- "$RUN_DIR"
  else
    RUN_DIR="$(mktemp -d "$RUN_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
  fi
  ATTEMPT_DIR="$RUN_DIR"
fi
export RUN_DIR
exec > >(tee "$ATTEMPT_DIR/launcher.log") 2>&1
printf '[launch_llm_5090] Serving environment: %s\n' "$SERVING_ENV"
printf '[launch_llm_5090] Extra serving arguments: %s\n' "$VLLM_EXTRA_ARGS"
if [[ -n "${VLLM_ENGINE_READY_TIMEOUT_S:-}" ]]; then
  printf '[launch_llm_5090] Engine readiness timeout: %ss\n' "$VLLM_ENGINE_READY_TIMEOUT_S"
fi

if [[ "$MODE" != --serving-smoke-only ]]; then
  DRY_RUN=0 bash scripts/runtime/ensure_pool_smoke_tools.sh
  if [[ -n "${DCI_RUNTIME_CONFIG:-}" ]]; then
    export DCI_FROZEN_RUNTIME_PROBE_OUTPUT="$ATTEMPT_DIR/frozen-runtime-preflight.json"
    DRY_RUN=0 bash scripts/runtime/prepare_frozen_runtime.sh
  fi
  if [[ -n "$RESUME_RUN" ]]; then
    DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/eval/check_resume.py --run "$RUN_DIR" --suite "$SUITE" \
      --concurrency "$CONCURRENCY" "${runtime_args[@]}" --split "$SPLIT" --model-key "$SERVED_MODEL_NAME" \
      "${TASK_ARGS[@]}"
  fi
  "${runner[@]}" --split "$SPLIT" --preflight-only \
    --preflight-concurrency "$PREFLIGHT_CONCURRENCY" --output "$ATTEMPT_DIR/data-preflight-$SPLIT"
  "$BENCH_PY" - "$ATTEMPT_DIR" <<'PY'
from pathlib import Path
import sys
from scripts.eval.inspect_local_runtime import prepare
prepare(Path(sys.argv[1]) / 'sandbox-tools')
PY
  "$BENCH_PY" scripts/serving/check_inspect_parallel.py \
    --runtime "$REPO_DIR" --tools-directory "$ATTEMPT_DIR/sandbox-tools" \
    --output "$ATTEMPT_DIR/sandbox-preflight" --max-concurrency "$CONCURRENCY" \
    --sample-timeout-seconds "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS" "${runtime_args[@]}"
  if [[ "$MODE" == --preflight-only ]]; then
    echo '[launch_llm_5090] CPU data and sandbox preflight passed; no GPU/model calls.'
    exit 0
  fi
fi

if [[ "$IS_QWEN_GDN" == 1 && "$VLLM_VERSION" == "0.17.0" ]]; then
  export VLLM_WORKER_CLS=dci_bench.backends.vllm_gdn_worker.GDNWarmupWorker
fi

"${serving[@]}" "$SERVING_PY" scripts/serving/capture_serving_runtime.py --output "$ATTEMPT_DIR/runtime.json"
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

if [[ "$IS_QWEN_GDN" == 1 ]]; then
  "${serving[@]}" "$SERVING_PY" scripts/serving/check_gdn_kernels.py \
    --model-config "$MODEL_PATH/config.json" --tensor-parallel-size 4 \
    --output "$ATTEMPT_DIR/gdn-kernel-preflight.json"
fi

if [[ -n "$RESUME_RUN" && -f "$RUN_DIR/backend.json" ]]; then
  DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/eval/check_resume.py --run "$RUN_DIR" --suite "$SUITE" \
    --concurrency "$CONCURRENCY" "${runtime_args[@]}" --split "$SPLIT" --model-key "$SERVED_MODEL_NAME" \
    "${TASK_ARGS[@]}" --serving-version "$VLLM_VERSION"
else
  manifest_gen_args=()
  [[ -n "${DCI_TEMPERATURE:-}" ]] && manifest_gen_args+=(--temperature "$DCI_TEMPERATURE")
  [[ -n "${DCI_TOP_P:-}" ]] && manifest_gen_args+=(--top-p "$DCI_TOP_P")
  [[ -n "${DCI_TOP_K:-}" ]] && manifest_gen_args+=(--top-k "$DCI_TOP_K")
  [[ -n "${DCI_MIN_P:-}" ]] && manifest_gen_args+=(--min-p "$DCI_MIN_P")
  [[ -n "${DCI_PRESENCE_PENALTY:-}" ]] && manifest_gen_args+=(--presence-penalty "$DCI_PRESENCE_PENALTY")
  [[ -n "${DCI_REPETITION_PENALTY:-}" ]] && manifest_gen_args+=(--repetition-penalty "$DCI_REPETITION_PENALTY")
  [[ -n "${DCI_REASONING_EFFORT:-}" ]] && manifest_gen_args+=(--reasoning-effort "$DCI_REASONING_EFFORT")
  for setting in ENABLE_THINKING PRESERVE_THINKING PARALLEL_TOOL_CALLS; do
    variable="DCI_$setting"
    flag="${setting,,}"
    flag="${flag//_/-}"
    case "${!variable:-}" in
      true|1) manifest_gen_args+=("--$flag") ;;
      false|0) manifest_gen_args+=("--no-$flag") ;;
      '') ;;
      *) echo "$variable must be 0, 1, false or true" >&2; exit 2 ;;
    esac
  done
  qwen_manifest_args=()
  [[ "$IS_QWEN_GDN" == 1 ]] && qwen_manifest_args+=(--enable-prefix-caching --mamba-cache-mode align)
  model_manifest_args=()
  [[ "$LANGUAGE_MODEL_ONLY" == 1 ]] && model_manifest_args+=(--language-model-only)
  echo '[launch_llm_5090] Building backend manifest; hashing local weights can take several minutes.'
  DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" -m dci_bench.backends.manifest \
    --output "$RUN_DIR/backend.json" --model-key "$SERVED_MODEL_NAME" --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" --base-url "http://127.0.0.1:$VLLM_PORT/v1" \
    --vllm-version "$VLLM_VERSION" --tool-call-parser "$TOOL_CALL_PARSER" \
    --reasoning-parser "$REASONING_PARSER" --sampling-backend auto \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --context-length "$MAX_MODEL_LEN" --dtype "$DTYPE" \
    --max-num-seqs "$CONCURRENCY" --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    "${qwen_manifest_args[@]}" "${model_manifest_args[@]}" "${manifest_gen_args[@]}" \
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

printf '[launch_llm_5090] Starting vLLM; log: %s/server.log\n' "$ATTEMPT_DIR"
setsid "${serving[@]}" bash scripts/serving/serve_vllm.sh > "$ATTEMPT_DIR/server.log" 2>&1 &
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
DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/serving/warmup_serving.py \
  --base-url "http://127.0.0.1:$VLLM_PORT/v1" --model "$SERVED_MODEL_NAME" \
  --output "$ATTEMPT_DIR/warmup.json" --concurrency "$CONCURRENCY" --deadline-seconds 600 --http-timeout-seconds 600 \
  --backend-manifest "$RUN_DIR/backend.json"
if [[ "$MODE" == --serving-smoke-only ]]; then
  echo '[launch_llm_5090] Serving smoke passed; benchmark not executed.'
  exit 0
fi
DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/serving/check_model_harness.py \
  --backend-manifest "$RUN_DIR/backend.json" --output "$ATTEMPT_DIR/model-harness-smoke" \
  --concurrency "$CONCURRENCY" --bridge-port "$BRIDGE_PORT" \
  --sample-timeout-seconds "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS" "${runtime_args[@]}"
resume_args=()
if [[ -n "$RESUME_RUN" && -f "$RUN_DIR/$SPLIT/launch.json" ]]; then resume_args=(--resume); fi
"${runner[@]}" --split "$SPLIT" \
  --backend-manifest "$RUN_DIR/backend.json" --execute --output "$RUN_DIR/$SPLIT" "${resume_args[@]}"
printf '[launch_llm_5090] Finished; inspect %s/%s/summary.json\n' "$RUN_DIR" "$SPLIT"
