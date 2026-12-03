#!/usr/bin/env bash
# MiniCPM5-2B: frozen positive-count suite, unbudgeted execution, 4 x RTX 5090.
set -Eeuo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
BENCH_ENV="${BENCH_ENV:-/mnt/afs/250010100/miniconda/envs/dci-bench}"
SERVING_ENV="${SERVING_ENV:-/mnt/afs/250010100/miniconda/envs/dci-sglang-minicpm5}"
BENCH_PY="$BENCH_ENV/bin/python"
SERVING_PY="$SERVING_ENV/bin/python"
SUITE="${BENCHMARK_SUITE:-/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1}"

MODE=run
FULL=0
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
    --preflight-only|--serving-smoke-only)
      [[ "$MODE" == run ]] || { echo 'Choose one diagnostic mode' >&2; exit 2; }
      MODE="$arg" ;;
    --token-budget)
      echo '--token-budget was removed for unbudgeted document evaluation' >&2
      exit 2 ;;
    *) echo 'Usage: DRY_RUN=0 bash scripts/launch_benchmark20_minicpm5_5090.sh [--full | --split smoke|dev|test] [--tasks TASK [...]] [--run-dir DIR | --resume-run DIR] [--preflight-only|--serving-smoke-only]' >&2; exit 2 ;;
  esac
done
if [[ "$FULL" == 1 ]]; then
  SPLIT=test
else
  SPLIT="${SPLIT:-dev}"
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
export MODEL_PATH="${MODEL_PATH:-/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/MiniCPM5-2B}" SERVED_MODEL_NAME=MiniCPM5-2B
export TENSOR_PARALLEL_SIZE=4 TP_SIZE=4 CONTEXT_LENGTH=65536 DTYPE=bfloat16
export TOOL_CALL_PARSER=minicpm5 SAMPLING_BACKEND=pytorch
unset REASONING_PARSER VLLM_WORKER_CLS
reasoning_args=()
if [[ "${DCI_ENABLE_THINKING:-}" == 1 || "${DCI_ENABLE_THINKING:-}" == true ]]; then
  # Normalize the model's <think> format for the existing Inspect/Pi bridge.
  export REASONING_PARSER=qwen3
  reasoning_args=(--reasoning-parser "$REASONING_PARSER")
fi
export SGLANG_ENV="$SERVING_ENV" MODEL_KEY=MiniCPM5-2B
export SGLANG_HOST=127.0.0.1 SGLANG_PORT="${SGLANG_PORT:-29299}"
export SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.80}"
export SGLANG_EXTRA_ARGS="--max-running-requests $CONCURRENCY --mem-fraction-static $SGLANG_MEM_FRACTION_STATIC --disable-cuda-graph"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset DCI_DOCUMENT_TOKEN_BUDGET
BRIDGE_PORT="${BRIDGE_PORT:-29331}"

[[ -x "$BENCH_PY" && -x "$SERVING_PY" ]] || { echo 'Missing benchmark/serving Python environment' >&2; exit 2; }
[[ -f "$MODEL_PATH/config.json" ]] || { echo "Missing model: $MODEL_PATH/config.json; set MODEL_PATH" >&2; exit 2; }
export DCI_RUNTIME_CONFIG="${DCI_RUNTIME_CONFIG:-$REPO_DIR/configs/runtime/frozen-debian13.json}"
export DCI_RUNTIME_BUNDLE="${DCI_RUNTIME_BUNDLE:-$REPO_DIR/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar}"
"$BENCH_PY" - "$SUITE" <<'PY_SUITE'
import json
from pathlib import Path
import sys
suite = Path(sys.argv[1])
expected = {
    'version': 'positive-count-1-to-10-v1',
    'min_positive_count': 1, 'max_positive_count': 10,
    'positive_definition': 'canonical_qrel_score_gt_zero',
    'overflow_policy': 'exclude_query_before_sampling',
}
if json.loads((suite / 'config.json').read_text()).get('query_eligibility') != expected:
    raise SystemExit('This launcher requires the frozen positive-count-1-to-10 policy')
PY_SUITE
runner=("$BENCH_PY" scripts/run_benchmark_v2.py --suite "$SUITE" --model "$SERVED_MODEL_NAME"
        --concurrency "$CONCURRENCY" --bridge-port "$BRIDGE_PORT")
runner+=("${TASK_ARGS[@]}")
runtime_args=()
if [[ -n "${DCI_RUNTIME_CONFIG:-}" && ( "${DRY_RUN:-1}" == 0 || "$MODE" == --preflight-only ) ]]; then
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
printf '[minicpm-%s] split=%s tasks=%s; unbudgeted\n' "$RUN_KIND" "$SPLIT" "$TASK_LABEL"
printf '[minicpm-%s] TP=4 BF16; context=65536; concurrency=%s; preflight_concurrency=%s\n' "$RUN_KIND" "$CONCURRENCY" "$PREFLIGHT_CONCURRENCY"
if [[ "${DRY_RUN:-1}" != 0 && "$MODE" != --preflight-only ]]; then
  "${runner[@]}" --split "$SPLIT"
  exit 0
fi

RUN_ROOT="$REPO_DIR/results/MiniCPM5-2B/benchmark-v2-${RUN_KIND}-runs"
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
printf '[minicpm-%s] output=%s\n' "$RUN_KIND" "$RUN_DIR"
printf '[minicpm-%s] attempt=%s\n' "$RUN_KIND" "$ATTEMPT_DIR"
printf '[minicpm-%s] concurrency=%s; preflight_concurrency=%s; inspect_preflight_timeout_seconds=%s\n' "$RUN_KIND" \
  "$CONCURRENCY" "$PREFLIGHT_CONCURRENCY" "$INSPECT_PREFLIGHT_TIMEOUT_SECONDS"
printf '[minicpm-%s] SGLang mem_fraction_static=%s; max_running_requests=%s\n' "$RUN_KIND" \
  "$SGLANG_MEM_FRACTION_STATIC" "$CONCURRENCY"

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
      --concurrency "$CONCURRENCY" "${runtime_args[@]}" \
      --split "$SPLIT" --model-key MiniCPM5-2B "${TASK_ARGS[@]}"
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
    printf '[minicpm-%s] CPU data and sandbox preflight passed; no GPU/model calls.\n' "$RUN_KIND"
    exit 0
  fi
fi

# Preserve the serving environment separately from the benchmark interpreter.
serving=(env PATH="$SERVING_ENV/bin:$PATH" LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu)
"${serving[@]}" "$SERVING_PY" scripts/harness_pilot_runtime.py --output "$ATTEMPT_DIR/runtime.json"
"$BENCH_PY" - "$ATTEMPT_DIR/runtime.json" "$SGLANG_PORT" "$BRIDGE_PORT" "$CONCURRENCY" <<'PY'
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
SGLANG_VERSION="$("${serving[@]}" "$SERVING_PY" -c 'from importlib.metadata import version; print(version("sglang"))')"
if [[ -n "$RESUME_RUN" && -f "$RUN_DIR/backend.json" ]]; then
  DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/check_benchmark20_resume.py --run "$RUN_DIR" --suite "$SUITE" \
    --concurrency "$CONCURRENCY" "${runtime_args[@]}" \
      --split "$SPLIT" --model-key MiniCPM5-2B "${TASK_ARGS[@]}" \
    --serving-version "$SGLANG_VERSION"
else
  manifest_gen_args=()
  [[ -n "${DCI_TEMPERATURE:-}" ]] && manifest_gen_args+=(--temperature "$DCI_TEMPERATURE")
  [[ -n "${DCI_TOP_P:-}" ]] && manifest_gen_args+=(--top-p "$DCI_TOP_P")
  [[ -n "${DCI_TOP_K:-}" ]] && manifest_gen_args+=(--top-k "$DCI_TOP_K")
  [[ -n "${DCI_MIN_P:-}" ]] && manifest_gen_args+=(--min-p "$DCI_MIN_P")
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
    --output "$RUN_DIR/backend.json" --model-key MiniCPM5-2B --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" --base-url "http://127.0.0.1:$SGLANG_PORT/v1" \
    --sglang-version "$SGLANG_VERSION" --tool-call-parser "$TOOL_CALL_PARSER" \
    "${reasoning_args[@]}" \
    --sampling-backend "$SAMPLING_BACKEND" \
    --tensor-parallel-size 4 --context-length 65536 --dtype bfloat16 \
    --max-running-requests "$CONCURRENCY" --mem-fraction-static "$SGLANG_MEM_FRACTION_STATIC" \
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
# Reuse the established MiniCPM SGLang launcher, including its CUDA/C++20
# compiler checks and SGLANG_PORT internal-listener conflict fix.
DCI_PROTOCOL_PROFILE=document-pool-v2-lite \
  BACKEND_MANIFEST_PATH="$RUN_DIR/backend.json" REUSE_BACKEND_MANIFEST=1 \
  BACKEND_BASE_URL="http://127.0.0.1:$SGLANG_PORT/v1" RUN_LOG="$ATTEMPT_DIR/sglang-launch.log" \
  DRY_RUN=0 setsid "${serving[@]}" bash scripts/serve_sglang_minicpm5.sh \
  > "$ATTEMPT_DIR/server.log" 2>&1 &
SERVER_PID=$!
ready=0
for ((attempt=0; attempt<360; attempt++)); do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo 'SGLang exited; inspect server.log'; exit 1; }
  if curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$SGLANG_PORT/v1/models" \
       -o "$ATTEMPT_DIR/models.json" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 5
done
[[ "$ready" == 1 ]] || { echo 'SGLang startup timed out; inspect server.log'; exit 1; }
"$BENCH_PY" - "$ATTEMPT_DIR/models.json" <<'PY'
import json, sys
assert 'MiniCPM5-2B' in [row['id'] for row in json.load(open(sys.argv[1]))['data']]
PY
DCI_PROTOCOL_PROFILE=document-pool-v2-lite "$BENCH_PY" scripts/harness_pilot_warmup.py \
  --base-url "http://127.0.0.1:$SGLANG_PORT/v1" --model "$SERVED_MODEL_NAME" \
  --output "$ATTEMPT_DIR/warmup.json" --concurrency "$CONCURRENCY" --deadline-seconds 600 --http-timeout-seconds 600 \
  --backend-manifest "$RUN_DIR/backend.json"
if [[ "$MODE" == --serving-smoke-only ]]; then
  printf '[minicpm-%s] Serving smoke passed: model loaded and synthetic protocol requests passed; benchmark not executed.\n' "$RUN_KIND"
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
printf '[minicpm-%s] Finished; inspect %s/%s/summary.json for completed/valid counts.\n' "$RUN_KIND" "$RUN_DIR" "$SPLIT"
