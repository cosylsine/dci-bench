#!/usr/bin/env bash
# Start one TP=4 translation service, resume the prepared jobs, then stop this service.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
SGLANG_PYTHON="${SGLANG_PYTHON:-/mnt/afs/250010100/miniconda/envs/dci-sglang-minicpm5/bin/python}"
CLIENT_PYTHON="${CLIENT_PYTHON:-/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Hy-MT3-30B-A3B}"
OUTPUT="${OUTPUT:-/mnt/afs2/202611/embedding_models/dci-bench/eval_data/enterprise_zh_hymt3_20261202}"
PORT="${PORT:-8020}"
CONCURRENCY="${CONCURRENCY:-8}"
LIMIT="${LIMIT:-0}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-1800}"
MODE="${1:-run}"
if [[ "$MODE" == "--smoke" ]]; then LIMIT=8; fi
if [[ "$MODE" != run && "$MODE" != --smoke && "$MODE" != --dry-run ]]; then
  echo "Usage: bash $0 [--dry-run|--smoke]" >&2
  exit 2
fi
if [[ ! "$STARTUP_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo 'STARTUP_TIMEOUT_SECONDS must be a positive integer.' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Prefer the installed source package over the repository's outer sglang/ namespace.
export PYTHONPATH="$REPO_ROOT/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR="$OUTPUT/runtime-cache/triton"
export TORCH_EXTENSIONS_DIR="$OUTPUT/runtime-cache/torch-extensions"
SERVER=("$SGLANG_PYTHON" -m sglang.launch_server
  --model-path "$MODEL_PATH" --served-model-name Hy-MT3-30B-A3B
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 4 --dtype bfloat16
  --context-length 8192 --mem-fraction-static 0.80 --max-running-requests "$CONCURRENCY"
  --attention-backend triton --moe-runner-backend triton --sampling-backend pytorch
  --disable-cuda-graph --disable-custom-all-reduce --random-seed 42)
CLIENT=("$CLIENT_PYTHON" "$SCRIPT_DIR/translate.py" --output "$OUTPUT"
  --base-url "http://127.0.0.1:$PORT/v1" --concurrency "$CONCURRENCY" --limit "$LIMIT")
printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
printf 'Startup timeout: %s seconds\n' "$STARTUP_TIMEOUT_SECONDS"
printf 'Server: '; printf '%q ' "${SERVER[@]}"; printf '\n'
printf 'Client: '; printf '%q ' "${CLIENT[@]}"; printf '\n'
if [[ "$MODE" == --dry-run ]]; then exit 0; fi

"$CLIENT_PYTHON" "$SCRIPT_DIR/translate.py" --output "$OUTPUT" --validate-only
# Refuse a second launch into the same output directory before reserving GPUs.
mkdir -p "$OUTPUT/logs"
exec 9>"$OUTPUT/launch.lock"
flock -n 9 || { echo "Another launcher is using $OUTPUT" >&2; exit 2; }
RUN_TAG="$(date +%Y%m%d-%H%M%S)-$$"
exec > >(tee -a "$OUTPUT/logs/run-$RUN_TAG.log") 2>&1
nvidia-smi
ps aux | grep -E '[s]glang|[v]llm|[r]un.*eval' || true
if command -v ss >/dev/null 2>&1; then
  ss -tlnp
else
  echo 'ss unavailable; the Python preflight below checks the selected port by binding it.'
fi
GPU_PROCESSES="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name --format=csv,noheader)"
if [[ -n "$GPU_PROCESSES" ]]; then
  printf 'GPU process check did not establish idle devices (active processes or NVML permission issue):\n%s\n' "$GPU_PROCESSES" >&2
  exit 2
fi
"$SGLANG_PYTHON" - "$PORT" "$MODEL_PATH" "$OUTPUT" <<'PY'
import importlib.metadata
import json
from pathlib import Path
import socket
import sys
import torch
import sglang

port, model, output = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
prepared = json.loads((output / 'prepared/manifest.json').read_text())
if model.resolve() != Path(prepared['model_path']).resolve():
    raise SystemExit('MODEL_PATH differs from the prepared translation model')
config = json.loads((model / 'config.json').read_text())
if config['architectures'] != ['HYV3ForCausalLM']:
    raise SystemExit(f"Unexpected model architecture: {config['architectures']}")
model_file = Path(sglang.__file__).parent / 'srt/models/hunyuan_v3.py'
if not model_file.is_file() or 'HYV3ForCausalLM' not in model_file.read_text():
    raise SystemExit('This SGLang installation does not contain HYV3ForCausalLM')
print('Runtime:', {n: importlib.metadata.version(n) for n in ('sglang','torch','transformers')})
print('SGLang model implementation:', model_file)
if torch.cuda.device_count() != 4:
    raise SystemExit('This launch requires exactly four visible GPUs; check CUDA_VISIBLE_DEVICES')
for index in range(4):
    name = torch.cuda.get_device_name(index)
    free, total = torch.cuda.mem_get_info(index)
    print(f'GPU {index}: {name}, free={free / 2**30:.1f} GiB, total={total / 2**30:.1f} GiB')
    if free < total * 0.90:
        raise SystemExit(f'GPU {index} is occupied; leave the existing workload running and retry later')
    if '5090' not in name:
        raise SystemExit(f'This launcher targets 5090 GPUs, found {name}')
with socket.socket() as sock:
    sock.bind(('127.0.0.1', port))
PY

SERVER_PID=''
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    # setsid creates a process group owned by this launch, including TP workers.
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
STARTUP_STARTED=$SECONDS
STARTUP_DEADLINE=$((STARTUP_STARTED + STARTUP_TIMEOUT_SECONDS))
NEXT_PROGRESS=$STARTUP_STARTED
setsid "${SERVER[@]}" >"$OUTPUT/logs/server-$RUN_TAG.log" 2>&1 &
SERVER_PID=$!
echo "Service starting; log: $OUTPUT/logs/server-$RUN_TAG.log"
READY=0
while ((SECONDS < STARTUP_DEADLINE)); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo 'Service exited before becoming ready; last server log lines:' >&2
    tail -n 80 "$OUTPUT/logs/server-$RUN_TAG.log"
    exit 1
  fi
  if curl --noproxy '*' --connect-timeout 2 --max-time 5 --silent --fail \
      "http://127.0.0.1:$PORT/health" >/dev/null; then
    READY=1
    break
  fi
  if ((SECONDS >= NEXT_PROGRESS)); then
    echo "Waiting for service initialization/warmup: $((SECONDS - STARTUP_STARTED))s elapsed (limit ${STARTUP_TIMEOUT_SECONDS}s)."
    NEXT_PROGRESS=$((SECONDS + 30))
  fi
  sleep 2
done
if [[ "$READY" != 1 ]]; then
  echo "Service not ready within ${STARTUP_TIMEOUT_SECONDS}s; inspect $OUTPUT/logs/server-$RUN_TAG.log" >&2
  tail -n 80 "$OUTPUT/logs/server-$RUN_TAG.log"
  exit 1
fi
echo "Service ready after $((SECONDS - STARTUP_STARTED))s."
"${CLIENT[@]}"
