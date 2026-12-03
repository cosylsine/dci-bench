#!/usr/bin/env bash
# One explicitly selected idle GPU; no model service or bridge port is started.
set -Eeuo pipefail
PILOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$PILOT_DIR/../../.." && pwd)"
OUTPUT="$REPO_DIR/results/neuclirtech_zh_pilot_20261201"
PYTHON=/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_kalm451/bin/python
GPU="${PILOT_GPU:?Set PILOT_GPU to one idle GPU index, for example PILOT_GPU=0}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'PILOT_GPU must be one numeric GPU index.' >&2; exit 2; }
mkdir -p "$OUTPUT"
exec 9>"$OUTPUT/kalm-build.lock"
flock -n 9 || { echo 'Another pilot KaLM build owns this output/cache.' >&2; exit 2; }
LOG="$OUTPUT/kalm-build-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee "$LOG") 2>&1
cd "$REPO_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# Prefer the installed host driver over CUDA compatibility-directory libraries.
export LD_LIBRARY_PATH="/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_kalm451/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu"
export HF_HOME="$OUTPUT/hf-cache" HF_MODULES_CACHE="$OUTPUT/hf-modules"
export XDG_CACHE_HOME="$OUTPUT/xdg-cache" TRITON_CACHE_DIR="$OUTPUT/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$OUTPUT/torchinductor-cache"
export TMPDIR="$OUTPUT/tmp"
mkdir -p "$TMPDIR"
printf '[pilot] selected GPU=%s; log=%s\n' "$GPU" "$LOG"
nvidia-smi
ps aux
if command -v ss >/dev/null; then
  ss -tlnp
else
  LD_LIBRARY_PATH="$PILOT_DIR/dependencies/libmnl/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH" \
    "$PILOT_DIR/dependencies/iproute2/bin/ss" -tlnp
fi
processes="$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)"
[[ -z "$processes" ]] || { echo "GPU $GPU already has compute processes; refusing to start: $processes" >&2; exit 2; }
used="$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)"
[[ "$used" =~ ^[0-9]+$ && "$used" -lt 1024 ]] || {
  echo "GPU $GPU is occupied or its memory state cannot be established ($used MiB); refusing to start." >&2
  exit 2
}
"$PYTHON" -B - <<'PY'
import torch
assert torch.cuda.device_count() == 1, 'Exactly one selected CUDA device is required'
print('[CUDA smoke]', torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
assert (torch.ones(1, device='cuda') + 1).item() == 2
PY
exec "$PYTHON" -B "$PILOT_DIR/build_kalm_pilot.py" --execute \
  --batch-size 32 --cache-shard-size 4096 --max-length 512
