#!/usr/bin/env bash
set -Eeuo pipefail

report_error() {
  local exit_code="$1"
  local line_number="$2"
  local failed_command="$3"
  printf '[DCI][%s] ERROR exit=%s source=%s line=%s command=%s\n' \
    "$(date --iso-8601=seconds)" \
    "${exit_code}" \
    "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}" \
    "${line_number}" \
    "${failed_command}" >&2
}
trap 'report_error "$?" "$LINENO" "$BASH_COMMAND"' ERR

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
JOB_TAG="${SLURM_JOB_ID:-${JOB_ID:-${LSB_JOBID:-${PBS_JOBID:-manual-$$}}}}"
JOB_TAG="${JOB_TAG//\//_}"
RUN_LOG="${RUN_LOG:-${REPO_ROOT}/results/job-logs/sglang-serve-${JOB_TAG}-${RUN_TIMESTAMP}.log}"
mkdir -p "$(dirname "${RUN_LOG}")"
exec > >(tee -a "${RUN_LOG}") 2>&1

log() {
  printf '[DCI][%s] %s\n' "$(date --iso-8601=seconds)" "$*"
}

log "SGLang service job started; pid=$$ host=${HOSTNAME:-unknown} user=$(id -un) uid=$(id -u)"
log "repo_root=${REPO_ROOT}"
log "run_log=${RUN_LOG}"
log "scheduler: SLURM_JOB_ID=${SLURM_JOB_ID:-unset} SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset}"
log "scheduler: JOB_ID=${JOB_ID:-unset} LSB_JOBID=${LSB_JOBID:-unset} PBS_JOBID=${PBS_JOBID:-unset}"
log "initial CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-unset}"

if [[ "${DEBUG_TRACE:-0}" == "1" ]]; then
  export PS4='+ [${BASH_SOURCE}:${LINENO}] '
  set -x
fi

if command -v bwrap >/dev/null 2>&1; then
  log "bubblewrap already available: $(command -v bwrap)"
else
  log "bubblewrap missing; preparing OS package installation"
  log "apt-get=$(command -v apt-get || printf 'not-found') user=$(id -un) uid=$(id -u)"
  if ! command -v apt-get >/dev/null 2>&1; then
    log "apt-get is unavailable; use a cluster image that provides /usr/bin/bwrap"
    exit 2
  fi
  log "stage=apt-update begin"
  apt-get update -o Acquire::Retries=3
  log "stage=apt-update ok"
  apt-cache policy bubblewrap || true
  log "stage=bubblewrap-install begin"
  DEBIAN_FRONTEND=noninteractive \
    apt-get install -y --no-install-recommends bubblewrap
  log "stage=bubblewrap-install ok; bwrap=$(command -v bwrap || printf 'not-found')"
fi
if ! command -v bwrap >/dev/null 2>&1; then
  log "bubblewrap installation did not provide an executable bwrap"
  exit 2
fi
log "stage=bubblewrap-check ok; path=$(command -v bwrap)"

# Keep the GPU dynamic-library selection explicit so this script behaves the
# same way in an interactive shell and in a batch job.
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-compute,utility}"
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

CONDA_SH="${CONDA_SH:-/mnt/afs/250010100/miniconda/etc/profile.d/conda.sh}"
SGLANG_ENV="${SGLANG_ENV:-dci-sglang-minicpm5}"

MODEL_PATH="${MODEL_PATH:-/mnt/afs2/202608/embedding_models/dci-bench/pretrained_models/MiniCPM5-2B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-MiniCPM5-2B}"
MODEL_KEY="${MODEL_KEY:-MiniCPM5-2B}"
SGLANG_HOST="${SGLANG_HOST:-127.0.0.1}"
SGLANG_PORT="${SGLANG_PORT:-30000}"
TP_SIZE="${TP_SIZE:-1}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-65536}"
DTYPE="${DTYPE:-bfloat16}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-minicpm5}"
REASONING_PARSER="${REASONING_PARSER:-}"
REASONING_ARGS=()
if [[ -n "$REASONING_PARSER" ]]; then
  REASONING_ARGS=(--reasoning-parser "$REASONING_PARSER")
fi
# The environment's FlashInfer sampling extension may require a runtime JIT
# build. Use SGLang's native PyTorch sampler by default so serving does not
# depend on an exactly matched nvcc/header wheel pair.
SAMPLING_BACKEND="${SAMPLING_BACKEND:-pytorch}"
SGLANG_EXTRA_ARGS="${SGLANG_EXTRA_ARGS:-}"
# An optional path (or executable name) for the compiler used by SGLang's
# runtime CUDA JIT. SGLang's local source forwards CXX to nvcc with -ccbin and
# also uses it for the corresponding host link step.
SGLANG_JIT_CXX="${SGLANG_JIT_CXX:-}"
BACKEND_BASE_URL="${BACKEND_BASE_URL:-http://${SGLANG_HOST}:${SGLANG_PORT}/v1}"
BACKEND_MANIFEST_PATH="${BACKEND_MANIFEST_PATH:-${REPO_ROOT}/results/backend-manifests/sglang-${MODEL_KEY}-${JOB_TAG}-${RUN_TIMESTAMP}.json}"
REUSE_BACKEND_MANIFEST="${REUSE_BACKEND_MANIFEST:-0}"
DRY_RUN="${DRY_RUN:-0}"

# SGLang performs an HTTP warmup against its own loopback endpoint after the
# ASGI server starts. Some cluster images ship an invalid NO_PROXY value that
# contains a host:port pair, causing requests to proxy that local warmup and
# eventually terminate an otherwise healthy service. Normalize the loopback
# bypass for SGLang and its child processes while preserving any site entries.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${NO_PROXY}"

log "runtime config: model=${MODEL_PATH} model_key=${MODEL_KEY} served_name=${SERVED_MODEL_NAME} SGLANG_ENV=${SGLANG_ENV} host=${SGLANG_HOST} port=${SGLANG_PORT}"
log "runtime config: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} TP_SIZE=${TP_SIZE} context_length=${CONTEXT_LENGTH} dtype=${DTYPE} sampling_backend=${SAMPLING_BACKEND}"
log "runtime config: backend_manifest=${BACKEND_MANIFEST_PATH} backend_base_url=${BACKEND_BASE_URL}"
log "runtime config: NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES} PYTHONUNBUFFERED=${PYTHONUNBUFFERED}"
if command -v nvidia-smi >/dev/null 2>&1; then
  log "stage=gpu-preflight nvidia-smi -L"
  nvidia-smi -L || log "WARNING: nvidia-smi -L failed"
else
  log "WARNING: nvidia-smi is not available"
fi

if [[ ! -r "${CONDA_SH}" ]]; then
  echo "[DCI] missing CONDA_SH=${CONDA_SH}" >&2
  exit 2
fi
if [[ ! "${TP_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[DCI] TP_SIZE must be a positive integer, got ${TP_SIZE@Q}" >&2
  exit 2
fi
if [[ ! "${CONTEXT_LENGTH}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[DCI] CONTEXT_LENGTH must be a positive integer, got ${CONTEXT_LENGTH@Q}" >&2
  exit 2
fi
if [[ ! "${SGLANG_PORT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[DCI] SGLANG_PORT must be a positive integer, got ${SGLANG_PORT@Q}" >&2
  exit 2
fi

# Conda compiler activation hooks may read unset optional variables.
log "stage=sglang-env begin; activating ${SGLANG_ENV} from ${CONDA_SH}"
set +u
source "${CONDA_SH}"
conda activate "${SGLANG_ENV}"
set -u
log "stage=sglang-env activated; python=$(command -v python) sglang=$(command -v sglang || printf 'not-found')"

python - "${TP_SIZE}" <<'PY'
import sys

import torch

tp_size = int(sys.argv[1])
device_count = torch.cuda.device_count()
print(
    "[DCI] torch CUDA preflight: "
    f"available={torch.cuda.is_available()} device_count={device_count} tp_size={tp_size}"
)
if not torch.cuda.is_available():
    raise SystemExit("[DCI] PyTorch cannot access CUDA in the SGLang environment")
if device_count < tp_size:
    raise SystemExit(
        f"[DCI] TP_SIZE={tp_size} exceeds the {device_count} CUDA devices visible to PyTorch"
    )
PY

resolve_compiler() {
  local candidate="$1"

  if [[ -z "${candidate}" ]]; then
    return 1
  fi
  if [[ "${candidate}" == */* ]]; then
    [[ -x "${candidate}" ]] || return 1
    printf '%s\n' "${candidate}"
  else
    command -v "${candidate}" 2>/dev/null
  fi
}

resolve_nvcc() {
  local resolved configured

  configured="${CUDA_HOME:-${CUDA_PATH:-}}"
  if [[ -n "${configured}" ]]; then
    [[ -x "${configured}/bin/nvcc" ]] || return 1
    printf '%s\n' "${configured}/bin/nvcc"
    return 0
  fi
  resolved="$(python - <<'PY'
import sysconfig
from pathlib import Path

root = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cu13"
if (root / "bin" / "nvcc").is_file():
    print(root / "bin" / "nvcc")
PY
)"
  if [[ -n "${resolved}" && -x "${resolved}" ]]; then
    printf '%s\n' "${resolved}"
    return 0
  fi
  resolved="$(command -v nvcc 2>/dev/null || true)"
  if [[ -n "${resolved}" ]]; then
    printf '%s\n' "${resolved}"
    return 0
  fi
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    printf '%s\n' /usr/local/cuda/bin/nvcc
    return 0
  fi
  return 1
}

NVCC_BIN="$(resolve_nvcc || true)"
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[DCI] cannot find nvcc; SGLang needs it to JIT-compile MiniCPM5 kernels." >&2
  exit 2
fi

# Keep preflight and all runtime JIT backends on the same toolkit.
export CUDA_HOME="$(dirname "$(dirname "${NVCC_BIN}")")"
export PATH="${CUDA_HOME}/bin:${PATH}"
echo "[DCI] CUDA toolkit: ${CUDA_HOME}"

select_cuda_jit_compiler() {
  local candidate resolved

  for candidate in "$@"; do
    [[ -n "${candidate}" ]] || continue
    resolved="$(resolve_compiler "${candidate}" || true)"
    [[ -n "${resolved}" ]] || continue

    # This verifies both requirements that caused the startup failure: the
    # host compiler understands C++20 <concepts>, and this nvcc accepts it.
    if printf '#include <concepts>\nint main() { return 0; }\n' | \
      "${NVCC_BIN}" -std=c++20 -ccbin "${resolved}" -x cu -E -o /dev/null - >/dev/null 2>&1; then
      printf '%s\n' "${resolved}"
      return 0
    fi
  done
  return 1
}

if [[ -n "${SGLANG_JIT_CXX}" ]]; then
  if ! SELECTED_JIT_CXX="$(select_cuda_jit_compiler "${SGLANG_JIT_CXX}")"; then
    echo "[DCI] SGLANG_JIT_CXX=${SGLANG_JIT_CXX@Q} cannot compile SGLang's C++20 CUDA JIT probe." >&2
    exit 2
  fi
else
  if ! SELECTED_JIT_CXX="$(select_cuda_jit_compiler \
    "${CUDAHOSTCXX:-}" \
    "${CXX:-}" \
    "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++" \
    "${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-c++" \
    "${CONDA_PREFIX}/bin/g++" \
    g++-13 g++-12 g++-11 g++-10 g++ clang++ c++)"; then
    cat >&2 <<'EOF'
[DCI] SGLang's CUDA JIT needs a host compiler that supports -std=c++20 and <concepts>.
[DCI] No suitable compiler was found before model loading.
[DCI] Set SGLANG_JIT_CXX to a compatible g++ path, or install GCC 12 in this environment:
      conda install -y -c conda-forge "gxx_linux-64=12"
EOF
    exit 2
  fi
fi

export CXX="${SELECTED_JIT_CXX}"
JIT_COMPILER_VERSION="$("${SELECTED_JIT_CXX}" --version 2>&1 | sed -n '1p')"
echo "[DCI] JIT host compiler: ${SELECTED_JIT_CXX} (${JIT_COMPILER_VERSION})"

export MODEL_PATH MODEL_KEY SERVED_MODEL_NAME BACKEND_BASE_URL TOOL_CALL_PARSER REASONING_PARSER SAMPLING_BACKEND TP_SIZE CONTEXT_LENGTH DTYPE
python - <<'PY'
import json
import os
import sys
from pathlib import Path

model_path = Path(os.environ["MODEL_PATH"])
required_files = ("config.json", "tokenizer_config.json", "chat_template.jinja")
missing = [name for name in required_files if not (model_path / name).is_file()]
weight_files = list(model_path.glob("*.safetensors")) + list(model_path.glob("*.bin"))
if missing or not weight_files:
    details = []
    if missing:
        details.append(f"missing files: {', '.join(missing)}")
    if not weight_files:
        details.append("no .safetensors or .bin weight file found")
    print(f"[DCI] invalid MODEL_PATH={model_path}: {'; '.join(details)}", file=sys.stderr)
    raise SystemExit(2)

from sglang.srt.function_call.function_call_parser import FunctionCallParser

parser_name = os.environ["TOOL_CALL_PARSER"]
if parser_name not in FunctionCallParser.ToolCallParserEnum:
    available = ", ".join(sorted(FunctionCallParser.ToolCallParserEnum))
    print(
        f"[DCI] SGLang does not register tool parser {parser_name!r}; available: {available}",
        file=sys.stderr,
    )
    raise SystemExit(2)

config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
print(
    "[DCI] SGLang preflight ok: "
    f"model_type={config.get('model_type')} "
    f"architectures={config.get('architectures')} "
    f"parser={parser_name}"
)
PY

if [[ -e "${BACKEND_MANIFEST_PATH}" && "${REUSE_BACKEND_MANIFEST}" != "1" ]]; then
  echo "[DCI] backend manifest already exists: ${BACKEND_MANIFEST_PATH}; set REUSE_BACKEND_MANIFEST=1 only to restart the identical service configuration" >&2
  exit 2
fi
SGLANG_VERSION="$(python -c 'from importlib.metadata import version; print(version("sglang"))')"
SGLANG_GIT_REVISION=""
if [[ -d "${REPO_ROOT}/sglang/.git" ]]; then
  SGLANG_GIT_REVISION="$(git --git-dir="${REPO_ROOT}/sglang/.git" --work-tree="${REPO_ROOT}/sglang" rev-parse HEAD 2>/dev/null || true)"
fi
MANIFEST_REVISION_ARGS=()
if [[ -n "${SGLANG_GIT_REVISION}" ]]; then
  MANIFEST_REVISION_ARGS=(--sglang-git-revision "${SGLANG_GIT_REVISION}")
fi
if [[ -e "${BACKEND_MANIFEST_PATH}" ]]; then
  python - "${BACKEND_MANIFEST_PATH}" <<'PY'
import os
import sys
from pathlib import Path

from dci_bench.backends.manifest import load_backend_manifest, sanitize_base_url

manifest = load_backend_manifest(Path(sys.argv[1]))
model = manifest["model"]
backend = manifest["backend"]
expected = {
    "model.model_key": (model["model_key"], os.environ["MODEL_KEY"]),
    "model.source_path": (str(Path(model["source_path"]).resolve()), str(Path(os.environ["MODEL_PATH"]).resolve())),
    "model.served_model_name": (model["served_model_name"], os.environ["SERVED_MODEL_NAME"]),
    "backend.base_url": (backend["base_url"], sanitize_base_url(os.environ["BACKEND_BASE_URL"])),
    "backend.tool_call_parser": (backend["tool_call_parser"], os.environ["TOOL_CALL_PARSER"]),
    "backend.reasoning_parser": (backend.get("reasoning_parser"), os.environ.get("REASONING_PARSER") or None),
    "backend.sampling_backend": (backend["sampling_backend"], os.environ["SAMPLING_BACKEND"]),
    "backend.tensor_parallel_size": (backend["tensor_parallel_size"], int(os.environ["TP_SIZE"])),
    "backend.context_length": (backend["context_length"], int(os.environ["CONTEXT_LENGTH"])),
    "backend.dtype": (backend["dtype"], os.environ["DTYPE"]),
}
mismatches = [f"{name}: recorded={actual!r} requested={wanted!r}" for name, (actual, wanted) in expected.items() if actual != wanted]
if mismatches:
    raise SystemExit("cannot reuse backend manifest with changed configuration: " + "; ".join(mismatches))
print("[DCI] existing backend manifest validated for identical service restart")
PY
else
  python -m dci_bench.backends.manifest \
    --output "${BACKEND_MANIFEST_PATH}" \
    --model-key "${MODEL_KEY}" \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --base-url "${BACKEND_BASE_URL}" \
    --sglang-version "${SGLANG_VERSION}" \
    "${MANIFEST_REVISION_ARGS[@]}" \
    --tool-call-parser "${TOOL_CALL_PARSER}" \
    "${REASONING_ARGS[@]}" \
    --sampling-backend "${SAMPLING_BACKEND}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --context-length "${CONTEXT_LENGTH}" \
    --dtype "${DTYPE}"
fi
log "stage=backend-manifest ok; path=${BACKEND_MANIFEST_PATH}"

CMD=(
  sglang serve
  --model-path "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${SGLANG_HOST}"
  --port "${SGLANG_PORT}"
  --tp-size "${TP_SIZE}"
  --context-length "${CONTEXT_LENGTH}"
  --dtype "${DTYPE}"
  --tool-call-parser "${TOOL_CALL_PARSER}"
  --sampling-backend "${SAMPLING_BACKEND}"
  "${REASONING_ARGS[@]}"
)
if [[ -n "${SGLANG_EXTRA_ARGS}" ]]; then
  read -r -a USER_EXTRA_ARGS <<<"${SGLANG_EXTRA_ARGS}"
  CMD+=("${USER_EXTRA_ARGS[@]}")
fi

echo "[DCI] serving ${SERVED_MODEL_NAME} on ${SGLANG_HOST}:${SGLANG_PORT}; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; TP_SIZE=${TP_SIZE}"
printf '[DCI] command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
  log "dry-run complete; SGLang server was not started"
  exit 0
fi

log "stage=sglang-serve exec; run_log=${RUN_LOG}"
# This wrapper uses SGLANG_PORT for the public HTTP endpoint, while SGLang
# itself interprets the same environment variable as the base of an internal
# ZMQ port range. With TP > 1 that internal listener can claim the HTTP port
# before Uvicorn starts. The explicit --port argument above preserves the
# requested endpoint, so hide only the conflicting environment variable from
# the SGLang process.
exec env -u SGLANG_PORT "${CMD[@]}"
