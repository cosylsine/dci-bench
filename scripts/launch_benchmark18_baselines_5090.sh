#!/usr/bin/env bash
# Four independent GPU workers; Qwen and KaLM run sequentially.
set -Eeuo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export BENCHMARK_SUITE="${BENCHMARK_SUITE:-/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1}"
BASELINE_PYTHON="${BASELINE_PYTHON:-/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090/bin/python}"
if [[ ! -x "$BASELINE_PYTHON" ]]; then
  printf 'Required Python is not executable: %s\n' "$BASELINE_PYTHON" >&2
  exit 2
fi
BASELINE_ENV_DIR="$(cd -- "$(dirname -- "$BASELINE_PYTHON")/.." && pwd)"
export LD_LIBRARY_PATH="$BASELINE_ENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
printf '[baseline18] Python=%s; GPUs=%s; default EN10/ZH8, test, Lite200/Full1000\n' \
  "$BASELINE_PYTHON" "$CUDA_VISIBLE_DEVICES"
TASKS=(
  argumentation_en argumentation_zh encyclopedia_en encyclopedia_zh enterprise_en
  finance_en finance_zh general_qa_en general_qa_zh legal_en legal_zh medical_en
  medical_zh scientific_en software_en software_zh web_en web_zh
)
exec "$BASELINE_PYTHON" "$REPO_DIR/scripts/run_neural_baselines.py" \
  --output "$REPO_DIR/results/neural-baselines/test18-20261201-v1" --tasks "${TASKS[@]}" "$@"
