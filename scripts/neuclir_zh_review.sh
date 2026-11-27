#!/usr/bin/env bash
set -euo pipefail

REVIEW_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REVIEW_PYTHON=${NEUCLIR_REVIEW_PYTHON:-/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_kalm451/bin/python}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
exec "$REVIEW_PYTHON" "$REVIEW_ROOT/scripts/review_neuclir_zh_queries.py" "$@"
