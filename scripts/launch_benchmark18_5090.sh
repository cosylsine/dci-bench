#!/usr/bin/env bash
# Published EN10/ZH8 scope: test split, 50 queries x Lite/Full = 1,800 executions.
set -Eeuo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export BENCHMARK_SUITE="${BENCHMARK_SUITE:-/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1}"

MODEL_KEY="${1:-}"
case "$MODEL_KEY" in
  Qwen3-Embedding-8B|KaLM-Reranker-V1-Large-R2)
    shift
    exec bash "$REPO_DIR/scripts/launch_benchmark18_baselines_5090.sh" --models "$MODEL_KEY" "$@"
    ;;
  neural-baselines)
    shift
    exec bash "$REPO_DIR/scripts/launch_benchmark18_baselines_5090.sh" "$@"
    ;;
  MiniCPM5-2B)
    LAUNCHER=launch_benchmark20_minicpm5_5090.sh
    # https://huggingface.co/openbmb/MiniCPM5-2B#quickstart
    export DCI_ENABLE_THINKING="${DCI_ENABLE_THINKING:-true}"
    export DCI_MIN_P="${DCI_MIN_P:-0.0}"
    ;;
  gemma-4-E4B-it)
    LAUNCHER=launch_benchmark20_gemma4_e4b_5090.sh
    # https://huggingface.co/google/gemma-4-E4B-it#best-practices
    export DCI_ENABLE_THINKING="${DCI_ENABLE_THINKING:-true}"
    export DCI_TOP_K="${DCI_TOP_K:-64}"
    ;;
  *) echo 'Choose MiniCPM5-2B, gemma-4-E4B-it, Qwen3-Embedding-8B, KaLM-Reranker-V1-Large-R2, or neural-baselines' >&2; exit 2 ;;
esac
shift
for arg in "$@"; do
  case "$arg" in
    --tasks|--task|--split|--full|--model)
      echo 'This entry fixes the published 18 tasks and test split; use python -m dci_bench for custom selection' >&2
      exit 2 ;;
  esac
done
if [[ -n "${DCI_REASONING_EFFORT:-}" ]]; then
  echo 'These model templates use enable_thinking and do not support DCI_REASONING_EFFORT' >&2
  exit 2
fi

export DCI_RUNTIME_CONFIG="${DCI_RUNTIME_CONFIG:-$REPO_DIR/configs/runtime/frozen-debian13.json}"
export DCI_RUNTIME_BUNDLE="${DCI_RUNTIME_BUNDLE:-$REPO_DIR/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar}"
export DCI_TEMPERATURE="${DCI_TEMPERATURE:-1.0}" DCI_TOP_P="${DCI_TOP_P:-0.95}"

TASKS=(
  argumentation_en argumentation_zh encyclopedia_en encyclopedia_zh enterprise_en
  finance_en finance_zh general_qa_en general_qa_zh legal_en legal_zh medical_en
  medical_zh scientific_en software_en software_zh web_en web_zh
)
printf '[benchmark18] model=%s; EN10/ZH8; test; Lite200/Full1000; 1800 executions\n' "$MODEL_KEY"
printf '[benchmark18] temperature=%s; top_p=%s; top_k=%s; min_p=%s; enable_thinking=%s\n' \
  "$DCI_TEMPERATURE" "$DCI_TOP_P" "${DCI_TOP_K:-server-default}" "${DCI_MIN_P:-server-default}" "$DCI_ENABLE_THINKING"
exec bash "$REPO_DIR/scripts/$LAUNCHER" --full --tasks "${TASKS[@]}" "$@"
