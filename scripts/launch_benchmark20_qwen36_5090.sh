#!/usr/bin/env bash
# Share the reviewed Qwen serving and resume flow with an explicit model identity.
set -Eeuo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$REPO_DIR/scripts/launch_benchmark20_qwen38_5090.sh" --model Qwen3.6-35B-A3B "$@"
