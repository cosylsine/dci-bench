#!/usr/bin/env bash
# Use the shared Gemma 4 serving/resume flow with a separate E4B identity.
set -Eeuo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$REPO_DIR/scripts/launch_benchmark20_gemma4_5090.sh" --model gemma-4-E4B-it "$@"
