#!/usr/bin/env bash
set -Eeuo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$REPO_DIR/scripts/launch_benchmark18_5090.sh" gemma-4-E4B-it "$@"
