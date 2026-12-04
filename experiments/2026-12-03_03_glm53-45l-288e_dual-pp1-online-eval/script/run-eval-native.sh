#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GLM53_EVAL_ARM=native
exec bash "$SCRIPT_DIR/run-eval-common.sh" "$@"
