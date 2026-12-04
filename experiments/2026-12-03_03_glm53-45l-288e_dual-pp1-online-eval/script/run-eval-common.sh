#!/usr/bin/env bash
# Two nodes, one real TP16/Attention-DP16/EP16 engine, complete 45-layer model.
# Generation/validation only. The independent PP1 frozen scorer is a later job.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ARM="${GLM53_EVAL_ARM:?Use run-eval-native.sh or run-eval-aligned.sh}"
case "$ARM" in native|aligned) ;; *) echo 'Invalid evaluation arm' >&2; exit 2;; esac
WORKSPACE_ROOT="${GLM53_ACCURACY_ROOT:-/mnt/share/w00876333/glm5.3/dual_node_full_accuracy_1203}"
CODE_ROOT="$WORKSPACE_ROOT/code_$ARM"
LOG_ROOT="$WORKSPACE_ROOT/logs/$ARM"
NUM_ROLLOUT=0
EVAL_RUN_ID=''
previous=''
for arg in "$@"; do
    if [[ $previous == --run-id ]]; then EVAL_RUN_ID=$arg; fi
    previous=$arg
done
source "$SCRIPT_DIR/eval_geo3k.sh"
# The launcher's CPU schema check must inspect the evaluation file, not train.jsonl.
PROMPT_DATA="$GEO3K_EVAL_DATA"
source "$SCRIPT_DIR/dual_node_args.sh"
ARGS+=("${EVAL_ARGS[@]}")
source "$SCRIPT_DIR/launch_common.sh"
glm53_eight_submit "$@"
