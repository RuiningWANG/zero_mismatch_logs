#!/usr/bin/env bash
# Online GRPO on two nodes, with an independent Geo3K validation dataset.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="${GLM53_ACCURACY_ROOT:-/mnt/share/w00876333/glm5.3/dual_node_full_accuracy_1203}"
ARM="${GLM53_TRAIN_ARM:-aligned}"
case "$ARM" in
    aligned) default_code_root="$WORKSPACE_ROOT/code_aligned"
             [[ -d "$default_code_root" ]] || default_code_root="${WORKSPACE_ROOT%/*}/new_base_zero_mismatch_1201" ;;
    native)  default_code_root="$WORKSPACE_ROOT/code_native" ;;
    *) echo 'GLM53_TRAIN_ARM must be aligned or native' >&2; exit 2 ;;
esac
CODE_ROOT="${GLM53_TRAIN_CODE_ROOT:-$default_code_root}"
LOG_ROOT="$WORKSPACE_ROOT/logs/train-$ARM"
NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
GEO3K_DATA_DIR=/mnt/share/l00804615/datasets/geo3k_imgurl
PROMPT_DATA="${PROMPT_DATA:-$GEO3K_DATA_DIR/train.jsonl}"
EVAL_DATA="${EVAL_DATA:-$WORKSPACE_ROOT/data/geo3k_val_200.jsonl}"
EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
EVAL_N="${EVAL_N:-8}"

for name in NUM_ROLLOUT EVAL_INTERVAL EVAL_N; do
    [[ ${!name} =~ ^[1-9][0-9]*$ ]] || { echo "$name must be a positive integer" >&2; exit 2; }
done
source "$SCRIPT_DIR/dual_node_args.sh"
for arg in "$@"; do
    case "$arg" in
        --check|--run-id)
            [[ -r "$SLIME_ROOT/train.py" ]] || {
                echo "Cannot read $SLIME_ROOT/train.py. Set GLM53_TRAIN_CODE_ROOT for $ARM." >&2
                exit 2
            } ;;
    esac
done
ARGS+=(
    --num-rollout "$NUM_ROLLOUT"
    --advantage-estimator grpo --pg-loss-type reinforce
    --use-rollout-logprobs
    --check-weight-update-equal
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --freeze-params-name-list 'model.visual.*'
    --optimizer-cpu-offload --use-precision-aware-optimizer --no-pin-cpu-grads --overlap-cpu-optimizer-d2h-h2d
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1

    --skip-eval-before-train --eval-interval "$EVAL_INTERVAL"
    --eval-prompt-data geo3k_val "$EVAL_DATA"
    --eval-input-key problem --eval-label-key answer
    --eval-function-path slime.rollout.sglang_rollout.generate_rollout
    --n-samples-per-eval-prompt "$EVAL_N" --eval-temperature 1 --eval-top-p 1 --eval-top-k -1
    --eval-max-prompt-len 2048 --eval-max-response-len 2048 --eval-max-context-len 4096
)
source "$SCRIPT_DIR/launch_common.sh"
glm53_eight_submit "$@"
