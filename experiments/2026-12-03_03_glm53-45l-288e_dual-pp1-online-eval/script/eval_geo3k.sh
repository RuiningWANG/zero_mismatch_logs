#!/usr/bin/env bash
# Canonical validation arguments, shared by native and aligned recipes.
# This file defines arrays only; sourcing it does not activate CANN or run Python.
GEO3K_EVAL_DATA="${GEO3K_EVAL_DATA:-/mnt/share/l00804615/datasets/geo3k_imgurl/test.jsonl}"
EVAL_ARGS=(
    --debug-rollout-only
    --num-rollout 0
    --eval-interval 1
    --eval-function-path slime.rollout.sglang_rollout.generate_rollout
    --eval-prompt-data geo3k "$GEO3K_EVAL_DATA"
    --eval-input-key problem
    --eval-label-key answer
    --n-samples-per-eval-prompt 1
    --eval-temperature 0
    --eval-top-p 1
    --eval-top-k -1
    --eval-min-new-tokens 0
    --eval-max-prompt-len 2048
    --eval-max-response-len 2048
    --eval-max-context-len 4096
    --save-debug-rollout-data "$LOG_ROOT/${EVAL_RUN_ID:-RUN_ID}/evaluation-{rollout_id}.pt"
)
# No --eval-config / --custom-config-path: either can override this contract.
# No --skip-eval-before-train, --debug-train-only, --rollout-ignore-eos,
# --use-rollout-logprobs, --use-rollout-routing-replay or weight-update checks.
