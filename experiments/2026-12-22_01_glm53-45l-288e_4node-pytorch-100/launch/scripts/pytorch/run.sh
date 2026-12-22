#!/usr/bin/env bash
# 4 nodes × 8 Ascend NPUs, full 45-layer GLM-5.3-Flash; BF16, PP2 (23+22), EP16.
set -euo pipefail
umask 077
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SESSION_ROOT="$SCRIPT_DIR"
BASE="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
unset RAY_ADDRESS RAY_API_SERVER_ADDRESS TRITON_CACHE_DIR TRITON_HOME TRITON_ALWAYS_COMPILE GLM53_TRITON_CACHE_ROOT
unset GLM53_TMS_TEST_PAGEABLE GLM53_TMS_POST7_RELEASE_COMPAT GLM53_UPDATE_PARITY_PROBE GLM53_PARITY_ARM GLM53_TRACE_DIR
unset SGLANG_RETURN_ORIGINAL_LOGPROB SGLANG_OPT_USE_GUMBEL_SAMPLE GLM53_SERIALIZE_CHECKPOINT_WRITES
unset GLM53_ZERO_MISMATCH GLM53_FP32_LM_HEAD
export SGLANG_NPU_GLM5_VIT_FUSED_SWIGLU=0
FULL_COMM_IFNAME="${G53_NIC:-net0}"
read -r -a NODE_IPS <<< "${G53_NODES:-node-0 node-1 node-2 node-3}"
NODE_LOG_START=0
LOG_ROOT="${G53_LOG_ROOT:-$BASE/runs}"
: "${G53_TAG:?missing run id}"
[[ "$G53_TAG" =~ ^g22_pytorch_[0-9][0-9]$ ]] || exit 2
NUM_ROLLOUT="${G53_STEPS:?missing count}"
[[ "$NUM_ROLLOUT" =~ ^[1-9][0-9]{0,2}$ ]] && (( NUM_ROLLOUT <= 100 )) || exit 2
export GLM53_PROFILE_ONE_STEP=0 GLM53_EXPORT_EVAL=0 GLM53_SAVE_TRAIN_DATA=0
HF_CHECKPOINT="${G53_MODEL:-/site/model/GLM-5.3-Flash-BF16}"
PROMPT_DATA="${G53_TRAIN_JSONL:-/site/data/geo3k/train.jsonl}"
CODE_ROOT="${G53_CODE_ROOT:-$BASE/full}"
REPO_ROOT="$CODE_ROOT"
DEPS_ROOT="${G53_RELEASE_ROOT:-/site/release}"
SLIME_ROOT="$CODE_ROOT/src/slime-ascend/slime"
CONDA_ENV="$DEPS_ROOT/conda"
CANN_ROOT="$DEPS_ROOT/cann/9.2.0/cann-9.2.0"
export SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=0 GLM53_ZERO_MISMATCH=1
# Reuse the model specification rather than maintaining a second architecture.
# Archive: allow inspection of the exact model flags without the full checkout.
case "${1:-}" in
    --print-command|--print-json|--print-env|--help|-h) source "$SCRIPT_DIR/../models/glm5.3-flash-300B.sh" ;;
    *) source "${SLIME_ROOT}/scripts/models/glm5.3-flash-300B.sh" ;;
esac
[[ ${NUM_EXPERTS:-288} == 288 ]] || { echo "This recipe requires 288 experts." >&2; exit 2; }
[[ $NUM_ROLLOUT =~ ^[1-9][0-9]*$ ]] || { echo "NUM_ROLLOUT must be positive." >&2; exit 2; }

# Training actors only: isolate HCCL ports from rollout; keep the exact post7
# TMS compatibility and MoE workspace limits used by the previous eight-node run.
TRAIN_ENV_JSON='{
  "HCCL_HOST_SOCKET_PORT_RANGE":"9200-9299",
  "HCCL_NPU_SOCKET_PORT_RANGE":"9300-9399",
  "GLM53_MOE_DISPATCH_CHUNK_SIZE":"512",
  "GLM53_EXPERT_TOKEN_CHUNK_SIZE":"1024",
  "TASK_QUEUE_ENABLE":"0",
  "GLM53_CONV_BACKEND":"ascendc",
  "GLM53_MHC_BACKEND":"ascendc",
  "GLM53_KPOOL_BACKEND":"ascendc",
  "GLM53_SWIGLU_BACKEND":"ascendc",
  "GLM53_KDA_SEQUENCE_MODE":"packed",
  "GLM53_KDA_FWD_HEAD_CHUNK_SIZE":"1",
  "GLM53_KDA_BWD_HEAD_CHUNK_SIZE":"64",
  "BASH_ENV":"/dev/null"
}'
# The full gradient diagnostics start directly from the original BF16 weights.
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT" --load "$HF_CHECKPOINT" --megatron-to-hf-mode raw
    --start-rollout-id 0 --ckpt-format torch_dist
    --rollout-session-id "$G53_TAG"
    --no-load-optim --no-load-rng --finetune
    --freeze-params-name-list 'model.visual.*'
)
ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA" --input-key problem --label-key answer --apply-chat-template
    --multimodal-keys '{"image":"images"}'
    --rm-type "${RM_TYPE:-deepscaler}" --seed 522 --rollout-seed 42
    --num-steps-per-rollout 1 --num-rollout "$NUM_ROLLOUT" --rollout-batch-size 16 --n-samples-per-prompt 8
    --global-batch-size 128 --micro-batch-size 1
    --rollout-max-response-len 2048 --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
    --rollout-max-prompt-len 2048 --rollout-max-context-len 4096
    --advantage-estimator grpo --pg-loss-type reinforce
    --rollout-data-transport object-store
)
PERF_ARGS=(
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 2
    --decoder-first-pipeline-num-layers 23
    --context-parallel-size 1 --expert-model-parallel-size 16 --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --recompute-granularity full --recompute-method uniform --recompute-num-layers "${GLM53_RECOMPUTE_LAYERS:-1}"
    --seq-length 4096 --max-position-embeddings 65536
    # One full 4096-token sample fits the per-rank packing budget at CP1.
    --use-dynamic-batch-size --max-tokens-per-gpu 4096 --data-pad-size-multiplier 128
    --log-probs-chunk-size 256 --log-probs-max-tokens-per-gpu 4096
)
OPTIMIZER_ARGS=(
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --adam-eps 1e-8 --clip-grad 1.0
    --optimizer-cpu-offload --optimizer-offload-fraction 1.0 --use-distributed-optimizer --use-precision-aware-optimizer
    --no-pin-cpu-grads --no-pin-cpu-params --overlap-cpu-optimizer-d2h-h2d
)
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-enable-deterministic-inference --sglang-linear-attn-decode-backend triton
    --sglang-device npu --sglang-attention-backend ascend --sglang-tp-size 16
    --sglang-dp-size 1 --sglang-attn-dp-size 16 --sglang-ep-size 16
    --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1
    # Keep each image encoder unsharded, matching the training vision encoder.
    --sglang-mm-enable-dp-encoder --sglang-disable-shared-experts-fusion
    --sglang-weight-loader-prefetch-checkpoints --sglang-weight-loader-prefetch-num-threads 1
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.65}" --sglang-context-length 4096
    # Attention DP16 divides 8192 into one 512-token cache page per rank.
    --sglang-max-running-requests 64 --sglang-chunked-prefill-size 8192
    --sglang-disable-overlap-schedule --sglang-disable-prefill-cuda-graph --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64
    --sglang-page-size 512 --sglang-mamba-track-interval 512
    --sglang-mamba-full-memory-ratio 1.0
    --sglang-mamba-ssm-dtype float32 --sglang-mamba-radix-cache-strategy extra_buffer
    --sglang-hybrid-cache-checkpoints-level 3
    --sglang-sampling-backend pytorch --sglang-boundary-reduction rs+rsv --sglang-moe-a2a-backend none --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200
)
MISC_ARGS=(
    --router-policy round_robin
    --attention-dropout 0 --hidden-dropout 0 --bf16
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
    --distributed-timeout-minutes 60 --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-268435456}"
)
# Profiling stays disabled in both timed runs.

ARGS=(
    --actor-num-nodes 4 --actor-num-gpus-per-node 8 --colocate
    --rollout-health-check-first-wait 2400 --sglang-server-concurrency 512
    --train-env-vars "$TRAIN_ENV_JSON"
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}"
)

# All numerical adaptations are in ordinary source files in CODE_ROOT.
source "$SCRIPT_DIR/launch_common.sh"
glm53_eight_submit "$@"
