#!/usr/bin/env bash
# Native SGLang inference with R3, sharing the two-node training and evaluation recipe.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../script" && pwd)"
WORKSPACE_ROOT="${GLM53_ACCURACY_ROOT:-/mnt/share/w00876333/glm5.3/dual_node_full_accuracy_1203}"
# Installation recorded by the 20261127_202709_geo3k_full288_8x8 launcher.
CODE_ROOT=/mnt/share/l00804615/glm5.3_flash_pr142
LOG_ROOT="$WORKSPACE_ROOT/logs/train-native-r3"
NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
GEO3K_DATA_DIR=/mnt/share/l00804615/datasets/geo3k_imgurl
PROMPT_DATA="${PROMPT_DATA:-$GEO3K_DATA_DIR/train.jsonl}"
EVAL_DATA="${EVAL_DATA:-$WORKSPACE_ROOT/data/geo3k_val_200.jsonl}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2}"
EVAL_N="${EVAL_N:-8}"

for name in NUM_ROLLOUT EVAL_INTERVAL EVAL_N; do
    [[ ${!name} =~ ^[1-9][0-9]*$ ]] || { echo "$name must be a positive integer" >&2; exit 2; }
done
SLIME_ROOT="$CODE_ROOT/src/slime-ascend/slime"
CONDA_ENV="$CODE_ROOT/envs/glm53"
CANN_ROOT="$CODE_ROOT/cann/cann-9.2.0"
GLM53_TRITON_CACHE_ROOT="${GLM53_TRITON_CACHE_ROOT:-$WORKSPACE_ROOT/cache/native-r3-pr142/triton}"
FULL_COMM_IFNAME="${FULL_COMM_IFNAME:-enp39s0f0}"
NODE_IPS=()
if [[ -n ${GLM53_NODE_IPS:-} ]]; then read -r -a NODE_IPS <<< "$GLM53_NODE_IPS"; fi
NODE_LOG_START=1
HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/weight/GLM-5.3-Flash-BF16}"
export GLM53_PROFILE_ONE_STEP=0 GLM53_EXPORT_EVAL=0 GLM53_SAVE_TRAIN_DATA=0
# Slime enables replay only on training actors when --use-rollout-routing-replay is set.
export ENABLE_ROUTING_REPLAY=0
export GLM53_FP32_LM_HEAD=0 SGLANG_DP_SHARED_EXPERT_LOCAL=0
# Preserve the training-side numerical configuration of the reference recipe.
export GLM53_EVAL_ZERO_MISMATCH=1 GLM53_ZERO_MISMATCH=1 SGLANG_SHARED_EXPERT_TP1=1
source "$SLIME_ROOT/scripts/models/glm5.3-flash-300B.sh"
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
  "GLM53_KDA_SEQUENCE_MODE":"packed"
}'
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT" --load "$HF_CHECKPOINT" --megatron-to-hf-mode raw
    --finetune --no-load-optim --no-load-rng --no-save-optim --start-rollout-id 0
)
DATA_ARGS=(
    --prompt-data "$PROMPT_DATA" --input-key problem --label-key answer
    --apply-chat-template --multimodal-keys '{"image":"images"}'
    --rm-type deepscaler --seed 522 --rollout-seed 42
    --rollout-batch-size 16 --n-samples-per-prompt 8
    --global-batch-size 128 --micro-batch-size 1
    --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1
    --rollout-max-prompt-len 2048 --rollout-max-response-len 2048 --rollout-max-context-len 4096
    --rollout-data-transport object-store
)
PARALLEL_ARGS=(
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
    --context-parallel-size 1 --expert-model-parallel-size 16 --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --seq-length 4096 --max-position-embeddings 65536
    --use-dynamic-batch-size --max-tokens-per-gpu 4096 --data-pad-size-multiplier 128
    --log-probs-chunk-size 256
)
SGLANG_ARGS=(
    --rollout-num-gpus 16 --rollout-num-gpus-per-engine 16
    --sglang-device npu --sglang-attention-backend ascend
    # PR142 derives TP16 from the 16 cards per rollout engine and PP1.
    --sglang-ep-size 16
    --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1
    --sglang-mm-enable-dp-encoder --sglang-disable-shared-experts-fusion
    --sglang-weight-loader-prefetch-checkpoints --sglang-weight-loader-prefetch-num-threads 1
    --sglang-mem-fraction-static 0.65 --sglang-context-length 4096
    --sglang-max-running-requests 64 --sglang-chunked-prefill-size 8192
    --sglang-disable-overlap-schedule --sglang-disable-prefill-cuda-graph
    --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64
    --sglang-page-size 512 --sglang-mamba-track-interval 512
    --sglang-mamba-full-memory-ratio 1.0 --sglang-mamba-ssm-dtype float32
    --sglang-mamba-radix-cache-strategy extra_buffer --sglang-hybrid-cache-checkpoints-level 3
    --sglang-sampling-backend pytorch --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200
)
SGLANG_ARGS+=(
    --sglang-dp-size 1 --sglang-attn-dp-size 16
    --sglang-boundary-reduction rs+rsv --sglang-moe-a2a-backend deepep
)
MISC_ARGS=(
    --router-policy round_robin --attention-dropout 0 --hidden-dropout 0 --bf16
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
    --distributed-timeout-minutes 60 --update-weight-buffer-size 1073741824
)
ARGS=(
    --actor-num-nodes 2 --actor-num-gpus-per-node 8 --colocate
    --rollout-health-check-first-wait 2400 --train-env-vars "$TRAIN_ENV_JSON"
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${DATA_ARGS[@]}" "${PARALLEL_ARGS[@]}"
    "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}"
)
for arg in "$@"; do
    case "$arg" in
        --check|--run-id)
            [[ -r "$SLIME_ROOT/train.py" ]] || {
                echo "Cannot read the PR142 training entry point: $SLIME_ROOT/train.py" >&2
                exit 2
            } ;;
    esac
done
ARGS+=(
    --num-rollout "$NUM_ROLLOUT"

    # Validated two-node full-layer EP16 scope (20261126): mHC and LM Head.
    --only-train-params-name-list
    '(?:^|\.)hc_(?:attn|ffn)_(?:fn|scale|base)$' '(?:^|\.)output_layer\.weight$'
    --advantage-estimator grpo --pg-loss-type reinforce
    --use-rollout-routing-replay
    --use-rollout-logprobs
    --check-weight-update-equal
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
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

# The shared launcher calls this on each node before starting its raylet.
glm53_eight_activate() {
    local item
    for item in "${GLM53_EIGHT_COMMON_ENV[@]}"; do export "$item"; done
    export GLOO_SOCKET_IFNAME="$FULL_COMM_IFNAME" HCCL_SOCKET_IFNAME="$FULL_COMM_IFNAME"
    export SLIME_HOST_IP="$node_ip"
    export no_proxy="localhost,127.0.0.1,$(IFS=,; echo "${NODE_IPS[*]}")"
    export NO_PROXY="$no_proxy"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy RAY_ADDRESS
    unset PYTHONPATH PYTHONHOME PYTHONSTARTUP LD_LIBRARY_PATH LD_PRELOAD ASCEND_CUSTOM_OPP_PATH
    unset ASCEND_OPP_PATH ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_CANN_PACKAGE_PATH
    unset ASCEND_AICPU_PATH ASCEND_HOME ASCEND_ATB_HOME ATB_HOME_PATH ASDSIP_HOME_PATH
    unset GLM53_TMS_TEST_PAGEABLE SGLANG_RETURN_ORIGINAL_LOGPROB

    set +u
    source "$CODE_ROOT/miniconda3/etc/profile.d/conda.sh"
    source "$CODE_ROOT/cann/ascend-toolkit/set_env.sh"
    source "$CODE_ROOT/cann/nnal/atb/set_env.sh" --cxx_abi=1
    conda activate "$CONDA_ENV"
    set -u
    [[ $CONDA_PREFIX == "$CONDA_ENV" && $SLIME_ROOT == "$CODE_ROOT/src/slime-ascend/slime" &&
       $MEGATRON_PATH == "$CODE_ROOT/src/Megatron-LM" ]] || {
        echo "PR142 activation resolved an unexpected runtime or source directory" >&2
        return 1
    }
    export HCCL_OP_EXPANSION_MODE=AICPU_TS SLIME_DESTROY_WORLD_PROCESS_GROUP=0
}
glm53_eight_submit "$@"
