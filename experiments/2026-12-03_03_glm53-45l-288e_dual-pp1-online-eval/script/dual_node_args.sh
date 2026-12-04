#!/usr/bin/env bash
# Shared model, rollout and placement for the two-node launchers.
DEPS_ROOT="${GLM53_RELEASE_ENV:-/mnt/share/l00804615/glm5.3flash_release}"
REPO_ROOT="$CODE_ROOT"
SLIME_ROOT="$CODE_ROOT/src/slime-ascend/slime"
CONDA_ENV="$DEPS_ROOT/conda"
CANN_ROOT="$DEPS_ROOT/cann/9.2.0/cann-9.2.0"
FULL_COMM_IFNAME="${FULL_COMM_IFNAME:-enp39s0f0}"
NODE_IPS=()
if [[ -n ${GLM53_NODE_IPS:-} ]]; then read -r -a NODE_IPS <<< "$GLM53_NODE_IPS"; fi
NODE_LOG_START=1
HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/weight/GLM-5.3-Flash-BF16}"
export GLM53_PROFILE_ONE_STEP=0 GLM53_EXPORT_EVAL=0 GLM53_SAVE_TRAIN_DATA=0
export ENABLE_ROUTING_REPLAY=0
export GLM53_FP32_LM_HEAD=0 SGLANG_DP_SHARED_EXPERT_LOCAL=0
if [[ $ARM == aligned ]]; then
    export GLM53_EVAL_ZERO_MISMATCH=1 GLM53_ZERO_MISMATCH=1 SGLANG_SHARED_EXPERT_TP1=1
else
    export GLM53_EVAL_ZERO_MISMATCH=0 GLM53_ZERO_MISMATCH=0 SGLANG_SHARED_EXPERT_TP1=0
fi
source "$SCRIPT_DIR/model.sh"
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
    --sglang-tp-size 16 --sglang-ep-size 16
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
    --sglang-sampling-backend ascend --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200
)
if [[ $ARM == aligned ]]; then
    SGLANG_ARGS+=(--sglang-dp-size 1 --sglang-attn-dp-size 16
        --sglang-enable-deterministic-inference --sglang-linear-attn-decode-backend triton
        --sglang-boundary-reduction rs+rsv --sglang-moe-a2a-backend none)
else
    SGLANG_ARGS+=(--sglang-dp-size 16 --sglang-enable-dp-attention --sglang-moe-a2a-backend deepep)
fi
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
