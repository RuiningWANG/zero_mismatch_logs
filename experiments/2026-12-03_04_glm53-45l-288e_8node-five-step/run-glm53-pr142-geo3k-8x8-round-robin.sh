#!/usr/bin/env bash
# Full288 Geo3K on rack11os1-8, eight A5 NPUs per node.
set -euo pipefail
ROOT=/mnt/share/l00804615/glm5.3_flash_pr142
mode=${1:-check}
case "$mode" in check|node|submit) ;; *) echo "Usage: $0 {check|node|submit}" >&2; exit 2;; esac
shift || true
umask 077
set +u
source "$ROOT/miniconda3/etc/profile.d/conda.sh"
source "$ROOT/cann/ascend-toolkit/set_env.sh"
source "$ROOT/cann/nnal/atb/set_env.sh" --cxx_abi=1
conda activate "$ROOT/envs/glm53"
set -u
[[ $SLIME_ROOT == "$ROOT/src/slime-ascend/slime" ]]
export HF_CHECKPOINT=${HF_CHECKPOINT:-/mnt/weight/GLM-5.3-Flash-BF16}
export PROMPT_DATA=${PROMPT_DATA:-/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl}
export HCCL_SOCKET_IFNAME=enp39s0f0 GLOO_SOCKET_IFNAME=enp39s0f0
export SLIME_HOST_IP=$(ip -o -4 addr show dev enp39s0f0 | awk '{print $4}' | cut -d/ -f1)
[[ "$SLIME_HOST_IP" =~ ^197\.53\.(3[7-9]|4[0-4])\.1$ ]]
head_ip=197.53.37.1
export RAY_USAGE_STATS_ENABLED=0
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost,$(printf '197.53.%s.1,' {37..44})"
export NO_PROXY="$no_proxy"
if [[ "$mode" != check ]]; then
    : "${RUN_ID:?Set the same timestamped RUN_ID on all eight nodes}"
    [[ "$RUN_ID" =~ ^[0-9]{8}_[0-9]{6}$ ]]
    log_dir="$ROOT/cache/work/${RUN_ID}_geo3k_full288_8x8/$(hostname -s)"
    mkdir -p "$log_dir"
    cd "$log_dir"
    export ASCEND_WORK_PATH="$log_dir/ascend" ASCEND_PROCESS_LOG_PATH="$log_dir/ascend/plog"
    mkdir -p "$ASCEND_PROCESS_LOG_PATH"
fi
if [[ "$mode" == node ]]; then
    npu-smi info >"$log_dir/npu-before.log"
    [[ $(grep -c 'No running processes found in NPU' "$log_dir/npu-before.log") == 8 ]] || { echo "Expected 8 idle NPUs" >&2; exit 1; }
    if pgrep -x raylet >/dev/null; then echo "Existing Ray node on $(hostname)" >&2; exit 1; fi
    common=(--block --disable-usage-stats --node-ip-address="$SLIME_HOST_IP" --num-cpus=96 --object-store-memory=34359738368)
    unset RAY_ADDRESS RAY_API_SERVER_ADDRESS
    if [[ "$SLIME_HOST_IP" == "$head_ip" ]]; then
        exec ray start --head --port=28654 --include-dashboard=true --dashboard-host=127.0.0.1 --dashboard-port=28653 --temp-dir="/tmp/g53-$RUN_ID" "${common[@]}" >"$log_dir/ray.log" 2>&1
    fi
    exec ray start --address="$head_ip:28654" "${common[@]}" >"$log_dir/ray.log" 2>&1
fi
export RAY_ADDRESS="$head_ip:28654"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the model directory}"
: "${PROMPT_DATA:?Set PROMPT_DATA to the training JSONL}"
: "${SLIME_ROOT:?Source activate.sh from the GLM-5.3 installation before starting Ray}"
NUM_ROLLOUT=${NUM_ROLLOUT:-1000}
ROLLOUT_SESSION_ID=${ROLLOUT_SESSION_ID:-$(python -c 'import uuid; print(uuid.uuid4().hex)')}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}

# Ray actors inherit these settings through the job's runtime environment.
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-$(python -c 'import secrets; print(secrets.token_urlsafe(32))')}"
export HCCL_OP_EXPANSION_MODE=AI_CPU SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export ASCEND_USE_FIA=1 GLM53_R3_DIRECT_WORKERS=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-256} DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-768}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600} HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-3600}
export ACL_DEVICE_SYNC_TIMEOUT=${ACL_DEVICE_SYNC_TIMEOUT:-3600}
# The colocated rollout and training communicators need separate port ranges.
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60099}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61099}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export USE_LIBUV=${USE_LIBUV:-0} CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export SLIME_ACCELERATOR=npu TMS_HOOK_MODE=preload TMS_PRESERVE_PRELOAD_MODE=1
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export TORCH_GLOO_LAZY_INIT=1 TASK_QUEUE_ENABLE=0
export GLM53_KDA_SEQUENCE_MODE=packed GLM53_KDA_FWD_HEAD_CHUNK_SIZE=1 GLM53_KDA_BWD_HEAD_CHUNK_SIZE=64
export GLM53_MOE_DISPATCH_CHUNK_SIZE=512 GLM53_EXPERT_TOKEN_CHUNK_SIZE=1024
export SGLANG_MEMORY_SAVER_CUDA_GRAPH=true SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
export SGLANG_NPU_PRE_OFFLOAD_FENCE=1 SGLANG_ENABLE_JIT_DEEPGEMM=False
export SGLANG_RUST_BUILD_MODE=never
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0

# The full checkpoint has 45 layers and 288 routed experts.
python - "$HF_CHECKPOINT/config.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    config = json.load(stream)
text = config.get("text_config", config)
for key, expected in (("num_hidden_layers", 45), ("n_routed_experts", 288), ("num_experts_per_tok", 8)):
    if text.get(key) != expected:
        raise SystemExit(f"Expected GLM-5.3 Flash 300B {key}={expected}, got {text.get(key)!r}")
PY
source "$SLIME_ROOT/scripts/models/glm5.3-flash-300B.sh"

CLUSTER_ARGS=(
    --actor-num-nodes 8
    --actor-num-gpus-per-node 8
    --num-gpus-per-node 8
    --rollout-num-gpus 64
    --colocate
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --load "$HF_CHECKPOINT" --megatron-to-hf-mode raw --finetune --start-rollout-id 0
)

ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA"
    --input-key "${INPUT_KEY:-problem}"
    --label-key "${LABEL_KEY:-answer}"
    --apply-chat-template
    --multimodal-keys '{"image":"images"}'
    --rm-type "${RM_TYPE:-deepscaler}"
    --seed 522
    --num-rollout "$NUM_ROLLOUT"
    --num-steps-per-rollout 1
    --rollout-session-id "$ROLLOUT_SESSION_ID"
    --rollout-batch-size 16
    --n-samples-per-prompt 8
    --global-batch-size 128
    --micro-batch-size 1
    --rollout-max-response-len 2048
    --rollout-temperature 1
    --rollout-top-p 1
    --rollout-top-k -1
    --rollout-seed 42
    --rollout-max-prompt-len 2048
    --rollout-max-context-len 4096
)
CHAT_TEMPLATE_KWARGS=${CHAT_TEMPLATE_KWARGS:-'{}'}
ROLLOUT_ARGS+=(--apply-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")

GRPO_ARGS=(
    --advantage-estimator grpo
    --pg-loss-type reinforce
    --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0
    --eps-clip 0.2 --eps-clip-high 0.2
    --tis-clip-low 0 --tis-clip 2.0
)

PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 4
    --decoder-first-pipeline-num-layers 12
    --decoder-last-pipeline-num-layers 11
    --context-parallel-size 1
    --expert-model-parallel-size 16
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --seq-length 4096
    --max-position-embeddings 65536
    --use-dynamic-batch-size
    --max-tokens-per-gpu 4096
    --log-probs-max-tokens-per-gpu 4096
    --data-pad-size-multiplier 128
    --log-probs-chunk-size 256
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8 --clip-grad 1.0
    --no-load-optim
    --no-load-rng
    --no-save-optim
    --freeze-params-name-list 'model.visual.*'
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-pin-cpu-grads --no-pin-cpu-params
    --overlap-cpu-optimizer-d2h-h2d
)

SGLANG_ARGS=(
    # Each TP16 engine spans two 8-NPU nodes.
    --rollout-num-gpus-per-engine 16
    --sglang-device npu
    --sglang-attention-backend ascend
    --sglang-dp-size 1 --sglang-attn-dp-size 16
    --sglang-moe-a2a-backend deepep
    --sglang-ep-size 16 --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1
    --sglang-mm-enable-dp-encoder
    --sglang-disable-shared-experts-fusion
    --sglang-weight-loader-prefetch-checkpoints
    --sglang-weight-loader-prefetch-num-threads 1
    --sglang-mem-fraction-static 0.65
    --sglang-context-length 4096
    --sglang-max-running-requests 64
    --sglang-chunked-prefill-size 8192
    --sglang-disable-overlap-schedule
    --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64
    --sglang-page-size 512
    --sglang-mamba-track-interval 512
    --sglang-mamba-full-memory-ratio 1.0
    --sglang-hybrid-cache-checkpoints-level 3
    --sglang-disable-prefill-cuda-graph
    --sglang-kv-cache-dtype bfloat16
    --sglang-watchdog-timeout 1200
    --sglang-server-concurrency 512
)

TRAINING_ARGS=(
    --router-policy round_robin
    --attention-dropout 0
    --hidden-dropout 0
    --bf16
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --rollout-health-check-first-wait 600
    --rollout-health-check-interval 600
    --rollout-health-check-timeout 600
    --distributed-timeout-minutes 60
    --update-weight-buffer-size 268435456
    --update-weight-mode full --update-weight-transport nccl
    --rollout-data-transport object-store
    --use-rollout-routing-replay
    --routing-replay-prefetch-microbatches 1
)

TRAIN_ENV_JSON=$(python - <<'PY'
import json
import os

settings = dict(
    BASH_ENV="/dev/null",
    HCCL_OP_EXPANSION_MODE="AI_CPU",
    GLM53_CONV_BACKEND="ascendc",
    GLM53_MHC_BACKEND="ascendc",
    GLM53_KPOOL_BACKEND="ascendc",
    GLM53_SWIGLU_BACKEND="ascendc",
    GLM53_MOE_DISPATCH_CHUNK_SIZE="512",
    GLM53_EXPERT_TOKEN_CHUNK_SIZE="1024",
    GLM53_KDA_SEQUENCE_MODE="packed",
    TASK_QUEUE_ENABLE="0",
    HCCL_HOST_SOCKET_PORT_RANGE="9200-9299",
    HCCL_NPU_SOCKET_PORT_RANGE="9300-9399",
)
settings.update({k: v for k, v in os.environ.items() if k.startswith("GLM53_")})
settings.update(json.loads(os.environ.get("TRAIN_ENV_JSON", "{}")))
print(json.dumps(settings))
PY
)
CLUSTER_ARGS+=(--train-env-vars "$TRAIN_ENV_JSON")

RUNTIME_ENV=$(python - <<'PY'
import json
import os

prefixes = ("GLM53_", "SGLANG_", "TMS_", "HCCL_", "FLA_NPU_")
worker_keys = {
    "RAY_ADDRESS", "ACL_DEVICE_SYNC_TIMEOUT", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_USE_FIA", "CUDA_DEVICE_MAX_CONNECTIONS",
    "DEEPEP_HCCL_BUFFSIZE", "GLOO_SOCKET_IFNAME", "OMP_NUM_THREADS", "PYTORCH_NPU_ALLOC_CONF",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO",
    "SLIME_ACCELERATOR", "SLIME_DESTROY_WORLD_PROCESS_GROUP", "TOKENIZERS_PARALLELISM",
    "TORCH_DEVICE_BACKEND_AUTOLOAD", "TORCH_GLOO_LAZY_INIT", "TASK_QUEUE_ENABLE", "USE_LIBUV",
}
env = {k: v for k, v in os.environ.items() if k.startswith(prefixes) or k in worker_keys}
print(json.dumps({"env_vars": env}))
PY
)
ARGS=("${MODEL_ARGS[@]}" "${CLUSTER_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
      "${PERF_ARGS[@]}" "${GRPO_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${TRAINING_ARGS[@]}" "$@")
if [[ "$mode" == check ]]; then
    exec python - "${ARGS[@]}" <<'PY'
import sys
from slime.backends.sglang_utils.arguments import add_sglang_arguments
from slime.utils.arguments import parse_args
import argparse
parser = add_sglang_arguments(argparse.ArgumentParser(add_help=False))
unused = [arg for arg in parser.parse_known_args()[1] if arg.startswith("--sglang-")]
if unused:
    raise SystemExit(f"Unknown SGLang options: {unused}")
args = parse_args()
for key in ("pin_cpu_grads", "pin_cpu_params", "actor_num_nodes", "actor_num_gpus_per_node", "num_experts",
            "tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size",
            "expert_model_parallel_size", "sglang_tp_size", "sglang_attn_dp_size", "sglang_ep_size"):
    print(f"CHECK {key}={getattr(args, key)}")
assert args.pin_cpu_grads is False and args.pin_cpu_params is False
PY
fi
[[ "$SLIME_HOST_IP" == "$head_ip" ]]
python - <<'PY'
import os
import ray
ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
actual = {n["NodeManagerAddress"]: n["Resources"].get("NPU", 0) for n in ray.nodes() if n["Alive"]}
expected = {f"197.53.{n}.1": 8 for n in range(37, 45)}
if actual != expected:
    raise SystemExit(f"Expected 8 x 8 Ray inventory, got {actual}")
ray.shutdown()
PY
exec ray job submit --address http://127.0.0.1:28653 --submission-id="geo3k-$RUN_ID" --runtime-env-json "$RUNTIME_ENV" -- python -u "$SLIME_ROOT/train.py" "${ARGS[@]}" >"$log_dir/launcher.log" 2>&1
