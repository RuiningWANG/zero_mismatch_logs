#!/usr/bin/env bash
set -euo pipefail

# Keep the eight-node recipe's workload and scale its physical rank counts.
DEPS_ROOT=/mnt/share/l00804615/glm5.3_flash_native
NATIVE_ROOT="$DEPS_ROOT/slime-ascend"
CONDA_ENV=/mnt/share/l00804615/conda/envs/lhw_glm_53_flash_native
EIGHT_WORK_ROOT=/mnt/share/w00876333/glm5.3/full_laryer_zer_mismatch
SIM_ROOT=/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24
EXPORT_ROOT=/mnt/share/w00876333/glm5.3/20261117_full_layer_16_export
EIGHT_RUNTIME="$EIGHT_WORK_ROOT/runtime-export-eight"
C2_ROOT="$SIM_ROOT/c2-ep2-alignment"
SLIME_ROOT="$EIGHT_WORK_ROOT/slime"
HF_CHECKPOINT=/mnt/weight/GLM-5.3-Flash-BF16-top32
PROMPT_DATA=/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl
NUM_ROLLOUT=${NUM_ROLLOUT:-3}
[[ $NUM_ROLLOUT == 3 ]] || exit 2
DIAG_ROOT=/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24/nonzero-loss-three-steps-20261123
[[ $NUM_ROLLOUT =~ ^[1-9][0-9]*$ ]] || { echo 'NUM_ROLLOUT must be a positive integer' >&2; exit 2; }

source "$NATIVE_ROOT/slime/scripts/models/glm5.3-flash-300B.sh"
for index in "${!MODEL_ARGS[@]}"; do
    if [[ ${MODEL_ARGS[$index]} == --num-experts ]]; then MODEL_ARGS[$((index+1))]=32; fi
done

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

ARGS=(
    --actor-num-nodes 1 --actor-num-gpus-per-node 8 --colocate
    --train-env-vars "$TRAIN_ENV_JSON"
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$HF_CHECKPOINT" --load "$HF_CHECKPOINT" --megatron-to-hf-mode raw
    --finetune --start-rollout-id 0
    --no-load-optim --no-load-rng --no-save-optim --freeze-params-name-list 'model.visual.*'
    --prompt-data "$PROMPT_DATA" --input-key problem --label-key answer --apply-chat-template
    --multimodal-keys '{"image":"images"}' --rm-type deepscaler --seed 522
    --custom-reward-post-process-path diagnostic_hooks.grouped_signal
    --custom-megatron-before-train-step-hook-path diagnostic_hooks.observe_step
    --num-rollout "$NUM_ROLLOUT" --rollout-batch-size 16 --n-samples-per-prompt 8
    --global-batch-size 128 --micro-batch-size 1
    --rollout-max-response-len 2048 --rollout-temperature 1 --rollout-top-p 1
    --rollout-max-prompt-len 2048 --rollout-max-context-len 4096
    --advantage-estimator grpo --pg-loss-type reinforce
    --rollout-data-transport object-store --use-rollout-routing-replay
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 4
    --decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 11
    --context-parallel-size 1 --expert-model-parallel-size 2 --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --seq-length 4096 --max-position-embeddings 65536
    --use-dynamic-batch-size --max-tokens-per-gpu 4096 --data-pad-size-multiplier 128
    --log-probs-chunk-size 256
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --use-precision-aware-optimizer
    --no-pin-cpu-grads --no-pin-cpu-params --overlap-cpu-optimizer-d2h-h2d
    --rollout-num-gpus-per-engine 2
    --sglang-device npu --sglang-attention-backend ascend --sglang-tp-size 2
    --sglang-dp-size 2 --sglang-ep-size 2 --sglang-enable-dp-attention
    --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1
    --sglang-mm-enable-dp-encoder --sglang-disable-shared-experts-fusion
    --sglang-weight-loader-prefetch-checkpoints --sglang-weight-loader-prefetch-num-threads 1
    --sglang-mem-fraction-static 0.65 --sglang-context-length 4096
    # DP2 preserves the original 256 prefill tokens and four requests per DP lane.
    --sglang-max-running-requests 8 --sglang-chunked-prefill-size 512
    --sglang-disable-overlap-schedule --sglang-cuda-graph-bs 1 2 4
    --sglang-page-size 64 --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200
    --attention-dropout 0 --hidden-dropout 0 --bf16
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
    --distributed-timeout-minutes 60 --update-weight-buffer-size 1073741824
    --check-weight-update-equal --sglang-enable-deterministic-inference
    --rollout-health-check-first-wait 2400
)

trace_first_moe=0
case "${1:-}" in
    --print-command)
        printf '%q ' "$CONDA_ENV/bin/python" -u "$SLIME_ROOT/train.py" "${ARGS[@]}"
        printf '\n'
        exit 0
        ;;
    --trace-first-moe) trace_first_moe=1 ;;
    --check|"") ;;
    *) echo "Usage: $0 [--check|--print-command|--trace-first-moe]" >&2; exit 2 ;;
esac

for file in "$HF_CHECKPOINT/config.json" "$HF_CHECKPOINT/model.safetensors.index.json" \
    "$PROMPT_DATA" "$SLIME_ROOT/train.py" "$EXPORT_ROOT/overlay/sitecustomize.py" \
    "$C2_ROOT/source-manifest.json" "$C2_ROOT/preflight/numerical/strict_loss_audit.py" \
    "$EIGHT_RUNTIME/tms-host-backup/torch_memory_saver_hook_mode_preload.abi3.so"; do
    [[ -r $file ]] || { echo "Cannot read $file" >&2; exit 2; }
done
[[ -x $CONDA_ENV/bin/python ]] || { echo "Cannot execute $CONDA_ENV/bin/python" >&2; exit 2; }

/usr/bin/python3 -I -S - "$HF_CHECKPOINT" "$PROMPT_DATA" "$C2_ROOT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

weights, data, c2 = map(Path, sys.argv[1:])
config = json.loads((weights / "config.json").read_text())
text = config.get("text_config", config)
assert text["num_hidden_layers"] == 45
assert text["n_routed_experts"] == 32 and text["num_experts_per_tok"] == 8
assert text.get("dtype", text.get("torch_dtype")) == "bfloat16"
assert not config.get("quantization_config") and not text.get("quantization_config")
index = json.loads((weights / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
assert shards and all((weights / shard).is_file() for shard in shards)
with data.open() as samples:
    for _ in range(16):
        sample = json.loads(next(samples))
        assert all(key in sample for key in ("problem", "answer", "images"))
manifest = json.loads((c2 / "source-manifest.json").read_text())
for relative, expected in manifest["files_sha256"].items():
    source = (c2 / relative).resolve(strict=True)
    assert source.is_relative_to(c2.resolve())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, relative
print(f"Verified 45-layer BF16 top32, {len(shards)} shards, Geo3K schema, and staged C2 source hashes.")
PY

[[ ${1:-} != --check ]] || exit 0
if (( trace_first_moe )); then
    trace_case="$SIM_ROOT/first-geo3k-trace.json"
    [[ -r $trace_case && $NUM_ROLLOUT -le 2 ]] || {
        echo 'First-MoE trace requires the frozen Geo3K prompt and at most two rollouts.' >&2
        exit 2
    }
    # This probe compares the final prompt token before the first decode.
    for index in "${!ARGS[@]}"; do
        if [[ ${ARGS[$index]} == --rollout-max-response-len ]]; then
            ARGS[$((index+1))]=16
            break
        fi
    done
fi
if (( $(date +%s) < $(date -d '2026-11-21 11:40:00 +0800' +%s) )); then
    echo 'The experiment is authorized from 11:40 Beijing time.' >&2
    exit 75
fi

# Reuse the eight-node package selection in this job's mount namespace.
cann_manifest="$EIGHT_WORK_ROOT/runtime/cann-no-optional-hybm/ascend_package_load.ini"
shared_cann_manifest=/mnt/share/l00804615/cann/9.2.0/cann-9.2.0/aarch64-linux/conf/ascend_package_load.ini
if [[ ! $cann_manifest -ef $shared_cann_manifest ]]; then
    IFS=' ' read -r manifest_digest _ < <(sha256sum "$cann_manifest")
    [[ $manifest_digest == 015f700accc4e96e11b8f580c108728012734057e6e0cdc7be616e796337f4ff ]] || {
        echo 'Unexpected eight-node CANN package manifest digest.' >&2
        exit 2
    }
    exec unshare --mount --propagation private bash -euc '
        mount --bind -- "$1" "$2"
        mount -o remount,bind,ro -- "$2"
        printf "[glm53] Mounted the eight-node CANN package manifest in the job namespace.\n"
        exec bash "$3" "$4"
    ' glm53-sim-cann "$cann_manifest" "$shared_cann_manifest" "$(realpath -- "$0")" "${1:-}"
fi

export LOG_ROOT="$DIAG_ROOT/all_logs"
export HCCL_EXEC_TIMEOUT=3600 HCCL_CONNECT_TIMEOUT=3600 ACL_DEVICE_SYNC_TIMEOUT=3600
export GLM53_BI_DEPS=/mnt/share/w00876333/glm5.3/2026-11-14/11-50-31-batch-invariance/deps
export RAY_NODE_IP
RAY_NODE_IP=$(ip -j -4 addr show dev enp39s0f0 | /usr/bin/python3 -I -S -c \
    'import json, sys; print(next(a["local"] for i in json.load(sys.stdin) for a in i["addr_info"] if a["scope"] == "global"))')

source "$SIM_ROOT/runtime/lh-ascend-runtime.sh"
SLIME_ROOT="$EIGHT_WORK_ROOT/slime"
export GLM53_NATIVE_ROOT="$EIGHT_WORK_ROOT" GLM53_WORK_ROOT="$EXPORT_ROOT"
export PYTHONPATH="$C2_ROOT:$EIGHT_RUNTIME/overlay:$EXPORT_ROOT/overlay:$EXPORT_ROOT:$GLM53_BI_DEPS/python:$EIGHT_RUNTIME/tms-host-backup:$SLIME_ROOT/scripts/lib/glm53/runtime:$SLIME_ROOT:$PYTHONPATH"
export PYTHONPATH="$PYTHONPATH:$DIAG_ROOT"
export GLM53_PARITY_ARM=aligned GLM53_BI_KDA_MODE=per-sequence GLM53_BI_KDA_DECODE_PER_SEQUENCE=1
export GLM53_R3_DIRECT_WORKERS=1
export GLM53_KDA_GROUPED_CONV=1 GLM53_KDA_GROUPED_RECURRENCE=1
export GLM53_TUNE_KDA_ZERO_STATE=1 GLM53_TUNE_KDA_TILE=64
export GLM53_SHARED_TRAIN_KDA=1 GLM53_SHARED_TRAIN_KDA_NORM=1 GLM53_SHARED_TRAIN_KDA_INPUTS=1
export GLM53_SHARED_TRAIN_SWIGLU=1 GLM53_SHARED_TRAIN_MLA_NORM=1 GLM53_SHARED_TRAIN_MOE=1
export GLM53_REPLAY_SERVING_MOE_EP2=1
export GLM53_SHARED_TRAIN_SCORE=1 GLM53_SHARED_TRAIN_VISION=1
export GLM53_STRICT_INDEXER=1 GLM53_STRICT_SPARSE_ATTENTION=1 GLM53_STRICT_FINAL_MEAN=1
export GLM53_STRICT_SGLANG_BI=1 GLM53_STRICT_KDA_RADIX=1 GLM53_STRICT_KPOOL_CACHE=1
export GLM53_STRICT_KPOOL_DECODE=1 GLM53_STRICT_DECODE_INDEXER_WEIGHTS=1
export GLM53_STRICT_KDA_PROJECT=0 GLM53_STRICT_MLA_PROJECT=0 GLM53_STRICT_DENSE_PROJECT=0 GLM53_STRICT_MOE_PROJECT=0
export SGLANG_HEALTH_CHECK_TIMEOUT=540 GLM53_FULL_ZERO_UPDATE=0
unset GLM53_TMS_TEST_PAGEABLE GLM53_FULL_LAYER_TRACE_CASES
if (( trace_first_moe )); then
    export GLM53_FULL_LAYER_TRACE_CASES="$trace_case" GLM53_SIM_CHECKPOINT="$HF_CHECKPOINT"
fi

export GLM53_STRICT_LOSS_AUDIT=1 GLM53_STRICT_ALL_SAMPLE_AUDIT=0
export GLM53_PHASE_DIR="$DIAG_ROOT/parity-data/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$GLM53_PHASE_DIR"
if (( NUM_ROLLOUT <= 2 )); then
    ARGS+=(--save-debug-train-data "$GLM53_PHASE_DIR/train_data/{rollout_id}.pt")
fi

glm53_submit
