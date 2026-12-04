#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || exit 2
REPO_ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
capture=$(realpath -- "$1")
output="$REPO_ROOT/all_logs/$(basename "$(dirname -- "$capture")")/frozen-dual-training.pt"
[[ "$capture" == "$REPO_ROOT"/all_logs/*/r3-fixed-length && -f "$capture/manifest.json" ]]
DEPS_ROOT=/mnt/share/l00804615/glm5.3_flash_native
SLIME_ROOT="$REPO_ROOT/slime"
CONDA_ENV=/mnt/share/l00804615/conda/envs/lhw_glm_53_flash_native
CANN_ROOT=/mnt/share/l00804615/cann/9.2.0/cann-9.2.0
FULL_COMM_IFNAME=enp39s0f0
NODE_IPS=(197.53.23.1 197.53.24.1)
rank=1
node_ip=197.53.24.1
run="$REPO_ROOT/frozen-data-builder"
mkdir -p "$run"
export TMPDIR
TMPDIR=$(mktemp -d /tmp/glm53-ep16-replay.XXXXXX)
export TORCH_EXTENSIONS_DIR="$run/ep16-torch-extensions-node$rank"
export TRITON_CACHE_DIR="$run/ep16-triton-node$rank"
export HF_MODULES_CACHE="$run/ep16-hf-modules-node$rank"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$HF_MODULES_CACHE"

source "$REPO_ROOT/runtime-export-eight/lh-eight-node-env.sh"
export GLM53_PARITY_ARM=aligned GLM53_FULL_C2_ALIGNMENT=1 GLM53_TMS_PAGEABLE_BACKUP=1
glm53_eight_activate
export ASCEND_RT_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export GLM53_NATIVE_ROOT="/mnt/share/w00876333/glm5.3/full_laryer_zer_mismatch"
export HCCL_HOST_SOCKET_PORT_RANGE=9200-9299 HCCL_NPU_SOCKET_PORT_RANGE=9300-9399

manifest="$GLM53_NATIVE_ROOT/runtime-export-eight/ascend_package_load.ini"
target="$CANN_ROOT/aarch64-linux/conf/ascend_package_load.ini"
cd "$SLIME_ROOT"
exec unshare --mount --propagation private bash -euc '
    mount --bind "$1" "$2"
    mount -o remount,bind,ro "$2"
    shift 2
    exec "$@"
' glm53-ep16 "$manifest" "$target" \
    "$CONDA_ENV/bin/python" "$REPO_ROOT/diagnostics/build_frozen_dual_training.py" \
    "$REPO_ROOT/historical-request-plan/workload.json" "$capture" "$output"
