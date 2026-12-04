#!/usr/bin/env bash
set -euo pipefail
CODE_ROOT="/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125"
TEST_ROOT="/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125/validation/20261126_dual_ep16"
ONLINE_ROOT="$TEST_ROOT/weight-update-vision-rope"
SCRIPT_DIR="$TEST_ROOT"
REPO_ROOT="$CODE_ROOT"
DEPS_ROOT="/mnt/share/l00804615/glm5.3flash_release"
SLIME_ROOT="$CODE_ROOT/src/slime-ascend/slime"
CONDA_ENV="$DEPS_ROOT/conda"
CANN_ROOT="$DEPS_ROOT/cann/9.2.0/cann-9.2.0"
FULL_COMM_IFNAME=enp39s0f0
NODE_IPS=(197.53.23.1 197.53.24.1)
LOG_ROOT="$TEST_ROOT/logs"
HF_CHECKPOINT=/mnt/weight/GLM-5.3-Flash-BF16
PROMPT_DATA=/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl
export GLM53_ZERO_MISMATCH=1 GLM53_PARITY_ARM=aligned
source "$ONLINE_ROOT/args.sh"
source "$ONLINE_ROOT/launch_common.sh"
glm53_eight_submit "$@"
