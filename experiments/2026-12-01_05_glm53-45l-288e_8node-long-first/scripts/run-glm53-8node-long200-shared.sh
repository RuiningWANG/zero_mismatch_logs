#!/usr/bin/env bash
# The shared checkpoint directory is the logical path in the original eight-node recipe.
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd -P)
export NUM_ROLLOUT=200 GLM53_CHECKPOINT_INTERVAL=10 GLM53_SAVE_TRAIN_DATA=0 GLM53_PROFILE_ONE_STEP=1
# env.sh reuses the cache only after this run exits successfully and verifies the same toolkit.
export GLM53_TORCH_EXTENSIONS_REUSE_RUN=1201_gate3_214547
if [[ $# -ge 2 && $1 == --run-id ]]; then
    export GLM53_PROFILE_LOG_DIR="$script_dir/../all_logs/$2/operator-profile-training"
fi
exec /bin/bash "$script_dir/run-glm5.3-flash-300B-8nodes-geo3k-long200-sharedtp1-profile-first.sh" "$@"
