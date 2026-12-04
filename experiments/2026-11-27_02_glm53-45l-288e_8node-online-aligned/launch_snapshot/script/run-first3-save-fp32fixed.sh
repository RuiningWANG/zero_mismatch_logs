#!/usr/bin/env bash
set -euo pipefail
export GLM53_SAVE_TRAIN_DATA=1 NUM_ROLLOUT=3 GLM53_CHECKPOINT_INTERVAL=3 GLM53_PROFILE_ONE_STEP=0
[[ ! -s '/mnt/share/w00876333/glm5.3/full_laryer_zero_mismatch_1126/checkpoints/long150_fp32fixed/latest_checkpointed_iteration.txt' ]] || { echo 'Initial three steps already checkpointed; use the resumable long150 wrapper'; exit 2; }
deadline=$(date -d '2026-11-27 09:00:00 +0800' +%s)
remaining=$((deadline-$(date +%s)))
(( remaining > 0 )) || { echo 'Allocated resource window has ended' >&2; exit 2; }
exec timeout --signal=TERM --kill-after=30s "$remaining" bash '/mnt/share/w00876333/glm5.3/full_laryer_zero_mismatch_1126/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-fp32fixed.sh' "$@"
