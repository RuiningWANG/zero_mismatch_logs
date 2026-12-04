#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../kda_tuning_1201"
trap 'rc=$?; printf "%s\n" "$rc" >"$here/campaign.exit"' EXIT
while [[ ! -s "$here/native.exit" ]]; do
    [[ ! -e records/stop_after_noon.json ]] || exit 75
    sleep 10
done
[[ $(cat "$here/native.exit") == 0 && -s records/attn1201_r1_native.json ]]
npu-smi info >"$here/before_queue.txt"
run_one() {
    local arm=$1 fixture=$2 aligned=$3 label=attn1201_r1_$1
    [[ ! -e records/stop_after_noon.json ]] || exit 75
    [[ -s "records/$label.json" ]] && return 0
    local inventory
    inventory=$(npu-smi info)
    [[ $(grep -c 'No running processes found in NPU [0-3] ' <<<"$inventory") -eq 4 ]] || return 75
    printf '%s\t%s\tstart\n' "$(date -Is)" "$arm" >>"$here/timeline.tsv"
    python3 -u allocation.py "$label" python3 -u -c \
     'import sys; from pathlib import Path; from run_arm import run; run(sys.argv[1],Path(sys.argv[2]).resolve(),steps=5,aligned=(sys.argv[3]=="1"))' \
     "$label" "$fixture" "$aligned" >"$here/$arm.log" 2>&1
    printf '%s\t%s\tdone\n' "$(date -Is)" "$arm" >>"$here/timeline.tsv"
}
run_one final optimized2 1
run_one attention "$here/arms/sim2_ab_attention" 0
run_one kda_serve "$here/arms/sim2_ab_kda_serve" 0
for arm in kda_conv kda_recurrent kda_norm index_projection kpool_cache sparse_paged kda_serve_serial kda_serve_batched; do
    run_one "$arm" "$here/arms/sim2_ab_$arm" 0
done
run_one native_repeat ../sim2_native 0
npu-smi info >"$here/final_npu_inventory.txt"
