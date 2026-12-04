#!/usr/bin/env bash
set -eu
node=$1
dir=$(dirname "$0")
test_dir=$2
log=$dir/node$node-bootstrap.log
echo "Preflight: waiting for node $node communication probe" >"$log"
bash "$dir/script/run-glm53-8node-validate-first3.sh" --check >>"$log" 2>&1
while [[ ! -s "$test_dir/$node-exit" ]]; do sleep 2; done
[[ $(cat "$test_dir/$node-exit") == 0 ]] || { echo "Node probe failed" >>"$log"; exit 1; }
export LOG_ROOT="$dir/logs"
exec bash "$dir/driver-topology.sh" bash "$dir/script/run-glm53-8node-validate-first3.sh" --run-id "$(basename "$dir")" >>"$log" 2>&1
