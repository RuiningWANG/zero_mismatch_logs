#!/usr/bin/env bash
set -eo pipefail
CODE_ROOT=$(cd "$(dirname "$0")" && pwd -P)
DEPS_ROOT=/mnt/share/l00804615/glm5.3flash_release
CANN_ROOT="$DEPS_ROOT/cann/9.2.0/cann-9.2.0"
CONDA_ENV="$DEPS_ROOT/conda"
FULL_COMM_IFNAME=enp39s0f0
node_ip=197.13.35.1
NODE_IPS=("$node_ip")
node_log="$CODE_ROOT/logs"
export TMPDIR=$(mktemp -d /tmp/kda-slots-probe-XXXXXX)
source "$CODE_ROOT/script/env.sh"
glm53_eight_activate
export ASCEND_RT_VISIBLE_DEVICES=0
export TRITON_CACHE_DIR="$CODE_ROOT/cache/triton/node27"
exec "$CONDA_ENV/bin/python" -u "$CODE_ROOT/probe.py"
