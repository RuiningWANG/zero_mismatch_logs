#!/usr/bin/env bash
# Extend Ray's dashboard readiness polling window in this launcher namespace.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
original=/site/native/env/envs/glm53/lib/python3.12/site-packages/ray/_private/services.py
private="$root/ray-head-startup/services.py"
if [[ ${1:-} == --aligned ]]; then
    shift
    original="$root/aligned/dependencies/ray-runtime/ray/_private/services.py"
    private="$root/ray-head-startup/aligned-services.py"
fi
exec unshare --mount --propagation private bash -eu -c '
    private=$1
    original=$2
    shift 2
    mount --bind "$private" "$original"
    mount -o remount,bind,ro "$original"
    export PYTHONDONTWRITEBYTECODE=1
    exec "$@"
' -- "$private" "$original" "$@"
