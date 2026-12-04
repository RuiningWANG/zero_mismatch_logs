#!/usr/bin/env bash
# Run in the four-layer experiment workspace after assembling the chosen checkout.
# Usage: bash reproduce.sh <selected checkout from records/kda_selection.json> independent_01
set -euo pipefail
cd "$(dirname "$0")"
arm=${1:?supply the verified checkout name}
prefix=${2:?supply a new repetition name}
[[ $arm == portable || $arm == optimized2 ]]
[[ $prefix =~ ^[a-zA-Z0-9_]+$ ]]
[[ -s "records/${arm}_source.json" ]]
[[ ! -e records/stop_after_noon.json ]] || exit 75
python3 - "$arm" <<'PY'
import hashlib,json,subprocess,sys
from pathlib import Path
arm=Path(sys.argv[1])
manifest=json.loads((Path('records')/(arm.name+'_source.json')).read_text())
link=arm/'src/sglang'
if not link.exists():
    target=Path(manifest['checkout'])
    if not link.is_symlink() or link.resolve(strict=False)!=target or target.exists():
        raise RuntimeError('The measured checkout path has been replaced')
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['git','clone','--branch','perf/glm53-kda-ascend950-1201',
                    '--single-branch','https://github.com/RuiningWANG/sglang.git',str(target)],check=True)
    subprocess.run(['git','-C',str(target),'checkout','--detach',manifest['commit']],check=True)
sgl=link.resolve(strict=True)
assert subprocess.check_output(['git','-C',str(sgl),'rev-parse','HEAD'], text=True).strip()==manifest['commit']
assert not subprocess.check_output(['git','-C',str(sgl),'status','--porcelain'], text=True).strip()
for path,entry in manifest['sources'].items():
    assert hashlib.sha256((sgl/'python'/path).read_bytes()).hexdigest()==entry['sha256']
for name,digest in manifest['scripts'].items():
    assert hashlib.sha256((arm/'script'/name).read_bytes()).hexdigest()==digest
PY
mkdir -p logs records
for side in native_a final_a final_b native_b; do
    label="${prefix}_${side}"
    if [[ $side == native_* ]]; then
        python3 allocation.py "$label" python3 run_arm.py "$label" ../sim2_native --native
    else
        python3 allocation.py "$label" python3 run_arm.py "$label" "$arm"
    fi
done
python3 compare_steps.py records/"${prefix}"_{native_a,final_a,final_b,native_b}.json
python3 allocation.py "${prefix}_update" python3 run_arm.py "${prefix}_update" "$arm" --update
