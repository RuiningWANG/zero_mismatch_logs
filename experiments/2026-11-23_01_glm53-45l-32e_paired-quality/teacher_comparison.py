import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
import math
out=[]
for c in (1,19,34):
 arms=[]
 for arm in ("native","aligned"):
  f=work/arm/f'teacher-{c}.json'
  if f.exists():
   rec=json.loads(f.read_text()); x=rec['input_logprobs'];j=next(i for i,z in enumerate(x) if z[1]==154842);z=x[j:];assert ''.join(t[2] for t in z)==rec['suffix']
   arms.append(z)
 if len(arms)<2:continue
 a,b=arms;assert [v[1] for v in a]==[v[1] for v in b]
 d=[y[0]-x[0] for x,y in zip(a,b)]
 out.append(dict(case=c,ntokens=len(a),native_mean_nll=-sum(x[0] for x in a)/len(a),aligned_mean_nll=-sum(x[0] for x in b)/len(b),max_abs_delta=max(map(abs,d)),mean_abs_delta=sum(map(abs,d))/len(a),tokens=[dict(text=x[2],id=x[1],native=x[0],aligned=y[0],delta=y[0]-x[0]) for x,y in zip(a,b)]))
(work/'teacher-comparison.json').write_text(json.dumps(out,indent=2))
print([{k:v for k,v in x.items() if k!='tokens'} for x in out])