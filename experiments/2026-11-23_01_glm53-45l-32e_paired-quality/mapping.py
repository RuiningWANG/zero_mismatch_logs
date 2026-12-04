import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
import struct,functools
w=Path('/mnt/weight/GLM-5.3-Flash-BF16-top32');parent=w.with_name('GLM-5.3-Flash-BF16')
indices={d:json.loads((d/'model.safetensors.index.json').read_text())['weight_map'] for d in (w,parent)}
@functools.lru_cache(maxsize=None)
def header(path):
 with path.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];return 8+n,json.loads(f.read(n))
def tensor(d,k,head=None):
 p=d/indices[d][k];off,hd=header(p);a,b=hd[k]['data_offsets']
 with p.open('rb') as f:
  f.seek(off+a);return f.read(b-a if head is None else min(head,b-a))
def rows(d,k,n):
 t=tensor(d,k);return [t[i:i+len(t)//n] for i in range(0,len(t),len(t)//n)]
data=[]
for layer in range(3,45):
 prefix=f'model.language_model.layers.{layer}.mlp.';k=prefix+'gate.weight'
 cr=rows(w,k,32);pr=rows(parent,k,288);index={row:i for i,row in enumerate(pr)};ids=[index.get(row) for row in cr]
 cb=rows(w,prefix+'gate.e_score_correction_bias',32);pb=rows(parent,prefix+'gate.e_score_correction_bias',288)
 row=dict(layer=layer,ids=ids,bias_matches=sum(i is not None and cb[e]==pb[i] for e,i in enumerate(ids)),samples=[])
 if layer in [3,20,44]:
  for e in [0,15,31]:
   i=ids[e]
   if i is None:continue
   for op in ['gate','up','down']:
    a=prefix+f'experts.{e}.{op}_proj.weight';b=prefix+f'experts.{i}.{op}_proj.weight'
    row['samples'].append([e,i,op,tensor(w,a,16384)==tensor(parent,b,16384)])
 data.append(row)
out=dict(layers=data,unmatched_router=sum(i is None for r in data for i in r['ids']),bias_match=sum(r['bias_matches'] for r in data),slices=sum(x[-1] for r in data for x in r['samples']),n_slices=sum(len(r['samples']) for r in data))
(work/'prune-mapping-check.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='layers'}))
