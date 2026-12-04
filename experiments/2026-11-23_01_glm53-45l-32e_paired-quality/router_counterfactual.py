import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
sys.path.insert(0,'/mnt/share/l00804615/conda/envs/lhw_glm_53_flash_native/lib/python3.12/site-packages')
import torch
from safetensors import safe_open
from contextlib import ExitStack
torch.set_num_threads(4)
archive=root.parent/'20261121_single_node_eight_sim'
tr=next((archive/'parity-data').glob('*/layer-trace/sglang-*.pt'))
obs=torch.load(tr,map_location='cpu',weights_only=True)
import torch.nn.functional as F
w=Path('/mnt/weight/GLM-5.3-Flash-BF16-top32');parent=w.with_name('GLM-5.3-Flash-BF16')
x=obs['tensors']['03/mlp/input'].reshape(1,-1).float()
recorded=obs['tensors']['03/mlp/output'].reshape(1,-1).float()
mapping=json.loads((work/'prune-mapping-check.json').read_text())['layers'][0]['ids']
ref=json.loads((tr.parent.parent/'first-moe-ep2-operator-probe.json').read_text())['ids']
def replay(d):
 index=json.loads((d/'model.safetensors.index.json').read_text())['weight_map'];prefix='model.language_model.layers.3.mlp.'
 def tensor(s):
  k=prefix+s
  with safe_open(str(d/index[k]),framework='pt',device='cpu') as f:return f.get_tensor(k).float()
 logits=F.linear(x,tensor('gate.weight')).flatten().to(torch.bfloat16).float()
 s=logits.sigmoid();ids=(s+tensor('gate.e_score_correction_bias')).topk(8).indices
 p=s[ids]/s[ids].sum()
 def expert(name):
  gate=F.linear(x,tensor(name+'.gate_proj.weight')).clamp(max=10)
  up=F.linear(x,tensor(name+'.up_proj.weight')).clamp(-10,10)
  return F.linear(F.silu(gate)*up,tensor(name+'.down_proj.weight'))
 routed=sum(float(a)*expert(f'experts.{i}') for i,a in zip(ids.tolist(),p))
 return 2.5*routed+expert('shared_experts'),ids.tolist(),p.tolist()
a,i,p=replay(w);b,j,q=replay(parent)
def rel(u,v):return float((u-v).norm()/v.norm())
assert set(i)==set(ref),(i,ref)
out=dict(archive=str(tr),archive_prompt_tokens=len(obs['prompt']),layer=3,position=obs['token_position'],native_ids_ref=ref,pruned_ids=i,pruned_mapped=[mapping[z] for z in i],full_ids=j,overlap=len(set(j)&{mapping[z] for z in i}),retained_full_gate_mass=sum(prob for prob,k in zip(q,j) if k in mapping),rel_l2_pruned_vs_recording=rel(a,recorded),rel_l2_pruned_vs_full=rel(a,b),cosine_pruned_vs_full=float(F.cosine_similarity(a,b)),max_abs_pruned_vs_full=float((a-b).abs().max()),method='CPU FP32 experts; BF16-rounded router logits; full and pruned branches conditioned on identical real activation')
(work/'router-counterfactual.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
