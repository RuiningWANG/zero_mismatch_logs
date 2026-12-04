import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
import importlib.util,types,collections,math
sys.path.insert(0,'/mnt/share/l00804615/conda/envs/lhw_glm_53_flash_native/lib/python3.12/site-packages')
rm=Path('/mnt/share/w00876333/glm5.3/full_laryer_zer_mismatch/slime/slime/rollout/rm_hub');pkg=types.ModuleType('paired_rm');pkg.__path__=[str(rm)];sys.modules['paired_rm']=pkg
def module(n):
 spec=importlib.util.spec_from_file_location('paired_rm.'+n,rm/(n+'.py'));mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod
mu=module('math_utils');score=module('deepscaler').get_deepscaler_rule_based_reward
def rows(raw):
 logp=raw['meta_info']['output_token_logprobs'];return [t[1] for t in logp]
def summarize(raw,label):
 s=raw['text'];ids=rows(raw);grams=list(zip(ids,ids[1:],ids[2:],ids[3:]));meta=raw['meta_info'];end=s.split('</think>')[-1] if '</think>' in s else s.split('###Response')[1] if '###Response' in s else None
 return dict(n=len(ids),prompt=meta['prompt_tokens'],finish=meta['finish_reason'],reward=score(s,label),boxed=mu.extract_answer(end) if end is not None else None,delimiter=end is not None,head=s[:140],tail=s[-160:],repeated_4gram=round(1-len(set(grams))/max(1,len(grams)),5),first5=meta['output_top_logprobs'][0])
def compare(a,b):
 aa=rows(a);bb=rows(b);n=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)));first=a['meta_info']['output_top_logprobs'];second=b['meta_info']['output_top_logprobs'];ds=[]
 for i in range(min(n+1,len(first),len(second))):
  x={z[1]:z[0] for z in first[i]};y={z[1]:z[0] for z in second[i]};ds.extend(abs(x[k]-y[k]) for k in x.keys() & y.keys())
 return dict(common_output_prefix=n,compared_steps=min(n+1,len(first),len(second)),max_abs_logp_common_top5=max(ds,default=None),first_top1_match=first[0][0][1]==second[0][0][1],token_at_difference=[aa[n] if n<len(aa) else None,bb[n] if n<len(bb) else None])
info=json.loads((work/'inputs.json').read_text());res=[]
for mode in ('sample','greedy'):
 for item in info:
  case=item['case'];paths=[work/a/f'{mode}-{case}.json' for a in ['native','aligned']]
  if not all(p.exists() for p in paths):continue
  a,b=[json.loads(p.read_text()) for p in paths]
  res.append(dict(mode=mode,case=case,label=item['label'],native=summarize(a,item['label']),aligned=summarize(b,item['label']),comparison=compare(a,b)))
(work/'comparison.json').write_text(json.dumps(res,indent=2,ensure_ascii=False))
print(json.dumps(res,ensure_ascii=True))
