import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
sys.path.insert(0,'/mnt/share/l00804615/conda/envs/lhw_glm_53_flash_native/lib/python3.12/site-packages')
from PIL import Image
import io
records=[json.loads(l) for l in ds.open()]; info=[]
for case,line in zip([1,19,34],lines):
 m=re.search(r'First rollout sample: (\[.*\]), label: (.*), reward:',line); prompt=ast.literal_eval(m[1])[0].split('<|assistant|>',1)[0]+'<|assistant|><think>'
 r=records[case];assert r['problem'].replace('<image>','<|begin_of_image|><|image|><|end_of_image|>') in prompt and r['answer']==m[2]
 b=io.BytesIO();Image.open(r['images'][0]).convert('RGB').save(b,format='PNG')
 payload={'text':prompt,'image_data':['data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()],'sampling_params':{'temperature':1,'top_p':1,'top_k':-1,'max_new_tokens':2048,'sampling_seed':42,'skip_special_tokens':False,'no_stop_trim':True,'spaces_between_special_tokens':False,'ignore_eos':False},'return_logprob':True,'top_logprobs_num':5}
 data=json.dumps(payload).encode();(work/f'input-{case}.json').write_bytes(data)
 info.append(dict(case=case,label=r['answer'],input_sha256=hashlib.sha256(data).hexdigest(),image_sha256=hashlib.sha256(b.getvalue()).hexdigest(),prompt=prompt))
(work/'inputs.json').write_text(json.dumps(info,indent=2))
