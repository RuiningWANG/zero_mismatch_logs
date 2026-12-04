import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
import urllib.request,time
arm=sys.argv[1];port=27161 if arm=='native' else 27565
d=work/arm
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for i in range(1500):
 if (d/'sample-1.json').exists():break
 if (d/'status.json').exists():raise RuntimeError('engine stopped')
 time.sleep(1)
else:raise TimeoutError
for item in json.loads((work/'inputs.json').read_text()):
 k=item['case'];payload=json.loads((work/f'input-{k}.json').read_text())
 suffix='</think>Answer: '+chr(92)+'boxed{'+item['label']+'}'
 payload['text']+=suffix
 payload.update(logprob_start_len=0,top_logprobs_num=0,return_text_in_logprobs=True)
 payload['sampling_params'].update(temperature=0,max_new_tokens=1)
 req=urllib.request.Request(f'http://127.0.0.1:{port}/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 with http.open(req,timeout=150) as resp:r=json.load(resp)
 entries=r['meta_info'].get('input_token_logprobs') or []
 print(k,repr(entries[-16:]),flush=True)
 (d/f'teacher-{k}.json').write_text(json.dumps(dict(suffix=suffix,input_logprobs=entries,prompt_tokens=r['meta_info']['prompt_tokens']),indent=2))
