import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
from datetime import datetime,timezone,timedelta
w=Path('/mnt/weight/GLM-5.3-Flash-BF16-top32')
out={'beijing_time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'cases':[]}
for arm in ('native','aligned'):
 assert json.loads((work/arm/'status.json').read_text())['ok']
 out[arm]=json.loads((work/arm/'server-info.json').read_text())
 out[arm]={k:out[arm].get(k) for k in ('model_path','tp_size','dp_size','ep_size','context_length','kv_cache_dtype','chunked_prefill_size','random_seed','enable_deterministic_inference','cuda_graph_bs_decode','sampling_backend')}
for item in json.loads((work/'inputs.json').read_text()):
 case=item['case'];p=work/f'input-{case}.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==item['input_sha256']
 a,b=[json.loads((work/arm/f'teacher-{case}.json').read_text()) for arm in ('native','aligned')]
 ids=lambda d:[x[1] for x in d['input_logprobs']];assert ids(a)==ids(b)
 response=[json.loads((work/arm/f'sample-{case}.json').read_text())['meta_info'] for arm in ('native','aligned')]
 for key in ('prompt_tokens','image_tokens'):assert response[0][key]==response[1][key]
 out['cases'].append(dict(case=case,input_sha256=item['input_sha256'],teacher_ids_identical=True,forced_input_length=len(ids(a)),prompt_tokens=response[0]['prompt_tokens'],image_tokens=response[0]['image_tokens']))
sm=subprocess.check_output(['npu-smi','info'],text=True)
out['idle_npus']=[int(i) for i in re.findall(r'No running processes found in NPU (\d+)',sm)]
out['longrun_hourly_monitor_enabled']=json.loads((root/'hourly-goal-checks.json').read_text())['enabled']
(work/'final-receipt.json').write_text(json.dumps(out,indent=2)); print(out['idle_npus'])
