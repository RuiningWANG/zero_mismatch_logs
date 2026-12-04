import json,os,sys,re,ast,hashlib,base64,subprocess
from pathlib import Path
root=Path('/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24')
work=root/'geo3k-paired-inference'
old=next((root/'all_logs').glob('20261123_092512*'))
env0=json.loads((old/'runtime-env.json').read_text())['env_vars']
ds=Path('/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl')
lines=json.loads((root/'reward-sample-log-evidence.json').read_text())['sample_lines']
import time,datetime,signal,urllib.request,traceback
arm=sys.argv[1];out=work/arm;out.mkdir(exist_ok=True)
port=27161 if arm=='native' else 27565
env=os.environ.copy();env.update(env0)
if arm=='native':
 env['PYTHONPATH']=':'.join(env0['PYTHONPATH'].split(':')[8:])
 for k in list(env):
  if k.startswith('GLM53_') and k not in {'GLM53_NATIVE_HC_SHIM','GLM53_MHC_BACKEND','GLM53_RAY_SIGINT_NONE_COMPAT'}:env.pop(k)
 env['GLM53_NATIVE_ROOT']='/mnt/share/l00804615/glm5.3_flash_native'
env.update(ASCEND_RT_VISIBLE_DEVICES='0,1' if arm=='native' else '2,3',PAIR_ARM=arm,GLM53_PHASE_DIR=str(out),HCCL_HOST_SOCKET_PORT_RANGE=('9400-9499' if arm=='native' else '9600-9699'),HCCL_NPU_SOCKET_PORT_RANGE=('9500-9599' if arm=='native' else '9700-9799'))
for k in ['TMPDIR','HF_MODULES_CACHE','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR']:
 d=out/k;d.mkdir(exist_ok=True);env[k]=str(d)
py='/mnt/share/l00804615/conda/envs/lhw_glm_53_flash_native/bin/python'
args=[py,'-u',str(work/'server.py'),'--model-path','/mnt/weight/GLM-5.3-Flash-BF16-top32','--trust-remote-code','--host','127.0.0.1','--port',str(port),'--dist-init-addr',f'127.0.0.1:{port+20}','--nccl-port',str(port+40)]
args+='--device npu --attention-backend ascend --tp-size 2 --dp-size 2 --ep-size 2 --enable-dp-attention --enable-dp-lm-head --moe-dense-tp-size 1 --mm-enable-dp-encoder --disable-shared-experts-fusion --weight-loader-prefetch-checkpoints --weight-loader-prefetch-num-threads 1 --mem-fraction-static 0.65 --context-length 4096 --max-running-requests 8 --chunked-prefill-size 512 --disable-overlap-schedule --cuda-graph-bs 1 2 4 --page-size 64 --kv-cache-dtype bfloat16 --watchdog-timeout 1200 --random-seed 522 --sampling-backend pytorch --enable-return-routed-experts --skip-server-warmup'.split()
if arm=='aligned':args.append('--enable-deterministic-inference')
write=lambda p,x:p.write_text(json.dumps(x,indent=2))
write(out/'launch.json',dict(argv=args,cards=env['ASCEND_RT_VISIBLE_DEVICES'],pythonpath=env['PYTHONPATH']))
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def req(path,payload=None,timeout=20):
 with http.open(urllib.request.Request(f'http://127.0.0.1:{port}/'+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'}),timeout=timeout) as resp:return json.load(resp)
p=subprocess.Popen(args,env=env,cwd=work,stdout=(out/'server.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
try:
 for i in range(720):
  if p.poll() is not None:raise RuntimeError('server exit '+str(p.returncode))
  try:info=req('get_server_info',timeout=2);write(out/'server-info.json',info);break
  except Exception:time.sleep(2)
 else:raise TimeoutError('readiness')
 for mode in ['sample','greedy']:
  for case in [1,19,34]:
   payload=json.loads((work/f'input-{case}.json').read_text())
   if mode=='greedy':payload['sampling_params'].update(temperature=0,max_new_tokens=96)
   raw=req('generate',payload,750);write(out/f'{mode}-{case}.json',raw)
   print(mode,case,raw['meta_info'].get('completion_tokens'),flush=True)
 write(out/'status.json',{'ok':True})
except BaseException as e:
 write(out/'status.json',{'ok':False,'error':repr(e)});traceback.print_exc()
finally:
 try:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=20)
 except ProcessLookupError:pass
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
