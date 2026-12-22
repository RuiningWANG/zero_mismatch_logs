"""Four-node job guard for the reserved 22 December slot. Never touches unrelated process groups."""
from pathlib import Path as P
import datetime as dt,os,sys,subprocess as sp,socket,json,re,hashlib,time,shutil,math,signal,statistics
sys.path.insert(0,str(P(__file__).resolve().parent))
from devcheck import probe
TZ=dt.timezone(dt.timedelta(hours=8))
START=dt.datetime(2026,12,22,0,5,tzinfo=TZ).timestamp()
END=dt.datetime(2026,12,22,9,0,tzinfo=TZ).timestamp()
TOP=P('/site/experiment')
HERE=P(__file__).resolve().parent
HF=P('/site/model/GLM-5.3-Flash-BF16')
TRAIN=P('/site/data/geo3k/train.jsonl')
OLD=P('/site/native/env')
PR=P('/site/native/sglang')
NIC='net0'
PEERS=['node-%d'%k for k in range(4)]
def now():return dt.datetime.now(TZ).isoformat(timespec='seconds')
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(p):return sha(P(p).read_bytes())
def js(p):return json.loads(P(p).read_bytes())
def say(**kw):print(json.dumps(kw,ensure_ascii=False,allow_nan=False),flush=True)
def safe(p):
    p=P(p)
    if p.resolve()!=p or TOP not in p.parents:raise ValueError(p)
    return p
def write(p,v):
    p=safe(p)
    q=p.with_name(p.name+'.writing.'+str(os.getpid()))
    with q.open('x',encoding='utf-8')as fp:json.dump(v,fp,ensure_ascii=False,sort_keys=True)
    os.replace(q,p)
def check(cond,msg):
    if not cond:raise RuntimeError(str(msg))
def assigned(k):
    check(TOP.resolve()==TOP and HERE.parent==TOP and k in range(4),('path',k,HERE))
    check(socket.gethostname().split('.')[0]=='site-worker-'+str(k+1),('hostname',socket.gethostname()))
    check(time.time()>=START and time.time()<END,('outside allocation',now()))
def topology(k):
    assigned(k)
    def ip(*args):return json.loads(sp.check_output(['ip','-j','-4',*args],timeout=12))[0]
    card=ip('addr','show','dev',NIC)
    addrs=[u['local']for u in card['addr_info']if u['family']=='inet']
    check(PEERS[k]in addrs and card['operstate']=='UP',(addrs,card['operstate']))
    speed=int((P('/sys/class/net')/NIC/'speed').read_text())
    check(speed==200000,(NIC,speed))
    for index,address in enumerate(PEERS):
        if index==k:continue
        route=ip('route','get',address)
        check(route['dev']==NIC and route.get('prefsrc')==PEERS[k],('link',route))
    return dict(rank=k,comm=PEERS[k],host=socket.gethostname(),nic=NIC,speed=speed,when=now())
def validtag(tag):
    check(re.fullmatch(r'g22_(native|ascend|pytorch|fixed|fallback)_\d\d',tag),tag)
    return tag.split('_')[1]
def script(tag):return safe(HERE/'scripts'/validtag(tag))
def session(tag):
    validtag(tag)
    return safe(TOP/'runs'/tag)
def env(tag,k,count):
    native=validtag(tag)=='native'
    check(1<=count<=100 and (not native or count==10)and str(count).isdigit(),count)
    return dict(PATH='/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',LANG='C.UTF-8',LC_ALL='C.UTF-8',HOME='/root',SHELL='/bin/bash',USER='root',LOGNAME='root',TZ='Asia/Shanghai',TERM='dumb',PYTHONDONTWRITEBYTECODE='1',G53_TAG=tag,G53_RANK=str(k),G53_GRANTED=tag,G53_STEPS=str(count),RAY_grpc_client_keepalive_timeout_ms='3600000',RAY_grpc_keepalive_timeout_ms='3600000')
def check_sources(tag):
    native=validtag(tag)=='native'
    pins=js(HERE/'inputs.json')
    expected={P(p):v for p,v in pins['aux'].items()}
    expected.update({HF/'config.json':pins['model_sha'],HF/'model.safetensors.index.json':pins['index_sha'],TRAIN:pins['train_sha']})
    if native:
        expected.update({P(k):v for k,v in pins['upstream'].items()if k.startswith(str(OLD)+'/')})
        expected.update({P(v['source']):v['sha256']for v in pins['versions']['native'].values()})
        check(pins['pr']['pr_head']=='3081bfd53cbb4e42dfbb60b7c3019d5177d94f08','PR not pinned')
        expected.update({PR/k:v for k,v in pins['pr']['sha256'].items()if k.startswith('python/')})
        expected[PR/'python/sglang/srt/layers/sampler.py']=pins['native_sampler']
        expected.update({HERE/'runtime_native'/k:v for k,v in js(HERE/'audit.json')['native_memory'].items()})
        expected.update({OLD/k:v for k,v in js(HERE/'native_original.json').items()})
    else:
        expected.update({P(p):v for p,v in pins['upstream'].items()if p.endswith('/activate.sh')})
        fs=js(HERE/'audit.json')
        expected.update({HERE/'full'/k:v['after'] for k,v in fs['changes'].items()if v['after']})
        check(all(not (HERE/'full'/k).exists()for k,v in fs['changes'].items()if not v['after']),'unexpected legacy file')
        expected.update({HERE/'full'/k:v for k,v in pins['critical'].items()})
        check((HERE/'full/dependencies/batch-invariant/opp/vendors/batch_invariant/bin/set_env.bash').is_file(),'BI dependency')
        check((HERE/'full/src/MegatronAdaptor').is_dir() and (HERE/'full/src/TransformerEngineNPU').is_dir(),'adaptor dependency')
    wrong=[]
    for p,val in expected.items():
        a=digest(p) if p.is_file()else 'missing'
        if a!=val:wrong.append((str(p),val,a))
    check(not wrong,('source mismatch',wrong[:8]))
    shards=sorted(set(js(HF/'model.safetensors.index.json')['weight_map'].values()))
    sizes={k:(HF/k).stat().st_size for k in shards}
    check(len(shards)==120 and sum(sizes.values())==pins['model_size']and sha(json.dumps(sizes,sort_keys=True).encode())==pins['sizes_sha'],'model size')
    return len(expected)
def auth():
    p=HERE/'manifest.json'
    check(HERE.name=='pack_'+digest(p)[:16],'package fingerprint')
    for n,h in js(p).items():
        check(digest(safe(HERE/n))==h,('manifest',n))
def args_check(tag,k,count,deep=False):
    cfg=env(tag,k,count)
    s=script(tag)
    def run(a):
        q=sp.run(['/bin/bash',str(s/'run.sh'),a],env=cfg,cwd='/tmp',stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace',timeout=230)
        check(q.returncode==0,(a,q.returncode,q.stdout[-600:]))
        return q.stdout
    rec=json.loads(next(x[9:]for x in run('--print-json').splitlines()if x.startswith('G53_ARGV=')))
    check(rec['nodes']==PEERS and rec['nic']==NIC and rec['count']==count and rec['tag']==tag,'run field')
    check(rec['vit']=='0'and rec['triton_cache']is None,'environment drift')
    check(rec['zm']==(None if validtag(tag)=='native'else'1'),'mode')
    opts={}
    for x in rec['argv']:
        if x.startswith('--'):
            check(x not in opts,'duplicate '+x);key=x;opts[key]=[]
        else:opts[key].append(x)
    opts['--train-env-vars']=json.loads(opts['--train-env-vars'][0])
    expect=js(s/'options.json')
    expect['--rollout-session-id']=[tag];expect['--num-rollout']=[str(count)]
    conflicts=[(key,v,opts.get(key))for key,v in expect.items()if opts.get(key)!=v]
    check(not conflicts and opts.keys()==expect.keys(),('argument differences',conflicts[:10],list(opts.keys()-expect.keys())))
    if deep:check('CHECK PASSED: 32 NPUs'in run('--check'),'integrity check')
    return dict(argv_sha=sha(json.dumps(opts,sort_keys=True).encode()),options=len(opts),data_checked=deep,config=validtag(tag))
def runtime(tag,k):
    assigned(k)
    native=validtag(tag)=='native'
    root=HERE/('runtime_native' if native else 'full')
    exp={'megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py':root/'src/Megatron-LM','megatron/core/distributed/param_and_grad_buffer.py':root/'src/Megatron-LM','slime/ray/train_actor.py':(OLD if native else root)/'src/slime-ascend/slime','sglang/srt/layers/sampler.py':(PR if native else root/'src/sglang')/'python'}
    path=[P(d)for d in os.environ['PYTHONPATH'].split(':') if d]
    seen={}
    for rel,folder in exp.items():
        actual=next((x/rel for x in path if (x/rel).is_file()),None)
        check(actual and actual.resolve()==(folder/rel).resolve(),('path',rel,actual,folder))
        seen[rel]=[str(actual),digest(actual)]
    e={name:os.environ.get(name) for name in ('GLM53_ZERO_MISMATCH','HCCL_SOCKET_IFNAME','GLOO_SOCKET_IFNAME','SLIME_HOST_IP','GLM53_KDA_FWD_HEAD_CHUNK_SIZE','GLM53_KDA_BWD_HEAD_CHUNK_SIZE','TRITON_CACHE_DIR','SGLANG_NPU_GLM5_VIT_FUSED_SWIGLU','SGLANG_OPT_USE_GUMBEL_SAMPLE','ASCEND_RT_VISIBLE_DEVICES','GLM53_TMS_TEST_PAGEABLE','SGLANG_RETURN_ORIGINAL_LOGPROB','TASK_QUEUE_ENABLE','TMS_HOOK_MODE','HCCL_OP_EXPANSION_MODE')}
    check(e['GLM53_ZERO_MISMATCH']==(None if native else '1')and e['SLIME_HOST_IP']==PEERS[k],e)
    check(e['HCCL_SOCKET_IFNAME']==e['GLOO_SOCKET_IFNAME']==NIC and e['TRITON_CACHE_DIR']is None and e['SGLANG_NPU_GLM5_VIT_FUSED_SWIGLU']=='0',e)
    check(e['GLM53_KDA_FWD_HEAD_CHUNK_SIZE']=='1'and e['GLM53_KDA_BWD_HEAD_CHUNK_SIZE']=='64',e)
    write(session(tag)/('runtime%d.json'%k),dict(when=now(),resolved=seen,env=e))
    say(runtime='OK',rank=k)
def ensure(tag):
    d=session(tag);info=js(d/'launch.json')
    check(info['tag']==tag and info['package']==HERE.name and -45<time.time()-info['start']<480,('stale launch',tag))
    check(not (d/'STOP').exists()and not (d/'head-exit-code').exists()and not list(d.glob('failure*.json')),'launch closed')
    return info
def available(k):
    topo=topology(k);state,raw=probe(wait_transient=True)
    check(state['admitted'],state)
    return dict(**topo,**state),raw
def final(tag,k,p):
    ensure(tag)
    d=session(tag)
    check(safe(p)==d/('node%d'%k)/'npu-before.txt','bad rank path')
    status,raw=available(k)
    with P(p).open('x')as f:f.write(raw)
    write(d/('ready%d.json'%k),dict(**status,t=time.time()))
    for _ in range(180):
        ensure(tag)
        if all((d/('ready%d.json'%i)).is_file()for i in range(4)):
            for i in range(4):
                state=js(d/('ready%d.json'%i))
                check(state['rank']==i and state['admitted']and abs(time.time()-state['t'])<194,state)
            say(ready=True,k=k,when=now())
            return
        time.sleep(1)
    raise TimeoutError('incomplete barrier')
def pathlog(tag):
    role='native' if validtag(tag)=='native'else'full'
    return P('/tmp/g53e-0')/sha(tag.encode())[:12]/'ray/session_latest/logs'/('job-driver-glm53-'+role+'-'+tag+'.log')
def logcopy(tag):
    p=pathlog(tag);dest=session(tag)/'driver.log'
    if not p.is_file():return
    v=p.read_bytes()
    if not v or (dest.exists()and dest.stat().st_size>=len(v)):return
    # Raw logs stay inside the restricted run directory. Do not copy API credentials.
    key=session(tag)/'.admin-api-key'
    if key.is_file():
        secret=key.read_bytes().strip()
        if secret:v=v.replace(secret,b'[redacted]')
    tmp=dest.with_suffix('.writing.'+str(os.getpid()))
    tmp.write_bytes(v);os.replace(tmp,dest)
def terminate_owner(p):
    # The launcher was created as our own new session; its Ray group has
    # a separate trap. Interrupt the blocking HTTP wait along with its shell.
    if p.poll()is None:
        try:
            if os.getpgid(p.pid)==p.pid and os.getsid(p.pid)==p.pid:
                os.killpg(p.pid,signal.SIGTERM)
            else:p.terminate()
        except ProcessLookupError:pass
def bad_update(raw):
    if b' - step ' not in raw:return None
    if b'train/train_rollout_logprob_abs_diff' in raw:
        t=re.search(rb"""['"]train/train_rollout_logprob_abs_diff['"]:\s*([^,}\s]+)""",raw)
        if t:
            token=t.group(1)
            try:val=float(token)
            except ValueError:return 'invalid logpdiff'
            if val!=0.0:return 'true logpdiff '+token.decode('ascii','replace')
    if re.search(rb"""['"]train/(?:grad_norm|loss)['"]:\s*[-+]?(?:nan|inf)""",raw,re.I):
        return 'nonfinite training metric'
    return None
def watch(tag,k,count):
    d=session(tag)
    out=d/('worker%d.json'%k)
    p=None
    try:
        info=ensure(tag)
        check(info['steps']==count,'step count')
        check_sources(tag)
        detail=args_check(tag,k,count)
        p=sp.Popen(['bash',str(script(tag)/'run.sh'),'--run-id',tag],cwd=script(tag),env=env(tag,k,count),start_new_session=True,stdin=sp.DEVNULL)
        write(out,dict(rank=k,launcher=p.pid,state='running',when=now(),**detail))
        pos=0;tail=b'';prev=0
        while p.poll()is None:
            why=None
            if time.time()>=END-145:why='reservation ending'
            elif (d/'STOP').is_file():why='task-specific stop'
            elif any(d.glob('failure*.json')):why='other rank failed'
            elif k==0:
                driver=pathlog(tag)
                if driver.exists():
                    with driver.open('rb')as f:f.seek(pos);msg=f.read();pos=f.tell()
                    parts=(tail+msg).split(b'\n');tail=parts.pop()
                    if validtag(tag)!='native':
                        for raw in parts:
                            why=bad_update(raw)
                            if why:break
                    if (msg and time.time()-prev>=50)or why:
                        logcopy(tag);prev=time.time()
            if why:
                if not (d/'STOP').exists():write(d/'STOP',dict(when=now(),reason=why,rank=k))
                print('Stopping scoped launcher',k,p.pid,why,flush=True)
                terminate_owner(p)
                try:p.wait(40)
                except sp.TimeoutExpired:
                    if p.poll()is None:p.kill()
                break
            time.sleep(4)
        rc=p.wait()
        if k==0:
            logcopy(tag)
            if not (d/'head-exit-code').exists(): (d/'head-exit-code').write_text(str(rc)+'\n')
        write(out,dict(rank=k,launcher=p.pid,state='finished',rc=rc,when=now(),**detail))
        if rc:write(d/('failure%d.json'%k),dict(rank=k,rc=rc,when=now()))
        return rc
    except BaseException as exc:
        if p and p.poll()is None:terminate_owner(p)
        write(d/('failure%d.json'%k),dict(rank=k,error=type(exc).__name__,message=str(exc)[:450],when=now()))
        raise
def main():
    os.umask(0o077)
    _,cmd,tag,k,*args=sys.argv
    k=int(k);assigned(k);validtag(tag)
    if cmd=='runtime':return runtime(tag,k)
    auth()
    if cmd=='final':return final(tag,k,args[0])
    d=session(tag);count=int(args[0])
    if cmd in ('check','prepare'):
        topo=topology(k)
        checked=check_sources(tag)
        cfg=args_check(tag,k,count,deep=(k==0))
        state=available(k)[0] if cmd=='check'else topo
        say(check=True,count=count,**state,source_count=checked,**cfg)
    elif cmd=='grant':
        check(k==0 and time.time()<END-600,'not enough allocation')
        d.mkdir(exist_ok=False,mode=0o700)
        write(d/'launch.json',dict(tag=tag,steps=count,package=HERE.name,when=now(),start=time.time()))
        say(granted=tag,when=now())
    elif cmd=='dispatch':
        data=ensure(tag);check(data['steps']==count,'count')
        f=d/('dispatch%d.json'%k)
        check(not f.exists(),'duplicate dispatch')
        with (d/('rank%d.log'%k)).open('xb')as logger:
            p=sp.Popen(['/usr/bin/python3','-ISBu',str(HERE/'node.py'),'watch',tag,str(k),str(count)],cwd=HERE,stdin=sp.DEVNULL,stdout=logger,stderr=sp.STDOUT,close_fds=True,start_new_session=True)
        msg=dict(tag=tag,k=k,pid=p.pid,when=now())
        write(f,msg);say(**msg)
    elif cmd=='watch':return watch(tag,k,count)
    else:raise ValueError(cmd)
if __name__=='__main__':sys.exit(main())
