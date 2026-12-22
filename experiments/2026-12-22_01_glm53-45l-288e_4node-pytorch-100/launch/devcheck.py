from pathlib import Path
import re,os,time,sys,shutil,subprocess as sp
class Unavailable(Exception):pass

def local_tasks():
    rows=sp.check_output(['ps','-eo','stat=,etimes=,comm='],timeout=12,text=True).splitlines()
    processes=[]
    for line in rows:
        fields=line.strip().split(None,2)
        if len(fields)==3 and fields[0][:1] not in ('Z','X') and fields[1].isdigit():
            processes.append((fields[0],int(fields[1]),fields[2].strip()))
    if not processes:raise Unavailable('process table unavailable')
    return processes
def risk(proc):
    blocked=[r for r in proc if r[2]=='npu-smi'and (r[0].startswith('D')or r[1]>=35)]
    return dict(blocked_smi=len(blocked),raylets=sum(1 for _,__,n in proc if n=='raylet'),
                blocked_total=sum(s.startswith('D')for s,_,n in proc))
def smi():
    proc=sp.Popen(['npu-smi','info'],stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,errors='replace')
    try:
        data=proc.communicate(timeout=37)[0]
    except sp.TimeoutExpired:
        try:proc.kill()
        except ProcessLookupError:pass
        try:proc.wait(timeout=1)
        except sp.TimeoutExpired:pass
        raise Unavailable('npu-smi timeout, require device health check')
    if proc.returncode!=0:raise Unavailable('npu-smi returned '+str(proc.returncode))
    return data
def parse_npu(text):
    idle=sorted(int(x)for x in re.findall(r'No running processes found in NPU\s+(\d+)',text))
    healthy=sorted(int(x) for x in re.findall(r'^\|\s*(\d+)\s*\|\s*Ascend\w+\s*\|\s+OK\b',text,re.M))
    return dict(idle=idle,healthy=healthy,available=idle==healthy==list(range(8)))
def used_ports():
    lines=sp.check_output(['ss','-lntH'],text=True,timeout=10)
    portnums={int(m)for m in re.findall(r'(?m)^\S+\s+\S+\s+\S+\s+\S+:(\d+)\s+',lines)}
    return sorted(p for p in portnums if 25040<=p<=25048 or 28600<=p<=28999)
def probe(do_smi=True,wait_transient=False):
    details=risk(local_tasks())
    if do_smi and wait_transient and details['blocked_smi']:
        # A concurrent management query can briefly enter the driver. Never pile up queries.
        # A long-running monitor can alternate between an idle state and driver waits.
        # Give simultaneous reads up to 65 s to drain. Never issue a query on top of one
        # in driver sleep or an existing management request older than 35 s.
        due=time.monotonic()+65
        while details['blocked_smi'] and time.monotonic()<due:
            time.sleep(2)
            proc=local_tasks()
            details=risk(proc)
            if any(n=='npu-smi' and age>=600 and st.startswith('D') for st,age,n in proc):break
    details.update(ports=used_ports(),shm_gib=round(shutil.disk_usage('/dev/shm').free/2**30,1),
                   tmp_gib=round(shutil.disk_usage('/tmp').free/2**30,1),available=False)
    data=''
    if do_smi and not details['blocked_smi']:
        try:
            data=smi()
            details.update(parse_npu(data))
        except Unavailable as exc:details['smi_error']=str(exc)
    # Never stop another raylet. The job uses its own explicit Ray address, sockets and per-run temporary root.
    # Require all eight idle devices, no listener on the job ports and a separate local session.
    details['admitted']=bool(details['available'] and not details['ports'] and not details['blocked_smi'])
    return details,data
