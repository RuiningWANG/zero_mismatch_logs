"""Measure the baseline, final implementation, and independent module additions."""
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(BASE))
import series

series.LOG = ROOT / "logs"
STEPS = 5
MEASURE = "train/train_rollout_logprob_abs_diff"
ORDER = [("final_a", "final"), ("native_a", "native"),
         *((name, name) for name in ("vit", "attention", "ffn_moe", "mhc", "head", "sampling", "platform_det3")),
         ("native_b", "native"), ("final_b", "final")]


def save(path, obj):
    staged = path.with_suffix(path.suffix + ".next")
    staged.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    staged.replace(path)


def event(kind, **values):
    row = dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), event=kind, **values)
    with (ROOT / "events.jsonl").open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def check_sources(spec):
    for record in spec["files"].values():
        assert hashlib.sha256(Path(record["realpath"]).read_bytes()).hexdigest() == record["sha256"], record
    for name, digest in spec["scripts"].items():
        assert hashlib.sha256((Path(spec["directory"]) / "script" / name).read_bytes()).hexdigest() == digest


def clean_run(run):
    marker = ("/tmp/g53e-0/" + hashlib.sha256(run.encode()).hexdigest()[:12]).encode()
    known = {}
    for process in Path("/proc").iterdir():
        if not process.name.isdigit(): continue
        try:
            raw = (process / "environ").read_bytes().split(b"\0")
            stat = (process / "stat").read_text().rsplit(") ", 1)[1].split()
            if b"TMPDIR=" + marker in raw or b"RAY_TMPDIR=" + marker + b"/ray" in raw:
                known[int(process.name)] = stat[19]
        except (OSError, IndexError): pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, start in known.items():
            try:
                stat = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
                if stat[19] == start and stat[0] != "Z": os.kill(pid, sig)
            except (OSError, IndexError): pass
        if known: time.sleep(3)


def run(label, arm, spec):
    workload = json.loads((ROOT / "workload.json").read_bytes())
    assert hashlib.sha256(Path(workload["subset_path"]).read_bytes()).hexdigest() == workload["subset_sha256"]
    record = ROOT / "records" / f"{label}.json"
    if record.exists():
        previous = json.loads(record.read_bytes())
        assert previous["accepted"] and previous["workload_sha256"] == workload["subset_sha256"]
        event("retained completed experiment", label=label)
        return
    check_sources(spec)
    inventory = subprocess.check_output(["npu-smi", "info"], text=True)
    if not all(f"No running processes found in NPU {i} " in inventory for i in range(4)):
        raise RuntimeError("The four requested cards are occupied")
    name = f"ab128_{label}_" + datetime.datetime.now().strftime("%H%M%S")
    save(ROOT / "active.json", dict(run=name, arm=arm, label=label, status="running"))
    env = dict(os.environ, LOG_ROOT=str(series.LOG), NUM_ROLLOUT=str(STEPS), RESPONSE_TOKENS="2048",
               PROMPT_DATA=workload["subset_path"],
               GLM53_PROFILE_ONE_STEP="0", RM_TYPE="deepscaler",
               GLM53_TRITON_CACHE_ROOT=str(ROOT / "cache/triton"))
    output = series.LOG / (name + ".console")
    child = None
    def interrupted(signum, frame):
        if child and child.poll() is None: os.killpg(child.pid, signal.SIGTERM)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    start = time.monotonic()
    event("experiment starting", run=name, arm=arm, label=label, steps=STEPS)
    try:
        with output.open("w") as console:
            child = subprocess.Popen(["bash", str(Path(spec["directory"]) / "script/run.sh"), "--run-id", name],
                env=env, stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
            code = child.wait()
        rows = series.collect(name)
        timed = [r for r in rows if "perf/step_time" in r["metrics"]]
        accepted = code == 0 and [r["step"] for r in timed] == list(range(STEPS))
        for row in timed:
            m = row["metrics"]
            accepted = accepted and m.get("rollout/response_len/min") == 2048 and m.get("rollout/response_len/max") == 2048
            accepted = accepted and m.get("train/global_batch_size") == 128
            accepted = accepted and all(math.isfinite(m.get(k, math.nan)) for k in
                ("perf/step_time", "perf/actor_train_time", "perf/rollout_time"))
            if arm == "final": accepted = accepted and m.get(MEASURE) == 0
        check_sources(spec)
        result = dict(run=name, label=label, arm=arm, rc=code, accepted=bool(accepted),
                      workload_sha256=workload["subset_sha256"],
                      wall_seconds=time.monotonic()-start, warmup_steps=[0,1], measured_steps=[2,3,4], steps=rows)
        save(record if accepted else ROOT / "records" / (name + ".failed.json"), result)
        if not accepted:
            raise RuntimeError(f"Experiment {name} failed validation. See driver.log and the failed record.")
        event("experiment complete", run=name, label=label, arm=arm, seconds=result["wall_seconds"],
              step_times=[r["metrics"]["perf/step_time"] for r in timed],
              logpdiff=[r["metrics"].get(MEASURE) for r in timed])
    finally:
        clean_run(name)


def main():
    lock = (ROOT / "campaign.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    designs = json.loads((ROOT / "design.json").read_bytes())
    for label, arm in ORDER:
        run(label, arm, designs[arm])
    (ROOT / "npu-after.txt").write_text(subprocess.check_output(["npu-smi", "info"], text=True))
    save(ROOT / "active.json", dict(status="completed"))
    event("completed", experiments=len(ORDER), response_tokens=2048)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        event("stopped", error=type(exc).__name__, message=str(exc))
        raise
