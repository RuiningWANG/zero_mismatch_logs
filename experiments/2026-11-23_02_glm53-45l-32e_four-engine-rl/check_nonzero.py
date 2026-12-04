"""Cross-check gradient, sampled model parameters, strict score audits and weight sync."""
import ast
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from verify_sim_run import inspect

trial = Path(__file__).resolve().parent
run = Path(json.loads((trial / "config-receipt.json").read_text())["new_run"])
cfg = json.loads((trial / "config-receipt.json").read_text())
audit = Path(json.loads((run / "runtime-env.json").read_text())["env_vars"]["GLM53_PHASE_DIR"])
result = inspect(run, audit)
def rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

by_step = defaultdict(list)
for path in sorted(audit.glob("optimizer-weight-rank-*.jsonl")):
    for row in rows(path):
        by_step[row["rollout"]].append(row)
rewards = rows(audit / "diagnostic-rewards.jsonl")
summary = []
for step in sorted(set(result["steps"]) | set(by_step)):
    per_rank = by_step[step]
    parameters = [v for r in per_rank for v in r["parameters"].values()]
    changed_ranks = sorted(r["rank"] for r in per_rank if any(v["changed"] for v in r["parameters"].values()))
    row = dict(step=step, **result["steps"].get(step, {}), observed_ranks=sorted(r["rank"] for r in per_rank),
               optimizer_success=bool(per_rank) and all(r["success"] for r in per_rank),
               changed_ranks=changed_ranks, checked=sum(p["checked"] for p in parameters),
               changed=sum(p["changed"] for p in parameters),
               max_parameter_abs_change=max((p["max_abs"] for p in parameters), default=None))
    if step < len(rewards):
        reward = rewards[step]
        raw, diagnostic, advantage = (reward[k] for k in ("original","synthetic","processed"))
        groups = defaultdict(list)
        for group, value in zip(reward["groups"], diagnostic, strict=True):
            groups[group].append(value)
        row.update(original_reward_mean=sum(raw)/len(raw), diagnostic_ones=sum(x==1 for x in diagnostic),
                   diagnostic_zeros=sum(x==0 for x in diagnostic), groups_balanced=all(
                       sorted(group)==[0.]*4+[1.]*4 for group in groups.values()) and len(groups)==16,
                   min_advantage=min(advantage), max_advantage=max(advantage))
    summary.append(row)
driver = Path(result["driver_log"])
text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", driver.read_text(errors="replace"))
markers = []
for ln in text.splitlines():
    stamp = re.search(r"\[(20\d\d-\d\d-\d\d \d\d:\d\d:\d\d)\]",ln)
    if not stamp:
        continue
    for phase in ("update_weights end", "actor_train start", "actor_train end", "rollout start", "rollout end"):
        if "Timer " + phase in ln:
            markers.append((stamp[1], phase))
markers.sort()
weight = Path(cfg["weights"])
metadata_unchanged = all([p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns]==meta
                         for n,meta in cfg["weights_metadata"].items() for p in [weight/n])
output = dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(), run=str(run), audit=str(audit),
              verify=result, rows=summary, timings=markers, source_weight_metadata_unchanged=metadata_unchanged,
              sync_http_ok_logged=sum('POST /update_weights_from_tensor HTTP' in l and '200 OK' in l for l in text.splitlines()))
(trial/"verification.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
print(json.dumps({k:output[k] for k in ("rows","timings","source_weight_metadata_unchanged","sync_http_ok_logged")}))
