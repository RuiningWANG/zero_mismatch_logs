"""Verify the archived Geo3K run locally with the Python standard library."""
import csv
import hashlib
import json
import re
import sys
from decimal import Decimal as D
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TIMERS = ("perf/step_time", "perf/rollout_time", "perf/actor_train_time", "perf/update_weights_time")
REWARD = "rollout/raw_reward"
TRUNC = "rollout/truncated"
LENGTH = "rollout/response_len/mean"
DIFF = "train/train_rollout_logprob_abs_diff"
GRAD = "train/grad_norm"
BATCH = "train/global_batch_size"
REQUIRED = (*TIMERS, REWARD, TRUNC, LENGTH, DIFF, GRAD, "train/loss", BATCH)
SAVE = "perf/save_model_time"
RECORD = re.compile(r" - (?:perf|rollout|step) (\d+): \{")
NUMBER = re.compile(r"'([\w/]+)': ([+\-0-9.eE]+)(?=[,}])")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load_csv(path, size):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == size, path)
    for step, row in enumerate(rows, 1):
        check(int(row["step"]) == step == int(row["rollout_id"]) + 1, (path, step))
        for k in REQUIRED:
            check(D(row[k]).is_finite(), (step, k))
        check(D(row[BATCH]) == 128, (path, step, BATCH))
        for k in (REWARD, TRUNC):
            check(0 <= D(row[k]) <= 1 and (D(row[k]) * 128) % 1 == 0, (step, k))
    return rows


def verify_log(rows):
    lines = (ROOT / "logs/driver.log").read_text(encoding="utf-8").splitlines()
    check(len(lines) == 41569, "driver.log line count")
    check(sum("[sample omitted]" in line for line in lines) == 200, "sample redaction count")
    seen = {}
    for number, line in enumerate(lines, 1):
        m = RECORD.search(line)
        if not m:
            continue
        idx = int(m[1])
        for key, val in NUMBER.findall(line):
            if key not in REQUIRED and not key.startswith("rollout/zero_std/count_"):
                continue
            check((idx, key) not in seen, ("duplicate", idx, key))
            seen[idx, key] = (D(val), number)
    check({i for i, _ in seen} == set(range(len(rows))), "rollout coverage")
    for idx, row in enumerate(rows):
        expected_lines = {int(s) for s in row["source_lines"].split()}
        check(len(expected_lines) == 4, idx)
        lines_used = set()
        for key in REQUIRED:
            value, number = seen[idx, key]
            check(D(row[key]) == value, (idx, key, number))
            lines_used.add(number)
        check(lines_used == expected_lines, ("source lines", idx))
    for key, value in (("rollout/zero_std/count_0", 3), ("rollout/zero_std/count_1", 13)):
        check(seen[71, key][0] == D(rows[71][key]) == value, key)
    check(all(D(r[DIFF]) == 0 for r in rows), "nonzero logpdiff")
    check([i for i, r in enumerate(rows, 1) if D(r[GRAD]) == 0] == [72], "zero gradients")


def summary(rows):
    def avg(key):
        return mean(D(row[key]) for row in rows)

    output = {key: str(avg(key)) for key in REQUIRED}
    output.update(
        steps=len(rows), responses=128 * len(rows),
        reward_sum=int(sum(D(r[REWARD]) * 128 for r in rows)),
        truncated_count=int(sum(D(r[TRUNC]) * 128 for r in rows)),
        zero_diff_steps=sum(D(r[DIFF]) == 0 for r in rows),
        nonzero_grad_steps=sum(D(r[GRAD]) != 0 for r in rows),
        max_grad=str(max(D(r[GRAD]) for r in rows)),
        output_tokens_per_rollout_second=str(128 * avg(LENGTH) / avg(TIMERS[1])),
    )
    return output


def pair(left, right, skip=()):
    def keep(rows):
        return [r for r in rows if int(r["step"]) not in skip]
    a, b = keep(left), keep(right)
    check([r["step"] for r in a] == [r["step"] for r in b], "paired steps")
    x, y = summary(a), summary(b)
    return {
        "native": x, "aligned": y,
        "percent_change": {key: str(100 * (D(y[key]) / D(x[key]) - 1))
                           for key in (*TIMERS, LENGTH, GRAD, "output_tokens_per_rollout_second")},
        "percentage_points": {key: str(100 * (D(y[key]) - D(x[key]))) for key in (REWARD, TRUNC)},
    }


def evaluate():
    data = load_csv("logs/steps.csv", 100)
    short = load_csv("comparison/native-4n.csv", 10)
    old = load_csv("comparison/native-8n.csv", 60)
    verify_log(data)
    for baseline in (short, old):
        for a, b in zip(baseline, data):
            key = "derived/prompt_len/mean"
            check(D(a[key]) == D(b[key]), ("mean prompt length", a["step"]))
    meta = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
    check(meta["worker_exit_codes"] == [0] * 4, "launcher exit codes")
    check(meta["redacted_driver_sha256"] == hashlib.sha256((ROOT / "logs/driver.log").read_bytes()).hexdigest(), "published driver hash")
    # The source CSV used CRLF. Rebuild its bytes for the provenance check.
    csv_source = (ROOT / "logs/steps.csv").read_bytes().replace(b"\n", b"\r\n")
    check(meta["script_inputs_sha256"]["logs/steps.csv"] == hashlib.sha256(csv_source).hexdigest(), "step CSV hash")
    saves = [int(r["step"]) for r in old if D(r[SAVE] or "0") > 0]
    check(saves == [21, 41], "unexpected save steps")
    return {
        "four_node_100": summary(data),
        "four_node_3_100": summary(data[2:]),
        "four_node_61_100": summary(data[60:]),
        "same_topology_1_10": pair(short, data[:10]),
        "same_topology_6_10": pair(short[5:], data[5:10]),
        "same_topology_6_10_without_9": pair(short[5:], data[5:10], [9]),
        "cross_topology_1_60": pair(old, data[:60]),
        "cross_topology_1_60_without_saves": pair(old, data[:60], saves),
        "cross_topology_3_60": pair(old[2:], data[2:60]),
        "ten_step_windows": [summary(data[i:i+10]) for i in range(0, 100, 10)],
    }


if __name__ == "__main__":
    result = evaluate()
    if sys.argv[1:] == ["--json"]:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        check(not sys.argv[1:], "usage: python verify.py [--json]")
        check(result == json.loads((ROOT / "summary.json").read_text(encoding="utf-8")), "summary mismatch")
        for entry in json.loads((ROOT / "index.json").read_text(encoding="utf-8")):
            body = (ROOT / entry["path"]).read_bytes()
            check(len(body) == entry["bytes"], entry["path"])
            check(hashlib.sha256(body).hexdigest() == entry["sha256"], entry["path"])
        print("OK: 100 logged steps, 100 exact zeros, 99 nonzero gradient norms. Summary and file hashes verified.")
