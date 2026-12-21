"""Recompute the 32-step comparison with the Python standard library.

python verify.py
python verify.py /path/to/baseline/driver.log /path/to/aligned/driver.log
"""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ARMS = ("baseline_8n", "aligned_4n")
TIMINGS = ("perf/step_time", "perf/rollout_time", "perf/actor_train_time",
           "perf/update_weights_time")
SAVE = "perf/save_model_time"
LENGTH = "rollout/response_len/mean"
CUT = "rollout/truncated"
REWARD = "rollout/raw_reward"
DIFF = "train/train_rollout_logprob_abs_diff"
GRAD = "train/grad_norm"
LOSS = "train/loss"
BAD = "rollout/zero_std/count_0"
GOOD = "rollout/zero_std/count_1"
FIELDS = (*TIMINGS, SAVE, LENGTH, CUT, REWARD, BAD, GOOD, GRAD, LOSS, DIFF)
BATCH = 16 * 8
WINDOW = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(path, arm):
    """Collect numeric fields by the logged step ID, never by line position."""
    records = [{} for _ in range(WINDOW)]
    header = re.compile(r" - (?:perf|rollout|step) (\d+): \{")
    pair = re.compile(r"'([^']+)':\s*([-+0-9.eE]+)(?=[,}])")
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = header.search(line)
            if match is None or int(match[1]) >= WINDOW:
                continue
            i = int(match[1])
            fields = dict(pair.findall(line[match.end():]))
            if "perf/step_time" in fields:
                fields.setdefault(SAVE, "0")
            if "perf/rollout_time" in fields:
                for name in (BAD, GOOD):
                    fields.setdefault(name, "0")
            row = records[i]
            for key in (*FIELDS, "train/step"):
                if key in fields:
                    require(key not in row, f"{arm} duplicate {i} {key}")
                    row[key] = fields[key]
    for i, row in enumerate(records):
        require(row.get("train/step") == str(i) and all(k in row for k in FIELDS),
                f"{arm} incomplete step {i}: {set(FIELDS) - row.keys()}")
        yield {"arm": arm, "step": str(i + 1), **row}


def summarize(rows):
    arms = {}
    for a in ARMS:
        group = [r for r in rows if r["arm"] == a]
        require(len(group) == WINDOW, f"{a} invalid window")
        arms[a] = []
        for i, r in enumerate(group):
            require(int(r["step"]) == i + 1 and int(r["train/step"]) == i,
                    f"{a} inconsistent step IDs")
            v = {k: float(r[k]) for k in FIELDS}
            require(all(map(math.isfinite, v.values())), f"{a} nonfinite")
            require(all(v[k] > 0 for k in TIMINGS) and 0 <= v[SAVE] <= v[TIMINGS[0]],
                    f"{a} invalid time")
            require(all(0 <= v[k] <= 1 and (v[k] * BATCH).is_integer()
                        for k in (REWARD, CUT)), f"{a} inconsistent batch")
            require(0 <= v[BAD] + v[GOOD] <= 16 and v[DIFF] >= 0, f"{a} invalid metric")
            arms[a].append(v)
    require(len(rows) == 2 * WINDOW, "unexpected rows")
    saves = {a: {str(i + 1): v[SAVE] for i, v in enumerate(arms[a]) if v[SAVE]}
             for a in ARMS}
    hot = list(range(2, WINDOW))
    paired = [i for i in hot if all(arms[a][i][SAVE] == 0 for a in ARMS)]
    out = {"save_seconds_by_step": saves}
    for label, idx in [("steps_3_32", hot), ("steps_3_32_without_paired_saves", paired)]:
        result = {"n": len(idx), "excluded_in_window": [i + 1 for i in hot if i not in idx]}
        for key in (*TIMINGS, LENGTH, CUT):
            x, y = (mean(arms[a][i][key] for i in idx) for a in ARMS)
            result[key] = {ARMS[0]: x, ARMS[1]: y, "delta": y - x,
                           "relative_percent": 100 * (y / x - 1)}
        out[label] = result
    quality = {}
    for a, group in arms.items():
        def series(key):
            return [v[key] for v in group]
        quality[a] = {
            "responses": BATCH * WINDOW,
            "correct": int(sum(series(REWARD)) * BATCH),
            "truncated": int(sum(series(CUT)) * BATCH),
            "mean": {k: mean(series(k)) for k in (REWARD, CUT, LENGTH, GRAD, LOSS, DIFF)},
            "reward_by_8_steps": [mean(series(REWARD)[i:i + 8]) for i in range(0, WINDOW, 8)],
            "grad_median": median(series(GRAD)),
            "grad_max": max(series(GRAD)),
            "grad_over_1_steps": sum(x > 1 for x in series(GRAD)),
            "zero_grad_steps": [i + 1 for i, x in enumerate(series(GRAD)) if x == 0],
            "exact_zero_logpdiff_steps": series(DIFF).count(0),
            "logpdiff_max": max(series(DIFF)),
            "mixed_groups": int(16 * WINDOW - sum(series(BAD)) - sum(series(GOOD))),
        }
    out["training_steps_1_32"] = quality
    return out


def main():
    with (HERE / "steps.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(sys.argv) == 3:
        sources = json.loads((HERE / "provenance.json").read_text(encoding="utf-8"))
        raw = []
        for arm, path in zip(ARMS, map(Path, sys.argv[1:])):
            require(hashlib.sha256(path.read_bytes()).hexdigest() ==
                    sources[arm]["driver_sha256"], f"{arm} log hash mismatch")
            raw.extend(extract(path, arm))
        require(raw == rows, "raw log mismatch")
    elif len(sys.argv) != 1:
        raise SystemExit(__doc__)
    actual = summarize(rows)
    expected = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    require(actual == expected, "summary mismatch")
    for entry in json.loads((HERE / "index.json").read_text(encoding="utf-8")):
        content = (HERE / entry["path"]).read_bytes()
        require(len(content) == entry["bytes"] and
                hashlib.sha256(content).hexdigest() == entry["sha256"], entry["path"])
    print("OK: 2 x 32 steps, summaries and artifact hashes" +
          (", both driver logs" if len(sys.argv) == 3 else ""))


if __name__ == "__main__":
    main()
