"""Recompute the paired Geo3K results, without network access or model weights."""
import csv
import hashlib
import json
import random
import statistics
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("native", "fixed")


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def paired(rows):
    n = len(rows)
    native = sum(row["native_correct"] for row in rows)
    fixed = sum(row["fixed_correct"] for row in rows)
    deltas = [(r["fixed_correct"] - r["native_correct"]) * 100 / r["answers"] for r in rows]
    # Preserve both variants and all eight responses when resampling a question.
    rng = random.Random(1220)
    samples = sorted(statistics.fmean(rng.choices(deltas, k=n)) for _ in range(10000))
    return {
        "questions": n,
        "responses_per_arm": 8 * n,
        "correct_native": native,
        "correct_fixed": fixed,
        "native_pct": 100 * native / (8 * n),
        "fixed_pct": 100 * fixed / (8 * n),
        "difference_pp": statistics.fmean(deltas),
        "paired_bootstrap_95_pp": [samples[250], samples[-251]],
        "fixed_higher": sum(d > 0 for d in deltas),
        "tie": sum(d == 0 for d in deltas),
        "fixed_lower": sum(d < 0 for d in deltas),
    }


def compute():
    data = [{k: int(v) for k, v in row.items()} for row in read_csv("questions.csv")]
    steps = read_csv("steps.csv")
    evaluations = read_csv("evaluations.csv")
    assert [r["question"] for r in data] == list(range(1, 201))
    assert all(r["answers"] == 8 for r in data)
    assert all(r[k] in (0, 1) for r in data for k in ("same_image_first160", "same_text_first160"))
    assert len(steps) == 20 and len(evaluations) == 2
    assert {r["variant"] for r in evaluations} == set(ARMS)
    source = read_json("provenance.json")["runs"]
    shared = read_json("config.json")["common"]
    assert shared["num_rollout"] == shared["eval_interval"] == 10
    assert shared["n_samples_per_eval_prompt"] == 8
    assert shared["rollout_batch_size"] * shared["n_samples_per_prompt"] == 128
    results = {}
    for arm in ARMS:
        ev, = [r for r in evaluations if r["variant"] == arm]
        assert (ev["step"], ev["eval_id"], ev["responses"]) == ("10", "9", "1600")
        assert int(ev["driver_line"]) == source[arm]["eval_line"]
        for suffix, field in (("correct", "eval/geo3k_val"), ("truncated", "eval/geo3k_val-truncated_ratio")):
            counts = [r[f"{arm}_{suffix}"] for r in data]
            assert all(0 <= x <= 8 for x in counts)
            assert sum(counts) == Decimal(ev[field]) * 1600
        train = [row for row in steps if row["variant"] == arm]
        assert [(int(r["step"]), int(r["rollout_id"])) for r in train] == [(i + 1, i) for i in range(10)]
        assert all(0 < int(r["rollout_line"]) < int(r["train_line"]) < int(ev["driver_line"]) for r in train)
        diff = [Decimal(r["train/train_rollout_logprob_abs_diff"]) for r in train]
        assert all(d.is_finite() and d >= 0 for d in diff)
        scores = [Decimal(r["rollout/raw_reward"]) * 128 for r in train]
        assert all(0 <= s <= 128 and s == int(s) for s in scores)
        results[arm] = {
            "training_steps": len(train),
            "training_reward_pct": float(sum(scores) * 100 / 1280),
            "grad_norm_median": statistics.median(float(r["train/grad_norm"]) for r in train),
            "logpdiff_zero_steps": diff.count(0),
            "logpdiff_mean": float(sum(diff) / 10),
            "eval_truncated": sum(r[f"{arm}_truncated"] for r in data),
            "eval_truncated_pct": float(Decimal(ev["eval/geo3k_val-truncated_ratio"]) * 100),
        }
    subset = [r for r in data if not r["same_image_first160"] and not r["same_text_first160"]]
    return {"all": paired(data), "exclude_first160_image_or_text": paired(subset), "by_variant": results}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O to enable the consistency checks.")
    for item in read_json("index.json"):
        content = (ROOT / item["path"]).read_bytes()
        assert len(content) == item["bytes"], item["path"]
        assert hashlib.sha256(content).hexdigest() == item["sha256"], item["path"]
    summary = compute()
    assert summary == read_json("summary.json")
    print(json.dumps(summary, indent=2))
    print("OK: 20 training steps, 2 evaluations, 200 paired questions and all indexed files verified.")
