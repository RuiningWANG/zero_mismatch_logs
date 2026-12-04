"""Extract recorded metrics without executing expressions from the log."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re


ANSI = re.compile(r"\x1b\[[0-9;]*m")
METRIC = re.compile(r"\b([\w_]+\.py):\d+\s+-\s+(eval|perf|step|rollout)\s+(\d+):\s*(\{.*\})")
EVAL_PROGRESS = re.compile(r"Eval geo3k_val:.*?\|\s*(\d+)/(\d+)")
LOGPDIFF = "train/train_rollout_logprob_abs_diff"


class NumericNames(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id in {"nan", "inf"}:
            return ast.copy_location(ast.Constant(float(node.id)), node)
        return node


def extract(path, expected_rollouts, eval_interval):
    raw = path.read_bytes()
    records, errors = [], []
    rollouts, evaluations = {}, {}
    pending_eval_responses = None
    for number, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        line = ANSI.sub("", line)
        progress = EVAL_PROGRESS.search(line)
        if progress and progress[1] == progress[2]:
            pending_eval_responses = int(progress[2])
        match = METRIC.search(line)
        if match is None:
            continue
        try:
            tree = NumericNames().visit(ast.parse(match[4], mode="eval"))
            values = ast.literal_eval(tree)
            if not isinstance(values, dict):
                raise ValueError("Metric payload is not a dictionary")
            if not any(str(key).startswith(("train/", "eval/", "perf/", "rollout/")) for key in values):
                continue
        except (ValueError, SyntaxError) as error:
            errors.append({"line": number, "error": str(error)})
            continue
        record = {"line": number, "source_file": match[1], "kind": match[2],
                  "rollout_id": int(match[3]), "metrics": values}
        records.append(record)
        if record["kind"] == "eval":
            entry = evaluations.setdefault(record["rollout_id"], {"metrics": {}, "source_lines": []})
            if pending_eval_responses is not None:
                entry["completed_eval_responses_from_progress_bar"] = pending_eval_responses
                pending_eval_responses = None
        else:
            entry = rollouts.setdefault(record["rollout_id"], {"metrics": {}, "source_lines": []})
        entry["metrics"].update(values)
        entry["source_lines"].append(number)

    expected_ids = set(range(expected_rollouts))
    expected_evaluations = set(range(eval_interval - 1, expected_rollouts, eval_interval)) if eval_interval else set()
    trained_ids = {i for i, item in rollouts.items() if "train/loss" in item["metrics"]}
    timed_ids = {i for i, item in rollouts.items() if "perf/step_time" in item["metrics"]}
    scored_ids = {i for i, item in evaluations.items() if "eval/geo3k_val" in item["metrics"]}
    logpdiffs = {i: item["metrics"][LOGPDIFF] for i, item in rollouts.items() if LOGPDIFF in item["metrics"]}
    strict_zero = all(isinstance(x, (int, float)) and math.isfinite(x) and x == 0 for x in logpdiffs.values())
    return {
        "source_log": str(path.resolve()), "source_sha256": hashlib.sha256(raw).hexdigest(),
        "expected_rollouts": expected_rollouts, "eval_interval": eval_interval,
        "training_steps_recorded": len(trained_ids), "rl_step_times_recorded": len(timed_ids),
        "validation_rounds_recorded": len(scored_ids), "logpdiff_steps_recorded": len(logpdiffs),
        "observed_logpdiffs_all_strict_zero": strict_zero if logpdiffs else None,
        "logpdiff_verification_covers_all_expected_steps": set(logpdiffs) == expected_ids,
        "missing_training_ids": sorted(expected_ids - trained_ids),
        "missing_rl_step_time_ids": sorted(expected_ids - timed_ids),
        "missing_validation_ids": sorted(expected_evaluations - scored_ids),
        "parse_errors": errors, "rollouts": rollouts, "evaluations": evaluations, "records": records,
        "scope_note": "Counts describe logged evidence only; process success and NPU release require separate checks."
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rollouts", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=2)
    args = parser.parse_args()
    result = extract(args.log, args.expected_rollouts, args.eval_interval)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "training_steps_recorded", "validation_rounds_recorded", "logpdiff_steps_recorded",
        "observed_logpdiffs_all_strict_zero", "parse_errors"
    )}))


if __name__ == "__main__":
    main()
