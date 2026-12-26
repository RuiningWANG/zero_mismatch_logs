"""Recompute the fixed 2K comparison from the published step records."""
import csv
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = ('perf/step_time', 'perf/rollout_time', 'perf/actor_train_time', 'perf/update_weights_time')
DIFF = 'train/train_rollout_logprob_abs_diff'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_bytes(), parse_float=D)


def verify_rows(rows, tag, aligned):
    group = [r for r in rows if r['run'] == tag]
    check(len(group) == 10, tag)
    for i, row in enumerate(group):
        check((int(row['step']), int(row['rollout_id']), int(row['scored'])) ==
              (i + 1, i, int(i >= 5)), 'measurement window')
        check(all(D(row[k]).is_finite() and D(row[k]) > 0 for k in (*METRICS, 'train/grad_norm')),
              'time or gradient')
        check(int(row['responses']) == 128 and
              int(row['min_response_tokens']) == int(row['max_response_tokens']) == 2048 and
              int(row['generated_tokens']) == int(row['logprob_count']) == 128 * 2048, 'load')
        check(re.fullmatch('[0-9a-f]{64}', row['input_batch_sha256']), 'input digest')
        diff = D(row[DIFF])
        check(diff.is_finite() and diff >= 0 and (diff == 0) == aligned, 'logpdiff')
    return group


def verify():
    files = read('index.json')
    check(sorted(item['path'] for item in files) ==
          ['provenance.json', 'steps.csv', 'summary.json', 'verify.py'], 'inventory')
    for item in files:
        data = (ROOT / item['path']).read_bytes()
        check(len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256'], item['path'])
    summary = read('summary.json')
    version = read('provenance.json')
    check(summary['steps'] == [6, 7, 8, 9, 10] and summary['variant'] == 'original', 'window or version')
    check(version['baseline_pr'] == 56222 and version['aligned_reference'] == 'g25_pytorch_12', 'reference')
    with (ROOT / 'steps.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 20, 'row count')
    runs = {}
    for arm in ('native', 'aligned'):
        tag = summary[arm + '_tag']
        cfg = version['runs'][tag]
        check(cfg['variant'] == 'original' and cfg['inference']['sampling_backend'] == 'pytorch'
              and cfg['training']['use_rollout_logprobs'] == 'False', tag)
        runs[arm] = verify_rows(rows, tag, arm == 'aligned')
    check(all(x['input_batch_sha256'] == y['input_batch_sha256']
              for x, y in zip(runs['native'], runs['aligned'])), 'paired input')
    print('10 matched batches, 2,621,440 generated tokens per run, 10/10 strict aligned zeros.')
    for key in METRICS:
        means = {}
        for arm, run in runs.items():
            values = [D(r[key]) for r in run[5:]]
            check(values == summary[key][arm + '_steps'], key + ' values')
            means[arm] = sum(values) / len(values)
            check(abs(means[arm] - summary[key][arm]) < D('1e-10'), key + ' mean')
        base, final = means['native'], means['aligned']
        pct = (final / base - 1) * 100
        check(abs(pct - summary[key]['percent']) < D('1e-10'), key + ' change')
        check(abs((final - base) - summary[key]['seconds']) < D('1e-10'), key + ' delta')
        if key in METRICS[:2]:
            check(final <= base * D('1.10') and summary[key]['pass'], key + ' gate')
        print(f'{key:26s} {base:9.3f} -> {final:9.3f} s  {pct:+.2f}%')
    check(summary['pass'], 'joint gate')
    print('OK')


if __name__ == '__main__':
    verify()
