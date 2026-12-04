"""Three-step diagnostic callbacks. All files belong to this trial only."""
import copy
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

def write_line(name, record):
    with (Path(os.environ["GLM53_PHASE_DIR"]) / name).open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")

def grouped_signal(args, samples):
    from slime.data.batch_builder import BatchBuilder
    natural = [float(sample.get_reward_value(args)) for sample in samples]
    groups = defaultdict(list)
    means = []
    for index, sample in enumerate(samples):
        values = sample.rollout_log_probs
        assert values and len(values) == sample.response_length
        mean = math.fsum(values) / len(values)
        assert math.isfinite(mean)
        means.append(mean)
        groups[sample.group_index].append(index)
    assert len(groups) == args.rollout_batch_size
    synthetic = [0.] * len(samples)
    for indices in groups.values():
        assert len(indices) == args.n_samples_per_prompt == 8
        ordered = sorted(indices, key=lambda i: (means[i], samples[i].index))
        for i in ordered[4:]:
            synthetic[i] = 1.
    copies = []
    for s, reward in zip(samples, synthetic, strict=True):
        item = copy.copy(s)
        item.reward = {args.reward_key: reward} if args.reward_key else reward
        copies.append(item)
    context = SimpleNamespace(args=args, custom_reward_post_process_func=None)
    _, advantages = BatchBuilder._post_process_rewards(context, copies)
    write_line("diagnostic-rewards.jsonl", dict(
        sample_indices=[s.index for s in samples], groups=[s.group_index for s in samples],
        original=natural, synthetic=synthetic, processed=advantages, mean_logprobs=means))
    return natural, advantages

def observe_step(args, rollout_id, step_id, model, optimizer, scheduler):
    import torch
    import torch.distributed as dist
    rank = dist.get_rank()
    candidates = [(name, p) for name, p in model[0].named_parameters()
                  if p.requires_grad and p.ndim == 2 and p.is_contiguous() and p.numel() >= 65536
                  and p.is_floating_point() and "visual" not in name and "vision" not in name]
    assert candidates, "No observed language model parameters"
    # Spread reads across the local pipeline stage and across each matrix.
    chosen = [candidates[j] for j in sorted({i*(len(candidates)-1)//7 for i in range(8)})]
    def snapshot():
        with torch.no_grad():
            return {name: p.detach().view(-1)[::max(1,p.numel()//65536)][:65536].cpu().clone()
                    for name, p in chosen}
    def digest(t):
        return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    original_step = optimizer.step
    def measured_step(*pos, **kwargs):
        before = snapshot()
        try:
            result = original_step(*pos, **kwargs)
            after = snapshot()
            details = {}
            for name, prev in before.items():
                cur = after[name]
                details[name] = dict(before=digest(prev), after=digest(cur), dtype=str(cur.dtype),
                                     checked=cur.numel(), changed=int((cur != prev).sum()),
                                     max_abs=float((cur.float()-prev.float()).abs().max()))
            write_line(f"optimizer-weight-rank-{rank}.jsonl", dict(
                rollout=int(rollout_id), step=int(step_id), rank=rank, success=bool(result[0]), parameters=details))
            return result
        finally:
            optimizer.step = original_step
    optimizer.step = measured_step
