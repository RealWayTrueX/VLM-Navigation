#!/usr/bin/env python3
"""Pair a text-arm run (ADR 0002) with the uniform baseline run from the same hardware.

A text arm changes only its scheduled decision calls, so the actions before decision
call 2 (each episode's first action chunk) must match the baseline; that prefix is read
from the baseline's own generation trace. A divergence between calls 2 and 12 can only
come from the first injection, and one from call 13 on from the second, because the
32-step session reset clears the first reminder from the context. Text arms are reported
separately from the memory-mode ladder.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

from analyze_benchmark import CODE, read_verified_run
from analyze_memory_probe import (comparability, mcnemar_exact, pair_rows, paired_delta, run_identity,
                                  stop_endpoints)

sys.path.insert(0, str(CODE / 'integrations/streamvln/scripts'))
import prompt_arms  # noqa: E402


def decision_steps(run_dir):
    """Step of every decision call per episode, from the last attempt in the generation trace."""
    calls = {}
    for path in sorted(Path(run_dir).glob('trace_rank_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a damaged line from an interrupted attempt
                if row.get('status') != 'generation':
                    continue
                steps = calls.setdefault(row['episode_key'], [])
                if row['step'] == 0:
                    steps.clear()  # a re-run restarts the episode; keep its last attempt
                steps.append(row['step'])
    return calls


def phase(divergence, steps, schedule):
    if divergence is None:
        return 'identical'
    boundaries = [steps[call - 1] if len(steps) >= call else None for call in schedule]
    label = 'before_first_injection'
    for call, start in zip(schedule, boundaries):
        if start is not None and divergence >= start:
            label = f'from_call_{call}'
    return label


def analyze(baseline_dir, arm_dir, resamples=2000, seed=20261028):
    baseline_dir, arm_dir = Path(baseline_dir), Path(arm_dir)
    _, baseline_rows, _ = read_verified_run(baseline_dir)
    _, arm_rows, history = read_verified_run(arm_dir)
    base_metadata, base_identity, base_mode = run_identity(baseline_dir)
    arm_metadata, arm_identity, arm_mode = run_identity(arm_dir)
    arm = arm_identity['parameters'].get('prompt_arm', prompt_arms.DEFAULT_ARM)
    if base_mode != 'uniform' or arm_mode != 'uniform':
        raise ValueError('Text arms are compared with uniform memory on both sides')
    if base_identity['parameters'].get('prompt_arm', prompt_arms.DEFAULT_ARM) != prompt_arms.DEFAULT_ARM:
        raise ValueError('The baseline run must use the upstream prompt')
    if arm == prompt_arms.DEFAULT_ARM:
        raise ValueError('The arm run injects no text')
    differences = comparability(base_identity, arm_identity)
    if differences:
        raise ValueError(f'{arm_dir.name} is not comparable with the baseline: {differences}')
    schedule = prompt_arms.arm_spec(arm)['calls']
    calls = decision_steps(baseline_dir)
    pairs = pair_rows(baseline_rows, arm_rows)
    for pair in pairs:
        steps = calls.get(pair['episode_key'])
        if not steps:
            raise ValueError(f'No baseline generation trace for {pair["episode_key"]}')
        prefix = steps[1] if len(steps) > 1 else pair['steps_baseline']
        divergence = pair['first_divergence_action']
        pair.update(determinism_prefix=prefix, prefix_mismatch=divergence is not None and divergence < prefix,
                    divergence_phase=phase(divergence, steps, schedule))
    rng = random.Random(seed)
    gained = [p for p in pairs if p['success_probe'] > p['success_baseline']]
    lost = [p for p in pairs if p['success_probe'] < p['success_baseline']]
    summary = {
        'episodes': len(pairs),
        'delta_sr': paired_delta(pairs, 'success', resamples, rng),
        'delta_sr_scene_clusters': paired_delta(pairs, 'success', resamples, rng, by_scene=True),
        'delta_spl': paired_delta(pairs, 'spl', resamples, rng),
        'flips': {'gained': len(gained), 'lost': len(lost)},
        'mcnemar_exact_p': mcnemar_exact(len(gained), len(lost)),
        'stop_endpoints': stop_endpoints(pairs, resamples, rng),
        'determinism': {'prefix_mismatches': sum(p['prefix_mismatch'] for p in pairs),
                        'rule': 'actions before baseline decision call 2 must match'},
        'divergence_phase': dict(Counter(p['divergence_phase'] for p in pairs)),
        'flips_by_phase': {'gained': dict(Counter(p['divergence_phase'] for p in gained)),
                           'lost': dict(Counter(p['divergence_phase'] for p in lost))},
        'injected_calls': dict(Counter(str((row.get('prompt_arm') or {}).get('injected_calls')) for row in arm_rows)),
    }
    return {'baseline_run': base_metadata['run_id'], 'arm_run': arm_metadata['run_id'],
            'prompt_arm': prompt_arms.arm_spec(arm), 'resamples': resamples, 'seed': seed,
            'technical_error_attempts': history['technical_error_attempts'], 'summary': summary, 'pairs': pairs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--arm-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Full JSON report; never overwrites')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261028)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    report = analyze(args.baseline_run, args.arm_run, args.resamples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
