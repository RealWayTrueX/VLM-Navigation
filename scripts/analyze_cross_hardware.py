#!/usr/bin/env python3
"""Pair a new full uniform run with the formal 4090 baseline (HPC-M1 cross-hardware check).

The 4090 side is rebuilt per episode from the published failure analysis
(doc/analysis/failure_modes_2026-09-17.json): every failure is listed with its
category, termination, steps and final distance, and all other episodes are
successes. Success, oracle success, timeouts and outcome classes can therefore be
paired episode by episode; SPL can only be compared in aggregate. The equivalence
margin (+-2 pp on the per-episode CI) is the one fixed for G1.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

from analyze_benchmark import read_verified_run
from analyze_memory_probe import (GOAL_RADIUS_M, mcnemar_exact, outcome_category, paired_delta,
                                  scene_name)

EQUIVALENCE_MARGIN = 0.02


def reference_outcomes(failure_modes):
    """Per-episode 4090 outcomes keyed by (scene, episode id)."""
    failures = {(row['scene_id'], str(row['episode_id'])): row for row in failure_modes['failures']}
    if len(failures) != failure_modes['counts']['failure']:
        raise ValueError('Failure list and failure count disagree')
    return failures


def side(success, category, limit, oracle, distance=None):
    forced = success or (limit and distance is not None and distance < GOAL_RADIUS_M)
    return {'success': float(success), 'category': category, 'limit': limit,
            'stopped': not limit, 'oracle_success': float(oracle), 'forced_stop_success': float(bool(forced))}


def pair_runs(rows, failure_modes):
    failures = reference_outcomes(failure_modes)
    if len(rows) != failure_modes['counts']['total']:
        raise ValueError('The run and the reference cover different numbers of episodes')
    pairs, seen = [], set()
    for row in rows:
        key = (scene_name(row['episode_key']), str(row['episode_id']))
        seen.add(key)
        failure = failures.get(key)
        if failure is None:
            reference = side(True, 'success', False, True)
        else:
            reference = side(False, failure['category'], failure['termination'] == 'limit',
                             failure['first_goal_entry_step'] is not None, failure['final_distance_m'])
        limit = row['termination_reason'] == 'max_episode_steps'
        probe = side(bool(row['metrics']['success']), outcome_category(row), limit,
                     bool(row['metrics']['oracle_success']), row['metrics']['distance_to_goal'])
        pair = {'scene': key[0], 'episode_id': key[1], 'steps_probe': row['steps'],
                'distance_probe': row['metrics']['distance_to_goal'], 'spl_probe': row['metrics']['spl']}
        if failure is not None:
            pair.update(steps_baseline=failure['steps'], distance_baseline=failure['final_distance_m'])
        for name, value in reference.items():
            pair[f'{name}_baseline'] = value
        for name, value in probe.items():
            pair[f'{name}_probe'] = value
        pairs.append(pair)
    if set(failures) - seen:
        raise ValueError('Reference failures are missing from the run')
    return pairs


def rate(pairs, field, where=None):
    chosen = [p for p in pairs if where is None or where(p)]
    return sum(p[field] for p in chosen) / len(chosen) if chosen else None


def summarize(pairs, failure_modes, resamples, seed):
    rng = random.Random(seed)
    gained = sum(1 for p in pairs if p['success_probe'] and not p['success_baseline'])
    lost = sum(1 for p in pairs if p['success_baseline'] and not p['success_probe'])
    delta = paired_delta(pairs, 'success', resamples, rng)
    delta_scene = paired_delta(pairs, 'success', resamples, rng, by_scene=True)
    low, high = delta['ci95']
    both_failed = [p for p in pairs if not p['success_baseline'] and not p['success_probe']]
    same_end = [p for p in both_failed if p['steps_baseline'] == p['steps_probe']
                and abs(p['distance_baseline'] - p['distance_probe']) <= 1e-4]
    endpoints = {}
    for label, suffix in (('reference_4090', 'baseline'), ('run', 'probe')):
        endpoints[label] = {
            'sr': rate(pairs, f'success_{suffix}'),
            'oracle_success': rate(pairs, f'oracle_success_{suffix}'),
            'timeout_rate': rate(pairs, f'limit_{suffix}'),
            'sr_among_stoppers': rate(pairs, f'success_{suffix}', lambda p, s=suffix: p[f'stopped_{s}']),
            'forced_stop_sr': rate(pairs, f'forced_stop_success_{suffix}'),
            'categories': dict(sorted(Counter(p[f'category_{suffix}'] for p in pairs).items()))}
    endpoints['reference_4090']['spl'] = failure_modes['metrics']['spl']
    endpoints['run']['spl'] = rate(pairs, 'spl_probe')
    return {'episodes': len(pairs), 'delta_sr': delta, 'delta_sr_scene_clusters': delta_scene,
            'flips': {'gained': gained, 'lost': lost}, 'mcnemar_exact_p': mcnemar_exact(gained, lost),
            'equivalence_margin': EQUIVALENCE_MARGIN,
            'equivalent_within_margin': -EQUIVALENCE_MARGIN <= low and high <= EQUIVALENCE_MARGIN,
            'endpoints': endpoints,
            'category_transitions': dict(sorted(Counter(
                f"{p['category_baseline']} -> {p['category_probe']}" for p in pairs).items())),
            'both_failed': {'episodes': len(both_failed), 'same_steps_and_final_distance': len(same_end)}}


def analyze(run_dir, failure_modes_path, resamples=2000, seed=20261027):
    failure_modes = json.loads(Path(failure_modes_path).read_text())
    manifest, rows, history = read_verified_run(Path(run_dir))
    for field in ('dataset', 'split'):
        if manifest[field] != failure_modes[field]:
            raise ValueError(f'{field} differs from the reference')
    metadata = json.loads((Path(run_dir) / 'run_metadata.json').read_text())
    if metadata['identity']['parameters'].get('memory_mode', 'uniform') != 'uniform':
        raise ValueError('Only a uniform run can be compared with the formal baseline')
    pairs = pair_runs(rows, failure_modes)
    return {'run_id': metadata['run_id'], 'gpu_hardware': metadata['identity'].get('gpu_hardware'),
            'renderer': metadata['identity']['parameters'].get('renderer', 'gpu'),
            'reference_run': failure_modes['run'], 'resamples': resamples, 'seed': seed,
            'technical_error_attempts': history['technical_error_attempts'],
            'summary': summarize(pairs, failure_modes, resamples, seed), 'pairs': pairs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--reference', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'doc/analysis/failure_modes_2026-09-17.json')
    parser.add_argument('--output', required=True, type=Path, help='Full JSON report; never overwrites')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261027)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    report = analyze(args.run, args.reference, args.resamples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['summary'], indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
