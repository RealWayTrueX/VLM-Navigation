#!/usr/bin/env python3
"""Pair stop-verifier runs (SV record) with a gate-off baseline run from the same hardware.

A gate run differs from its baseline only from its first proposed stop on, so the actions
before that stop must equal the baseline's (the determinism check). At every proposed stop
the evaluator recorded the true distance to the goal, which the judge never sees, so each
verifier decision is scored afterwards against the 3 m success radius: a rejection is
*corrected* if its stop would have failed and the episode then succeeds, and a *false
rejection* if its stop would have succeeded. Endpoints are the ones fixed in the SV record.

--select applies the record's development criterion to a set of development runs: the
shared settings (suppress steps N, rejection cap R, unresolved policy) maximise the mean of
the V-R and V-J changes in SR, tau maximises V-J's, ties go to fewer false rejections and
then to fewer rejections overall; any tie left is reported.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from analyze_benchmark import read_verified_run
from analyze_memory_probe import (comparability, mcnemar_exact, mean, pair_rows, paired_delta, run_identity,
                                  stop_endpoints)

GOAL_RADIUS_M = 3.0  # R2R-CE success distance
SHARED = ('suppress_steps', 'max_rejections', 'unresolved')


def gate_of(identity):
    return identity['parameters'].get('stop_gate')


def score_events(rows):
    """Verifier decisions against the recorded goal distance, and the episodes they changed."""
    decisions = Counter()
    corrected = false_rejections = false_rejections_recovered = 0
    for row in rows:
        events = (row.get('stop_gate') or {}).get('events') or []
        for event in events:
            near = event['goal_distance_m'] < GOAL_RADIUS_M
            decisions[(event['decision'], event['reason'], 'near' if near else 'far')] += 1
        rejected = [event for event in events if event['decision'] == 'reject']
        success = bool(row['metrics']['success'])
        corrected += sum(1 for event in rejected[:1] if event['goal_distance_m'] >= GOAL_RADIUS_M and success)
        wrong = [event for event in rejected if event['goal_distance_m'] < GOAL_RADIUS_M]
        false_rejections += len(wrong)
        false_rejections_recovered += bool(wrong) and success
    asked = {key: value for key, value in decisions.items() if key[1] == 'verifier'}
    table = {f'{decision}_{where}': sum(v for (d, _, w), v in asked.items() if d == decision and w == where)
             for decision in ('accept', 'reject') for where in ('near', 'far')}
    return {'verifier_decisions': table,
            'accepted_by_cap': sum(v for (d, r, _), v in decisions.items() if r == 'rejection_cap'),
            'masked_stops': sum(v for (d, _, _), v in decisions.items() if d == 'masked'),
            'corrected_episodes': corrected,
            'false_rejections': false_rejections,
            'episodes_with_false_rejection_that_still_succeeded': false_rejections_recovered,
            'definitions': {'near': f'true goal distance < {GOAL_RADIUS_M} m at the proposed stop',
                            'corrected_episodes': 'first rejection was far and the episode succeeded',
                            'false_rejections': 'rejected stops that were near (would have succeeded)'}}


def gate_statistics(rows):
    summaries = [row.get('stop_gate') or {} for row in rows]
    events = [event for summary in summaries for event in summary.get('events') or []]
    asked = [event for event in events if event['reason'] == 'verifier']
    return {'episodes': len(rows),
            'episodes_with_proposed_stop': sum(bool(s.get('proposed_stops')) for s in summaries),
            'proposed_stops': sum(s.get('proposed_stops', 0) for s in summaries),
            'accepted': sum(s.get('accepted', 0) for s in summaries),
            'rejected': sum(s.get('rejected', 0) for s in summaries),
            'verifier_calls': len(asked),
            'stage2_share': mean(event.get('stage') == 2 for event in asked),
            'unresolved_policy_applied': sum(bool(event.get('unresolved_policy_applied')) for event in asked),
            'checklist_conditions_mean': mean(len(s.get('conditions') or []) for s in summaries if s),
            'verifier_seconds_per_episode': mean(sum(e.get('verifier_seconds') or 0.0 for e in s.get('events') or [])
                                                 for s in summaries)}


def analyze(baseline_dir, gate_dir, resamples=2000, seed=20261028):
    baseline_dir, gate_dir = Path(baseline_dir), Path(gate_dir)
    _, baseline_rows, _ = read_verified_run(baseline_dir)
    _, gate_rows, history = read_verified_run(gate_dir)
    base_metadata, base_identity, base_mode = run_identity(baseline_dir)
    gate_metadata, gate_identity, gate_mode = run_identity(gate_dir)
    if base_mode != 'uniform' or gate_mode != 'uniform':
        raise ValueError('The stop verifier is compared with uniform memory on both sides')
    for identity, name in ((base_identity, 'baseline'), (gate_identity, 'gate run')):
        if identity['parameters'].get('prompt_arm', 'none') != 'none':
            raise ValueError(f'The {name} must use the upstream prompt')
    if gate_of(base_identity):
        raise ValueError('The baseline run must have the stop gate off')
    gate = gate_of(gate_identity)
    if not gate:
        raise ValueError(f'{gate_dir.name} has no stop gate')
    differences = comparability(base_identity, gate_identity)
    if differences:
        raise ValueError(f'{gate_dir.name} is not comparable with the baseline: {differences}')
    pairs = pair_rows(baseline_rows, gate_rows)
    by_key = {row['episode_key']: row for row in gate_rows}
    for pair in pairs:
        events = (by_key[pair['episode_key']].get('stop_gate') or {}).get('events') or []
        prefix = events[0]['step'] if events else pair['steps_probe']
        divergence = pair['first_divergence_action']
        pair.update(determinism_prefix=prefix, prefix_mismatch=divergence is not None and divergence < prefix,
                    proposed_stops=len([e for e in events if e['decision'] != 'masked']),
                    rejected=sum(e['decision'] == 'reject' for e in events))
    rng = random.Random(seed)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    touched = [p for p in pairs if p['rejected']]
    summary = {
        'episodes': len(pairs),
        'sr': {'baseline': mean(p['success_baseline'] for p in pairs), 'gate': mean(p['success_probe'] for p in pairs)},
        'spl': {'baseline': mean(p['spl_baseline'] for p in pairs), 'gate': mean(p['spl_probe'] for p in pairs)},
        'delta_sr': paired_delta(pairs, 'success', resamples, rng),
        'delta_sr_scene_clusters': paired_delta(pairs, 'success', resamples, rng, by_scene=True),
        'delta_spl': paired_delta(pairs, 'spl', resamples, rng),
        'flips': {'gained': gained, 'lost': lost}, 'mcnemar_exact_p': mcnemar_exact(gained, lost),
        'episodes_with_rejection': len(touched),
        'stop_endpoints': stop_endpoints(pairs, resamples, rng),
        'determinism': {'prefix_mismatches': sum(p['prefix_mismatch'] for p in pairs),
                        'rule': 'actions before the first proposed stop must match the baseline'},
        'gate': gate_statistics(gate_rows),
        'scoring': score_events(gate_rows),
        'cost': {'elapsed_seconds_per_episode': {'baseline': mean(p['elapsed_seconds_baseline'] for p in pairs),
                                                 'gate': mean(p['elapsed_seconds_probe'] for p in pairs)},
                 'inference_calls_per_episode': {'baseline': mean(p['inference_calls_baseline'] for p in pairs),
                                                 'gate': mean(p['inference_calls_probe'] for p in pairs)},
                 'navigator_peak_gpu_allocated_bytes': max(p['peak_gpu_allocated_bytes_probe'] or 0 for p in pairs)},
    }
    return {'baseline_run': base_metadata['run_id'], 'gate_run': gate_metadata['run_id'], 'stop_gate': gate,
            'verifier': gate_identity.get('stop_verifier'), 'resamples': resamples, 'seed': seed,
            'technical_error_attempts': history['technical_error_attempts'], 'summary': summary, 'pairs': pairs}


def select(reports):
    """The SV record's development choice from reports of one baseline against many gate runs."""
    runs = defaultdict(dict)  # shared settings -> {(mode, tau): report}
    for report in reports:
        gate = report['stop_gate']
        if gate['variant'] != 'checklist':
            continue  # ablation variants are not tuned
        key = tuple(gate[name] for name in SHARED)
        runs[key][(gate['mode'], gate['tau'] if gate['mode'] == 'jepa' else None)] = report
    table, complete = [], []
    for key, arms in sorted(runs.items(), key=lambda item: str(item[0])):
        recent = arms.get(('recent', None))
        jepa = {tau: report for (mode, tau), report in arms.items() if mode == 'jepa'}
        row = {**dict(zip(SHARED, key)), 'recent_delta_sr': recent and recent['summary']['delta_sr']['delta'],
               'jepa_delta_sr_by_tau': {str(tau): r['summary']['delta_sr']['delta'] for tau, r in sorted(jepa.items())}}
        if recent and jepa:
            best_tau = max(sorted(jepa), key=lambda tau: preference(jepa[tau]))
            row.update(best_tau=best_tau,
                       score=(recent['summary']['delta_sr']['delta'] + jepa[best_tau]['summary']['delta_sr']['delta']) / 2,
                       false_rejections=(recent['summary']['scoring']['false_rejections']
                                         + jepa[best_tau]['summary']['scoring']['false_rejections']),
                       rejections=recent['summary']['gate']['rejected'] + jepa[best_tau]['summary']['gate']['rejected'])
            complete.append(row)
        table.append(row)
    if not complete:
        return {'table': table, 'chosen': None}
    order = lambda row: (row['score'], -row['false_rejections'], -row['rejections'])  # noqa: E731
    chosen = max(complete, key=order)
    return {'table': table, 'chosen': {**{name: chosen[name] for name in SHARED}, 'tau': chosen['best_tau'],
                                       'score': chosen['score'], 'false_rejections': chosen['false_rejections'],
                                       'rejections': chosen['rejections']},
            'unresolved_ties': sum(order(row) == order(chosen) for row in complete) - 1,
            'rule': 'max mean(dSR V-R, dSR V-J at its best tau); ties: fewer false rejections, then fewer rejections'}


def preference(report):
    summary = report['summary']
    return summary['delta_sr']['delta'], -summary['scoring']['false_rejections'], -summary['gate']['rejected']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path, help='Gate-off run on the same episodes')
    parser.add_argument('--gate-run', required=True, type=Path, action='append')
    parser.add_argument('--output', required=True, type=Path, help='Full JSON report; never overwrites')
    parser.add_argument('--select', action='store_true', help='Apply the development criterion')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261028)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    reports = [analyze(args.baseline_run, run, args.resamples, args.seed) for run in args.gate_run]
    result = {'runs': reports}
    if args.select:
        result['selection'] = select(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'summaries': {r['gate_run']: r['summary']['delta_sr'] for r in reports},
                      'selection': result.get('selection', {}).get('chosen')}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
