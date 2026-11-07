#!/usr/bin/env python3
"""Look-back stopping (SV2 record): offline scores on a gate-off run, and online runs against it.

--offline scores every development candidate of R and E on a gate-off run, with the true
geodesic distance from the navmesh at every recorded pose. An early stop (E, threshold
theta) ends the episode at the first decision call before the executed stop whose
first-action STOP probability exceeds theta. A retreat (R, distance d) ends it at the
latest pose at least d metres of path before the executed STOP, as if the return along
the same path landed exactly there; the path length grows by the way back. SPL uses the
geodesic distance from the start pose to the goal.

--run pairs online look-back runs with the gate-off run: the actions before the first
intervention must equal the baseline's (the determinism check), and returns report how
far they landed from their target pose. --offline-report adds the online-against-offline
check of the record. --select applies the record's development criterion.
"""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import random
import sys

from analyze_benchmark import read_verified_run
from analyze_memory_probe import comparability, mcnemar_exact, mean, paired_delta, run_identity, scene_name

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import lookback  # noqa: E402

GOAL_RADIUS_M = 3.0
DISTANCES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.3)
MAX_STEPS = 500


def stop_probabilities(run_dir):
    """{episode key: {decision step: probability of STOP as the chunk's first action}} from the traces."""
    found = {}
    for path in sorted(Path(run_dir).glob('trace_rank_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                first = (row.get('decision_logprobs') or {}).get('action_at_first_action') if row.get(
                    'status') == 'generation' else None
                if first and 'STOP' in first:
                    found.setdefault(row['episode_key'], {})[int(row['step'])] = math.exp(first['STOP'])
    return found


def spl(success, shortest, path_length):
    return float(success) * shortest / max(path_length, shortest) if shortest > 0 else float(success)


def score_early(row, distances, probabilities, shortest, theta):
    """(success, SPL, changed) when the agent stops at the first decision whose STOP probability exceeds theta."""
    stopped = row['termination_reason'] != 'max_episode_steps'
    last = len(row['actions']) - 1 if stopped else len(row['actions'])  # stop step, or past the end
    early = [step for step in sorted(probabilities) if step < last and probabilities[step] > theta]
    if not early:
        return None
    step = early[0]
    positions = [state['position'] for state in row['trajectory'][:step + 1]]
    success = distances[step] < GOAL_RADIUS_M
    return success, spl(success, shortest, lookback.path_back(positions)[0]), True


def score_retreat(row, distances, shortest, distance):
    """(success, SPL, changed) when the agent returns d metres along its own path at its executed STOP."""
    if row['termination_reason'] == 'max_episode_steps':
        return None
    stop = len(row['actions']) - 1
    positions = [state['position'] for state in row['trajectory'][:stop + 1]]
    target = lookback.retreat_target(positions, distance)
    if target is None:
        return None
    plan = lookback.return_actions(row['actions'][:stop], positions, target)
    if stop + len(plan) + 1 > MAX_STEPS:
        return None
    success = distances[target] < GOAL_RADIUS_M
    walked = lookback.path_back(positions)
    return success, spl(success, shortest, walked[0] + walked[target]), True


def summarize(pairs, resamples, rng):
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    return {'episodes': len(pairs), 'changed': sum(p['changed'] for p in pairs),
            'sr': {'baseline': mean(p['success_baseline'] for p in pairs), 'probe': mean(p['success_probe'] for p in pairs)},
            'spl': {'baseline': mean(p['spl_baseline'] for p in pairs), 'probe': mean(p['spl_probe'] for p in pairs)},
            'delta_sr': paired_delta(pairs, 'success', resamples, rng),
            'delta_sr_scene_clusters': paired_delta(pairs, 'success', resamples, rng, by_scene=True),
            'delta_spl': paired_delta(pairs, 'spl', resamples, rng),
            'flips': {'gained': gained, 'lost': lost}, 'mcnemar_exact_p': mcnemar_exact(gained, lost)}


def episode_geometry(rows, data_root):
    """Per episode: geodesic distance to the goal at every recorded pose, and from the start pose."""
    import habitat_sim
    split = json.loads(rows[0]['episode_key'])[1]
    with gzip.open(Path(data_root) / 'datasets' / 'r2r' / split / f'{split}.json.gz', 'rt') as stream:
        goals = {(e['scene_id'], str(e['episode_id'])): e['goals'][0]['position'] for e in json.load(stream)['episodes']}
    finders, geometry = {}, {}
    for row in rows:
        scene, episode = json.loads(row['episode_key'])[2:4]
        if scene not in finders:
            finders[scene] = habitat_sim.PathFinder()
            finders[scene].load_nav_mesh(str(Path(data_root) / 'scene_datasets' / scene.replace('.glb', '.navmesh')))

        def geodesic(point, goal=goals[(scene, episode)], finder=finders[scene]):
            path = habitat_sim.ShortestPath()
            path.requested_start, path.requested_end = point, goal
            return path.geodesic_distance if finder.find_path(path) else math.inf
        distances = [geodesic(state['position']) for state in row['trajectory']]
        geometry[row['episode_key']] = {'distances': distances, 'shortest': distances[0]}
    return geometry


def offline(baseline_dir, data_root, resamples=2000, seed=20261028, geometry=None):
    _, rows, history = read_verified_run(Path(baseline_dir))
    geometry = geometry or episode_geometry(rows, data_root)
    probabilities = stop_probabilities(baseline_dir)
    check = max(abs(geometry[r['episode_key']]['distances'][-1] - r['metrics']['distance_to_goal']) for r in rows)
    candidates = [('retreat', d) for d in DISTANCES] + [('early', t) for t in THRESHOLDS]
    report = {'baseline_run': Path(baseline_dir).name, 'technical_error_attempts': history['technical_error_attempts'],
              'final_distance_check_max_error_m': check, 'resamples': resamples, 'seed': seed, 'candidates': []}
    for family, value in candidates:
        rng = random.Random(seed)
        pairs = []
        for row in rows:
            g = geometry[row['episode_key']]
            if family == 'retreat':
                scored = score_retreat(row, g['distances'], g['shortest'], value)
            else:
                scored = score_early(row, g['distances'], probabilities.get(row['episode_key'], {}), g['shortest'],
                                     value)
            base_success, base_spl = float(row['metrics']['success']), float(row['metrics']['spl'])
            success, spl_value, changed = scored if scored else (base_success, base_spl, False)
            pairs.append({'episode_key': row['episode_key'], 'scene': scene_name(row['episode_key']),
                          'success_baseline': base_success, 'success_probe': float(success),
                          'spl_baseline': base_spl, 'spl_probe': spl_value, 'changed': changed})
        report['candidates'].append({'family': family, 'parameter': value, **summarize(pairs, resamples, rng)})
    return report


def first_intervention(row):
    event = (row.get('lookback') or {}).get('event')
    return None if event is None else int(event['step'])


def online(baseline_dir, run_dir, resamples=2000, seed=20261028):
    _, base_rows, _ = read_verified_run(Path(baseline_dir))
    _, rows, history = read_verified_run(Path(run_dir))
    _, base_identity, _ = run_identity(Path(baseline_dir))
    metadata, identity, _ = run_identity(Path(run_dir))
    differences = comparability(base_identity, identity)
    if differences:
        raise ValueError(f'{Path(run_dir).name} is not comparable with the baseline: {differences}')
    settings = identity['parameters'].get('lookback')
    if not settings:
        raise ValueError(f'{Path(run_dir).name} has no look-back')
    if base_identity['parameters'].get('lookback') or base_identity['parameters'].get('stop_gate'):
        raise ValueError('The baseline run must have look-back and the stop gate off')
    base = {row['episode_key']: row for row in base_rows}
    pairs, mismatches, events = [], 0, []
    for row in rows:
        b = base[row['episode_key']]
        step = first_intervention(row)
        prefix = len(b['actions']) if step is None else step
        mismatches += row['actions'][:prefix] != b['actions'][:prefix]
        event = (row.get('lookback') or {}).get('event')
        if event:
            events.append(event)
        pairs.append({'episode_key': row['episode_key'], 'scene': scene_name(row['episode_key']),
                      'success_baseline': float(b['metrics']['success']), 'success_probe': float(row['metrics']['success']),
                      'spl_baseline': float(b['metrics']['spl']), 'spl_probe': float(row['metrics']['spl']),
                      'changed': row['actions'] != b['actions']})
    returns = [e for e in events if e.get('return_actions')]
    landing = [e['landing_error_m'] for e in returns if 'landing_error_m' in e]
    answers = [e['answers'] for e in events if e.get('answers')]
    summary = summarize(pairs, resamples, random.Random(seed))
    summary.update(
        determinism={'prefix_mismatches': mismatches, 'rule': 'actions before the first intervention equal the baseline'},
        events={'episodes_with_event': len(events), 'triggers': dict(Counter(e['trigger'] for e in events)),
                'returns': len(returns), 'skipped_for_step_limit': sum(e.get('skipped') == 'step_limit' for e in events),
                'mean_return_actions': mean(e['return_actions'] for e in returns),
                'landing_within_0_25_m': mean(error < 0.25 for error in landing),
                'landing_error_max_m': max(landing) if landing else None,
                'landing_inside_radius': sum(1 for e in returns if e.get('goal_distance_at_landing_m', math.inf) < GOAL_RADIUS_M)},
        judge=None if settings['mode'] != 'judge' else {
            'asked': len(answers), 'agreed': sum(a[0]['step'] == a[1]['step'] for a in answers if len(a) == 2),
            'chosen_earlier_view': sum(e.get('target_step') is not None for e in events),
            'judge_seconds_per_call': mean(e.get('judge_seconds') or 0.0 for e in events if e.get('answers'))})
    return {'baseline_run': Path(baseline_dir).name, 'run': metadata['run_id'], 'lookback': settings,
            'technical_error_attempts': history['technical_error_attempts'], 'summary': summary}


def family_key(entry):
    return entry['family'], entry['parameter']


def select(offline_report, online_reports=()):
    """The record's choice: the best candidate per family, then the primary system X*."""
    entries = [dict(family=c['family'], parameter=c['parameter'], delta_sr=c['delta_sr']['delta'])
               for c in offline_report['candidates']]
    entries += [dict(family='judge', parameter=r['lookback']['window'], delta_sr=r['summary']['delta_sr']['delta'],
                     run=r['run']) for r in online_reports if r['lookback']['mode'] == 'judge']
    smaller = {'retreat': lambda v: -v, 'early': lambda v: v, 'judge': lambda v: -v}  # ties: smaller intervention
    winners = {}
    for family in ('early', 'retreat', 'judge'):
        group = [e for e in entries if e['family'] == family]
        if group:
            winners[family] = max(group, key=lambda e: (e['delta_sr'], smaller[family](e['parameter'])))
    preference = {'early': 2, 'retreat': 1, 'judge': 0}  # ties between families: E, then R, then L
    primary = max(winners.values(), key=lambda e: (e['delta_sr'], preference[e['family']])) if winners else None
    return {'winners': winners, 'primary': primary,
            'rule': 'per family max dSR (ties: smaller intervention); primary max dSR (ties: early, retreat, judge)'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path, help='Gate-off run with look-back off')
    parser.add_argument('--offline', action='store_true', help='Score the R and E candidates offline')
    parser.add_argument('--data-root', type=Path, help='Runtime data folder (datasets/, scene_datasets/)')
    parser.add_argument('--run', type=Path, action='append', default=[], help='Online look-back run')
    parser.add_argument('--offline-report', type=Path, help='Earlier --offline output, for --select and the check')
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--output', required=True, type=Path, help='Full JSON report; never overwrites')
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261028)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    if args.offline and not args.data_root:
        parser.error('--offline needs --data-root')
    result = {}
    if args.offline:
        result['offline'] = offline(args.baseline_run, args.data_root, args.resamples, args.seed)
    elif args.offline_report:
        result['offline'] = json.loads(args.offline_report.read_text())['offline']
    result['online'] = [online(args.baseline_run, run, args.resamples, args.seed) for run in args.run]
    if 'offline' in result:
        estimates = {family_key(c): c['delta_sr']['delta'] for c in result['offline']['candidates']}
        for report in result['online']:
            key = (report['lookback']['mode'], report['lookback'].get('distance', report['lookback'].get('threshold')))
            if key in estimates:
                report['offline_delta_sr'] = estimates[key]
                report['online_minus_offline_points'] = 100 * (report['summary']['delta_sr']['delta'] - estimates[key])
    if args.select:
        result['selection'] = select(result['offline'], result['online'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    view = {'offline': [(c['family'], c['parameter'], c['changed'], c['delta_sr'], c['flips'])
                        for c in result.get('offline', {}).get('candidates', [])],
            'online': [(r['run'], r['summary']['delta_sr'], r['summary']['determinism'], r.get('online_minus_offline_points'))
                       for r in result['online']],
            'selection': result.get('selection')}
    print(json.dumps(view, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
