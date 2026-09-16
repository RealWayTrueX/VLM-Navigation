#!/usr/bin/env python3
"""Audit a completed full R2R run and describe failure observations on CPU.

Uses the original navmeshes and recorded actions; does not rerun a policy or
change benchmark scores. Thresholds define exploratory observations, not causes
or a tuned method. Raw trajectories, instructions and per-step curves remain in
external runtime storage. Only aggregate numeric case facts are publishable.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import time

from analyze_benchmark import CODE, distribution, matches_full_manifest, read_verified_run
from audit_r2r_trace import check_trace_attempts, recompute
from check_mp3d_scene import relative_scene, sha256
from eval_support import episode_key

SCHEMA_VERSION = 1
PRIMARY = ('stop_after_entering', 'limit_after_entering',
           'stop_never_entered_near', 'stop_never_entered_far', 'limit_never_entered')
THRESHOLDS = {'goal_radius_m': 3.0, 'near_miss_upper_m': 4.0,
              'stationary_forward_displacement_m': 0.025,
              'stationary_forward_attempt_streak': 8, 'same_direction_turn_streak': 24,
              'revisit_radius_m': 0.5, 'revisit_min_action_gap': 20,
              'revisit_min_travel_m': 2.0, 'post_best_steps': 50,
              'final_minus_best_m': 2.0, 'long_action_queue': 4}


def classify_failure(success, termination, distances):
    """An exhaustive disjoint partition; success still requires recorded STOP."""
    if success:
        return 'success'
    entered = min(distances) < THRESHOLDS['goal_radius_m']
    if termination not in ('stop', 'invalid_output_stop', 'max_episode_steps'):
        raise ValueError('Unexpected termination cannot be hidden in a failure class')
    if termination == 'max_episode_steps':
        return 'limit_after_entering' if entered else 'limit_never_entered'
    if entered:
        return 'stop_after_entering'
    return ('stop_never_entered_near' if distances[-1] < THRESHOLDS['near_miss_upper_m']
            else 'stop_never_entered_far')


def movement_distances(positions):
    if any(len(p) != 3 or any(not math.isfinite(x) for x in p) for p in positions):
        raise ValueError('Trajectory must contain finite 3D positions')
    return [math.sqrt(sum((b - a) ** 2 for a, b in zip(before, after)))
            for before, after in zip(positions, positions[1:])]


def stationary_segments(actions, movement, threshold=0.025):
    """Consecutive forward attempts below threshold; intervening turns allowed.

    A forward movement at or above threshold ends the segment. STOP ends it.
    Stored start/end indices are 1-based action steps, not video seconds.
    """
    segments, active = [], None
    for step, (action, distance) in enumerate(zip(actions, movement), 1):
        if action == 1 and distance < threshold:
            if active is None:
                active = {'start_step': step, 'end_step': step, 'forward_attempts': 0}
            active['end_step'] = step
            active['forward_attempts'] += 1
        elif action in (0, 1) and active is not None:
            segments.append(active)
            active = None
    if active is not None:
        segments.append(active)
    return segments


def turn_segments(actions):
    segments, active = [], None
    for step, action in enumerate(actions, 1):
        if action in (2, 3):
            if active is None or active['action'] != action:
                if active:
                    segments.append(active)
                active = {'start_step': step, 'end_step': step, 'action': action, 'count': 1}
            else:
                active['count'] += 1
                active['end_step'] = step
        elif active is not None:
            segments.append(active)
            active = None
    if active:
        segments.append(active)
    return segments


def revisit_events(positions, movement, radius=0.5, min_gap=20, min_travel=2.0):
    """Returns to earlier coordinates after travel, excluding in-place turns.

    Both ends must be movement samples (or the initial point). Current movement
    must be at least 2.5 cm. This can include appropriate corrective backtracking;
    it does not prove loops, memory loss or a failure cause.
    """
    cumulative = [0.0]
    for distance in movement:
        cumulative.append(cumulative[-1] + distance)
    eligible = [0] + [i + 1 for i, d in enumerate(movement) if d >= 0.025]
    events = []
    for step in eligible[1:]:
        for prior in eligible:
            if step - prior < min_gap:
                break
            if cumulative[step] - cumulative[prior] < min_travel:
                continue
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(positions[step], positions[prior])))
            if distance <= radius:
                events.append({'step': step, 'prior_step': prior, 'distance_m': distance,
                               'travel_since_prior_m': cumulative[step] - cumulative[prior]})
                break
    return events


def selected_attempt(records, check):
    attempts = []
    for item in records:
        if item['status'] == 'generation' and item['step'] == 0:
            attempts.append([])
        if not attempts:
            raise ValueError('Missing initial trace boundary')
        attempts[-1].append(item)
    return attempts[check['matching_attempt_indices'][0]]


def episode_observations(row, distances, generations):
    actions = row['actions']
    positions = [item['position'] for item in row['trajectory']]
    if len(actions) != row['steps'] or len(positions) != len(actions) + 1 or len(distances) != len(positions):
        raise ValueError('Actions, steps, trajectory and distance curve differ in length')
    if any(action not in (0, 1, 2, 3) for action in actions):
        raise ValueError('Unknown discrete action')
    if any(not math.isfinite(d) or d < 0 for d in distances):
        raise ValueError('Invalid goal-distance curve')
    movement = movement_distances(positions)
    segments = stationary_segments(actions, movement)
    longest = max(segments, key=lambda s: s['forward_attempts'], default=None)
    turns = turn_segments(actions)
    longest_turn = max(turns, key=lambda s: s['count'], default=None)
    revisits = revisit_events(positions, movement)
    entered = [i for i, d in enumerate(distances) if d < 3]
    entries = [i for i in entered if i == 0 or distances[i - 1] >= 3]
    exits = [i for i in range(1, len(distances)) if distances[i] >= 3 and distances[i - 1] < 3]
    best = min(range(len(distances)), key=distances.__getitem__)
    queue_lengths = [len(item['parsed_actions']) for item in generations]
    if not queue_lengths:
        raise ValueError('Episode has no recorded generations')
    success = bool(row['metrics']['success'])
    value = {'episode_id': str(row['episode_id']), 'scene_id': Path(row['scene_id']).stem,
             'success': success, 'category': classify_failure(success, row['termination_reason'], distances),
             'termination': 'limit' if row['termination_reason'] == 'max_episode_steps' else 'stop',
             'steps': row['steps'], 'final_distance_m': distances[-1], 'min_distance_m': min(distances),
             'start_distance_m': distances[0], 'first_goal_entry_step': entries[0] if entries else None,
             'first_goal_exit_step': exits[0] if exits else None, 'goal_exit_count': len(exits),
             'inside_goal_steps': len(entered), 'best_step': best, 'steps_after_best': row['steps'] - best,
             'final_minus_best_m': distances[-1] - min(distances),
             'stationary_forward_count': sum(s['forward_attempts'] for s in segments),
             'forward_count': actions.count(1),
             'max_stationary_forward_streak': longest['forward_attempts'] if longest else 0,
             'stationary_streak_start_step': longest['start_step'] if longest else None,
             'stationary_streak_end_step': longest['end_step'] if longest else None,
             'max_same_direction_turn_streak': longest_turn['count'] if longest_turn else 0,
             'turn_streak_start_step': longest_turn['start_step'] if longest_turn else None,
             'revisit_step_count': len(revisits), 'first_revisit_step': revisits[0]['step'] if revisits else None,
             'queue_max': max(queue_lengths), 'queue_over_four_count': sum(n > 4 for n in queue_lengths),
             'generation_count': len(generations), 'invalid_output_count': row['invalid_output_count']}
    flags = []
    for flag, condition in (
            ('stationary_forward', value['stationary_forward_count'] > 0),
            ('sustained_stationary_forward', value['max_stationary_forward_streak'] >= 8),
            ('repeated_turn', value['max_same_direction_turn_streak'] >= 24),
            ('spatial_revisit', bool(revisits)),
            ('goal_entered_then_left', bool(exits)),
            ('late_distance_regression', value['steps_after_best'] >= 50 and value['final_minus_best_m'] >= 2),
            ('long_action_queue', value['queue_over_four_count'] > 0),
            ('invalid_output', value['invalid_output_count'] > 0)):
        if condition:
            flags.append(flag)
    value['flags'] = flags
    sensitivity = {
        'stationary_displacement': {str(t): sum(s['forward_attempts'] for s in stationary_segments(actions, movement, t))
                                    for t in (0.01, 0.025, 0.05)},
        'revisit_radius': {str(r): len(revisit_events(positions, movement, radius=r)) for r in (0.25, 0.5, 1.0)}}
    detail = {'summary': value, 'episode_key': row['episode_key'],
              'geodesic_distance_by_step_m': distances,
              'movement_distance_by_step_m': movement,
              'goal_entry_steps': entries, 'goal_exit_steps': exits,
              'stationary_forward_segments': segments, 'turn_segments': turns,
              'revisit_events': revisits,
              'generation_action_queues': [{'step': g['step'], 'length': len(g['parsed_actions']),
                                           'actions': g['parsed_actions']} for g in generations],
              'sensitivity': sensitivity}
    return value, detail


def rates(rows, predicate):
    result = {}
    for name, group in (('failure', [r for r in rows if not r['success']]),
                        ('success', [r for r in rows if r['success']]), ('all', rows)):
        count = sum(bool(predicate(r)) for r in group)
        result[name] = {'count': count, 'denominator': len(group),
                        'fraction': count / len(group) if group else None}
    return result


def aggregate(rows, details):
    failures = [row for row in rows if not row['success']]
    categories = Counter(row['category'] for row in failures)
    if set(categories) - set(PRIMARY) or sum(categories.values()) != len(failures):
        raise ValueError('Failure partition is not exhaustive')
    indicators = ('stationary_forward', 'sustained_stationary_forward', 'repeated_turn',
                  'spatial_revisit', 'goal_entered_then_left', 'late_distance_regression',
                  'long_action_queue', 'invalid_output')
    by_id = {(d['summary']['scene_id'], d['summary']['episode_id']): d for d in details}
    def sensitivity_value(row, kind, key):
        return by_id[(row['scene_id'], row['episode_id'])]['sensitivity'][kind][str(key)]
    result = {
        'counts': {'total': len(rows), 'success': len(rows) - len(failures), 'failure': len(failures),
                   'failure_fraction': len(failures) / len(rows),
                   'failed_after_entering': sum(r['first_goal_entry_step'] is not None for r in failures),
                   'failed_never_entered': sum(r['first_goal_entry_step'] is None for r in failures),
                   'failed_stop': sum(r['termination'] == 'stop' for r in failures),
                   'failed_limit': sum(r['termination'] == 'limit' for r in failures)},
        'primary_categories': [{'id': key, 'count': categories[key], 'failure_fraction': categories[key] / len(failures),
                                'total_fraction': categories[key] / len(rows)} for key in PRIMARY],
        'secondary_indicators': [{'id': flag, **rates(rows, lambda r, f=flag: f in r['flags'])} for flag in indicators],
        'cross_tables': {
            'category_by_indicator': {category: {flag: sum(r['category'] == category and flag in r['flags']
                                                        for r in failures) for flag in indicators} for category in PRIMARY},
            'failure_indicator_overlap': {left: {right: sum(left in r['flags'] and right in r['flags'] for r in failures)
                                                  for right in indicators} for left in indicators}},
        'sensitivity': {
            'stationary_forward_displacement_m': [{'threshold': t, **rates(rows, lambda r, t=t: sensitivity_value(r, 'stationary_displacement', t) > 0)}
                                                   for t in (0.01, 0.025, 0.05)],
            'stationary_forward_attempt_streak': [{'threshold': n, **rates(rows, lambda r, n=n: r['max_stationary_forward_streak'] >= n)}
                                                  for n in (4, 8, 16, 32)],
            'same_direction_turn_streak': [{'threshold': n, **rates(rows, lambda r, n=n: r['max_same_direction_turn_streak'] >= n)}
                                           for n in (12, 24, 36)],
            'revisit_radius_m': [{'threshold': radius, **rates(rows, lambda r, radius=radius: sensitivity_value(r, 'revisit_radius', radius) > 0)}
                                 for radius in (0.25, 0.5, 1.0)],
            'stop_never_entered_near_upper_m': [{'threshold': upper, 'failure_count': sum(r['termination'] == 'stop' and r['first_goal_entry_step'] is None and r['final_distance_m'] < upper for r in failures)}
                                               for upper in (3.5, 4.0, 5.0)]},
        'distributions': {group: {field: distribution([r[field] for r in subset])
                                for field in ('steps', 'final_distance_m', 'min_distance_m', 'steps_after_best', 'final_minus_best_m', 'queue_max')}
                          for group, subset in (('failure', failures), ('success', [r for r in rows if r['success']]))},
        'scenes': [],
        'failures': failures}
    for scene in sorted({r['scene_id'] for r in rows}):
        subset = [r for r in rows if r['scene_id'] == scene]
        failed = [r for r in subset if not r['success']]
        result['scenes'].append({'scene_id': scene, 'total': len(subset), 'failure': len(failed),
                                 'success': len(subset) - len(failed), 'sr': 1 - len(failed) / len(subset),
                                 'primary_categories': {key: sum(r['category'] == key for r in failed) for key in PRIMARY}})
    return result


def rounded(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def verify_merged_rows(run, rows):
    """The convenient merged export must be identical to verified rank records."""
    merged = [json.loads(line) for line in (run / 'episodes.jsonl').read_text().splitlines() if line]
    by_key = {r['episode_key']: r for r in merged}
    if len(merged) != len(by_key) or set(by_key) != {r['episode_key'] for r in rows}:
        raise ValueError('Merged export has missing, duplicate or foreign episode keys')
    if any(by_key[r['episode_key']] != r for r in rows):
        raise ValueError('Merged export differs from verified rank records')


def verify_summary(summary, rows, metadata):
    if (summary.get('run_id') != metadata['run_id'] or
            summary.get('config_fingerprint') != metadata['config_fingerprint'] or
            summary.get('completed') != len(rows) or summary.get('unique_count') != len(rows) or
            any(summary.get(field) != 0 for field in ('technical_error', 'missing', 'incomplete')) or
            not summary.get('full_val_unseen_complete')):
        raise ValueError('Saved summary coverage/identity differs from verified records')
    values = {'sr': sum(r['metrics']['success'] for r in rows) / len(rows),
              'spl': sum(r['metrics']['spl'] for r in rows) / len(rows),
              'oracle_success': sum(r['metrics']['oracle_success'] for r in rows) / len(rows),
              'distance_to_goal': sum(r['metrics']['distance_to_goal'] for r in rows) / len(rows)}
    if any(abs(summary['metrics'][key] - value) > 1e-12 for key, value in values.items()):
        raise ValueError('Saved aggregate metrics differ from the completed records')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--public-output', type=Path)
    args = parser.parse_args()
    runtime, run, output = (p.expanduser().resolve() for p in (args.runtime_root, args.run_dir, args.output_dir))
    if not output.is_relative_to(runtime) or output.is_relative_to(CODE):
        parser.error('Private --output-dir must be in external runtime storage')
    if output.exists() or (args.public_output and args.public_output.exists()):
        parser.error('Refusing to replace existing analysis evidence')
    start = time.perf_counter()
    manifest, records, history = read_verified_run(run)
    if not matches_full_manifest(run, manifest) or len(records) != 1839:
        raise ValueError('Requires the complete locked 1839-episode validation manifest')
    if history['duplicate_completed_records'] or history['technical_error_attempts']:
        raise ValueError('This analysis requires unique, error-free completed rank records')
    verify_merged_rows(run, records)
    metadata = json.loads((run / 'run_metadata.json').read_text())
    metrics = verify_summary(json.loads((run / 'summary.json').read_text()), records, metadata)
    for rank in {r['rank'] for r in records}:
        config = json.loads((run / f'rank_{rank}_runtime.json').read_text())['resolved_config']['habitat']
        if (config['environment']['max_episode_steps'] != 500 or
                config['task']['measurements']['success']['success_distance'] != 3.0 or
                config['task']['measurements']['distance_to_goal']['distance_to'] != 'POINT'):
            raise ValueError('Resolved scoring protocol differs from 500-step POINT/3-m protocol')
    annotation = runtime / 'data/datasets/r2r/val_unseen/val_unseen.json.gz'
    if sha256(annotation) != manifest['annotation_sha256']:
        raise ValueError('Annotation hash differs from run manifest')
    with gzip.open(annotation, 'rt') as stream:
        annotated = json.load(stream)['episodes']
    episodes = {episode_key(ep): ep for ep in annotated}
    if len(annotated) != len(episodes) or set(episodes) != {r['episode_key'] for r in records}:
        raise ValueError('Official annotation coverage differs from completed full manifest')
    known = {row['episode_key'] for row in records}
    traces = defaultdict(list)
    for path in sorted(run.glob('trace_rank_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                item = json.loads(line)
                if item.get('episode_key') not in known:
                    raise ValueError('Trace includes an unknown episode identity')
                traces[item['episode_key']].append(item)
    import habitat_sim
    finders, scene_provenance = {}, []
    for scene in sorted({str(relative_scene(row['scene_id'])) for row in records}):
        navmesh = runtime / 'data/scene_datasets' / Path(scene).with_suffix('.navmesh')
        digest = sha256(navmesh)
        identity = [item for item in metadata['identity']['scene_files'] if Path(item['path']).suffix == '.navmesh'
                    and str(relative_scene(Path(item['path']).with_suffix('.glb'))) == scene]
        if len(identity) != 1 or identity[0]['sha256'] != digest:
            raise ValueError('Original navmesh differs from evaluated identity')
        finder = habitat_sim.PathFinder()
        if not finder.load_nav_mesh(str(navmesh)) or not finder.is_loaded:
            raise ValueError('Cannot load original navmesh')
        finders[scene] = finder
        scene_provenance.append({'scene_id': Path(scene).stem, 'navmesh_sha256': digest})
    rows, details = [], []
    metric_max_error = 0.0
    for row in records:
        check = check_trace_attempts(row, traces[row['episode_key']])
        if not check['passed'] or check['attempt_count'] != 1:
            raise ValueError('Trace identity, queue or attempt audit failed: ' + row['episode_id'])
        measured = recompute(row, episodes[row['episode_key']], finders[str(relative_scene(row['scene_id']))])
        if not measured['passed']:
            raise ValueError('Independent CPU metric/official start audit failed: ' + row['episode_id'])
        metric_max_error = max(metric_max_error, max(measured['metric_absolute_errors'].values()))
        generations = [item for item in selected_attempt(traces[row['episode_key']], check) if item['status'] == 'generation']
        aggregate_row, detail = episode_observations(row, measured['geodesic_distance_by_step_m'], generations)
        detail['metrics_check'] = measured
        detail['trace_check'] = check
        rows.append(aggregate_row)
        details.append(detail)
    report = aggregate(rows, details)
    report.update({'schema_version': SCHEMA_VERSION, 'generated_utc': datetime.now(timezone.utc).isoformat(),
                   'run': metadata['run_id'], 'dataset': manifest['dataset'], 'split': manifest['split'],
                   'metrics': metrics, 'protocol': {'max_steps': 500, 'goal_distance': 'POINT geodesic',
                    'success': 'STOP executed and final geodesic distance strictly below 3 m',
                    'step_numbering': '0 is initial observation; step N follows N actions; STOP counts as an action',
                    'thresholds': THRESHOLDS},
                   'interpretation': {
                       'primary': 'Mutually exclusive outcome partition covering every failed episode',
                       'secondary': 'Overlapping observations; associations do not establish causes',
                       'stationary': 'Forward displacement below threshold; intervening turns allowed in forward-attempt streaks. This is not a measured collision signal.',
                       'revisit': 'Return within radius after at least 20 actions and 2 m translation; both samples must follow movement (initial sample allowed). Appropriate backtracking can qualify.',
                       'goal': 'Goal distances are ground-truth diagnostic measurements unavailable to the policy. Entering the radius is not proof of correctly following the instruction.',
                       'tuning': 'Exploratory thresholds on val_unseen. Do not tune methods here and claim independent test improvement; develop on a separate split and pre-register held-out comparisons.',
                       'causes': 'No causal labels for collision, perception, instruction grounding, memory or planning are inferred from these records.'},
                   'verification': {'unique_episodes': len(records), 'scene_count': len(finders),
                       'official_start_and_rotation_unchanged': True, 'original_navmeshes_match_run_identity': True,
                       'geodesic_recomputed_every_step': True, 'metric_comparisons': len(records) * 5,
                       'max_metric_absolute_error': metric_max_error, 'trace_identity_and_queues_passed': True,
                       'merged_export_identical_to_rank_records': True, 'aggregate_metrics_match_saved_summary': True,
                       'technical_errors': 0, 'duplicate_completed': 0, 'missing_episodes': 0,
                       'policy_rerun': False, 'navmesh_rebuilt': False},
                   'provenance': {'config_fingerprint': metadata['config_fingerprint'],
                       'annotation_sha256': manifest['annotation_sha256'],
                       'script_sha256': sha256(Path(__file__)),
                       'helper_sha256': {name: sha256(CODE / 'scripts' / name) for name in ('analyze_benchmark.py', 'audit_r2r_trace.py', 'check_mp3d_scene.py')},
                       'source_sha256': {p.name: sha256(p) for p in sorted(run.iterdir())
                           if p.name in ('episodes.jsonl', 'manifest.json', 'run_metadata.json', 'summary.json')
                           or (p.name.startswith(('rank_', 'trace_rank_')) and p.suffix == '.jsonl')
                           or (p.name.startswith('rank_') and p.name.endswith('_runtime.json'))},
                       'scenes': scene_provenance}})
    # Public examples include reviewed video cases and one deterministic exemplar
    # of each category/observable. Selection is explanatory, never representative.
    selected = {str(i) for i in (433, 495, 1460, 211, 730, 1121, 47, 1590)}
    for category in PRIMARY:
        group = [r for r in rows if r['category'] == category]
        if group:
            selected.add(min(group, key=lambda r: int(r['episode_id']))['episode_id'])
    failed = [r for r in rows if not r['success']]
    for field in ('max_stationary_forward_streak', 'max_same_direction_turn_streak', 'revisit_step_count', 'queue_max', 'steps_after_best'):
        selected.add(max(failed, key=lambda r: (r[field], -int(r['episode_id'])))['episode_id'])
    representatives = []
    for detail in details:
        row = detail['summary']
        if row['episode_id'] in selected:
            distances = detail['geodesic_distance_by_step_m']
            stride = max(1, math.ceil((len(distances) - 1) / 65))
            indices = set(range(0, len(distances), stride)) | {0, len(distances) - 1, row['best_step']}
            indices.update(detail['goal_entry_steps'] + detail['goal_exit_steps'])
            for key in ('stationary_streak_start_step', 'stationary_streak_end_step', 'first_revisit_step'):
                if row[key] is not None:
                    indices.add(row[key])
            representatives.append(dict(row, distance_curve=[[i, distances[i]] for i in sorted(indices)],
                                        goal_entry_steps=detail['goal_entry_steps'], goal_exit_steps=detail['goal_exit_steps']))
    report['representative_cases'] = representatives
    report['representative_selection'] = 'Eight published demo IDs plus first ID per category and maxima of selected observations; nonrandom; curves downsampled with key event steps retained.'
    report['analysis_seconds'] = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=False)
    (output / 'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (output / 'episodes.jsonl').open('w') as stream:
        for detail in details:
            stream.write(json.dumps(detail, separators=(',', ':'), allow_nan=False) + '\n')
    if args.public_output:
        public = json.dumps(rounded(report), separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n'
        if len(public.encode()) >= 800 * 1024:
            raise ValueError('Public summary exceeds the 800 KiB budget')
        args.public_output.parent.mkdir(parents=True, exist_ok=True)
        args.public_output.write_text(public)
    print(json.dumps({'counts': report['counts'], 'primary_categories': report['primary_categories'],
                      'secondary_indicators': report['secondary_indicators'], 'verification': report['verification'],
                      'analysis_seconds': report['analysis_seconds']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
