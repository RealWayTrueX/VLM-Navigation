#!/usr/bin/env python3
"""Summarize completed R2R evidence and choose existing, traceable demo videos.

This script neither reruns a policy nor changes benchmark scores. Its failure
indicators are observations, not causal diagnoses. Outputs belong in runtime
storage because source records include instructions and machine-specific paths.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'integrations/streamvln/scripts'))
from eval_support import fingerprint, load_manifest, read_records, sha256_file, valid_completed


def read_verified_run(run):
    metadata = json.loads((run / 'run_metadata.json').read_text())
    if (fingerprint(metadata['identity']) != metadata['config_fingerprint'] or
            sha256_file(run / 'manifest.json') != metadata['identity']['manifest_sha256']):
        raise ValueError('Saved identity or manifest differs from the recorded fingerprint')
    manifest, keys = load_manifest(run / 'manifest.json')
    rows, problems = read_records(run, metadata['config_fingerprint'], keys)
    if problems:
        raise ValueError('Run contains unresolved record problems')
    if any(row.get('run_id') != metadata['run_id'] for row in rows):
        raise ValueError('Record run identity differs from saved run metadata')
    done = {}
    for row in rows:
        if not valid_completed(row, metadata['config_fingerprint']):
            continue
        key = row['episode_key']
        if key in done and any(done[key][field] != row[field] for field in ('metrics', 'actions', 'trajectory', 'seed')):
            raise ValueError('Conflicting completed results cannot be analyzed as one score')
        done.setdefault(key, row)
    if set(done) != set(keys):
        raise ValueError('Complete unique coverage is required before this report')
    for name in ('exitcode', 'launcher_exitcode'):
        if (run / name).read_text().strip() != '0':
            raise ValueError('Run process did not finish successfully')
    errors = [row for row in rows if row['status'] == 'technical_error']
    counts = Counter(row['episode_key'] for row in rows if valid_completed(row, metadata['config_fingerprint']))
    history = {'technical_error_attempts': len(errors),
               'recovered_episode_keys': sorted({row['episode_key'] for row in errors} & set(done)),
               'duplicate_completed_records': sum(count - 1 for count in counts.values()),
               'config_fingerprint': metadata['config_fingerprint']}
    return manifest, [done[key] for key in keys], history


def verified_rows(run):
    manifest, rows, _ = read_verified_run(run)
    return manifest, rows


def matches_full_manifest(run, manifest):
    full_path = run.parent.parent / 'configs/manifests/full.json'
    if not full_path.is_file():
        return False
    full, keys = load_manifest(full_path)
    return (len(keys) == 1839 and full['dataset'] == 'R2R_VLNCE_v1-3' and
            full['split'] == 'val_unseen' and manifest == full)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if any(not math.isfinite(value) for value in values):
        raise ValueError('Nonfinite runtime measurement')
    return {'count': len(values), 'sum': sum(values),
            'mean': sum(values) / len(values) if values else None,
            'p50': percentile(values, 0.5), 'p90': percentile(values, 0.9),
            'max': max(values) if values else None}


def category(row):
    if row['metrics']['success']:
        return 'success'
    if row['termination_reason'] == 'invalid_output_stop':
        return 'invalid_output_stop'
    if row['termination_reason'] == 'max_episode_steps':
        return 'step_limit'
    if row['termination_reason'] == 'stop':
        return 'stop_outside_success_region'
    return 'other_unsuccessful_termination'


def observations(row):
    actions, trajectory = row['actions'], row['trajectory']
    for point in trajectory:
        position = point.get('position')
        if (not isinstance(position, list) or len(position) != 3 or
                any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in position)):
            raise ValueError('Every trajectory position must contain three finite coordinates')
    near_stationary_forward = 0
    longest_turn = current_turn = 0
    previous = None
    for index, action in enumerate(actions):
        before, after = trajectory[index]['position'], trajectory[index + 1]['position']
        distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(before, after)))
        if action == 1 and distance < 0.025:
            near_stationary_forward += 1
        current_turn = current_turn + 1 if action in (2, 3) and action == previous else int(action in (2, 3))
        longest_turn = max(longest_turn, current_turn)
        previous = action
    return {'near_stationary_forward_actions': near_stationary_forward,
            'longest_same_direction_turn_sequence': longest_turn,
            'entered_success_region_without_success': bool(row['metrics']['oracle_success'] and not row['metrics']['success'])}


def choose_videos(rows, limit):
    candidates = [row for row in rows if row.get('video_path') and Path(row['video_path']).is_file()]
    candidates.sort(key=lambda row: (category(row), row['scene_id'], row['episode_key']))
    selected, used_keys, used_scenes = [], set(), set()
    groups = [[row for row in candidates if category(row) == group]
              for group in sorted({category(row) for row in candidates})]
    failed = [row for row in candidates if not row['metrics']['success']]
    indicators = {row['episode_key']: observations(row) for row in failed}
    groups += [[row for row in failed if bool(row['metrics']['oracle_success']) == entered]
               for entered in (True, False)]
    groups += [[row for row in failed if indicators[row['episode_key']][field] >= threshold]
               for field, threshold in [('near_stationary_forward_actions', 1),
                                        ('longest_same_direction_turn_sequence', 24)]]
    for group in groups:
        if not group or any(row['episode_key'] in used_keys for row in group):
            continue
        candidate = group[0]
        selected.append(candidate)
        used_keys.add(candidate['episode_key'])
        used_scenes.add(candidate['scene_id'])
        if len(selected) >= limit:
            break
    for prefer_new_scene in (True, False):
        for row in candidates:
            if len(selected) >= limit:
                break
            if row['episode_key'] in used_keys or (prefer_new_scene and row['scene_id'] in used_scenes):
                continue
            selected.append(row)
            used_keys.add(row['episode_key'])
            used_scenes.add(row['scene_id'])
    return [{'episode_key': row['episode_key'], 'episode_id': row['episode_id'],
             'scene_id': row['scene_id'], 'category': category(row), 'seed': row['seed'],
             'observations': observations(row), 'run_id': row['run_id'],
             'config_fingerprint': row['config_fingerprint'],
             'steps': row['steps'], 'metrics': row['metrics'], 'video_path': row['video_path'],
             'actions_sha256': hashlib.sha256(json.dumps(row['actions']).encode()).hexdigest()}
            for row in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--demo-run-dir', type=Path)
    parser.add_argument('--demo-count', type=int, default=8)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == CODE or CODE in output.parents:
        parser.error('Write raw analysis to external runtime storage')
    if not 1 <= args.demo_count <= 10:
        parser.error('--demo-count must be between 1 and 10')
    manifest, rows, history = read_verified_run(args.run_dir.resolve())
    details = [dict(episode_key=row['episode_key'], category=category(row), **observations(row)) for row in rows]
    count = len(rows)
    report = {'dataset': manifest['dataset'], 'split': manifest['split'],
              'episodes': count, 'coverage': 1.0, 'technical_errors_unresolved': 0,
              'is_full_val_unseen': matches_full_manifest(args.run_dir.resolve(), manifest),
              'record_history': history,
              'success_rate': sum(row['metrics']['success'] for row in rows) / count,
              'failure_rate': sum(1 - row['metrics']['success'] for row in rows) / count,
              'spl': sum(row['metrics']['spl'] for row in rows) / count,
              'outcome_categories': dict(Counter(category(row) for row in rows)),
              'entered_success_region_without_success': sum(row['entered_success_region_without_success'] for row in details),
              'episodes_with_near_stationary_forward': sum(row['near_stationary_forward_actions'] > 0 for row in details),
              'episodes_with_24_same_direction_turns': sum(row['longest_same_direction_turn_sequence'] >= 24 for row in details),
              'indicator_scope': 'Overlapping observations; stationary moves and turns do not establish failure causes',
              'steps': distribution([row['steps'] for row in rows]),
              'episode_seconds': distribution([row.get('elapsed_seconds') for row in rows]),
              'model_inference_seconds': distribution([row.get('inference_seconds') for row in rows]),
              'peak_gpu_allocated_bytes': distribution([row.get('peak_gpu_allocated_bytes') for row in rows]),
              'peak_gpu_reserved_bytes': distribution([row.get('peak_gpu_reserved_bytes') for row in rows]),
              'timing_scope': 'Per-episode times include the run settings; sums across ranks are not elapsed wall time',
              'run_id': args.run_dir.name}
    demo_rows = rows if not args.demo_run_dir else verified_rows(args.demo_run_dir.resolve())[1]
    demos = choose_videos(demo_rows, args.demo_count)
    available = sum(bool(row.get('video_path') and Path(row['video_path']).is_file()) for row in demo_rows)
    demo_report = {'selection': 'Existing videos stratified by observed outcomes/failure indicators then scene diversity; not a random sample; no rerun',
                   'source_run_id': (args.demo_run_dir or args.run_dir).name,
                   'requested': args.demo_count, 'available': available, 'selected': len(demos),
                   'six_to_ten_video_count_satisfied': 6 <= len(demos) <= 10,
                   'verification_status': 'File presence only; independent decode and visual review required',
                   'missing_recorded_video_episode_keys': [row['episode_key'] for row in demo_rows
                       if row.get('video_path') and not Path(row['video_path']).is_file()], 'videos': demos}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in [('analysis.json', report), ('episode_observations.json', details),
                        ('demo_selection.json', demo_report)]:
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
