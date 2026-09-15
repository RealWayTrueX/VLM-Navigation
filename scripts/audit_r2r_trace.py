#!/usr/bin/env python3
"""Independently audit completed R2R traces using original navmeshes on CPU.

No simulator, policy, replacement navmesh, or new benchmark run is created.
Optional video checks decode existing files and extract inspection frames only.
Run this in the optional Habitat environment after the evaluated run exits.
"""
import argparse
from collections import defaultdict
import gzip
import json
import re
from pathlib import Path
import time

from analyze_benchmark import verified_rows
from check_mp3d_scene import dump, relative_scene, sha256
from eval_support import episode_key


def trace_identity_matches(row, item):
    try:
        return (all(item.get(key) == row.get(key) for key in
                    ('run_id', 'config_fingerprint', 'seed', 'rank', 'episode_key')) and
                episode_key(item) == row['episode_key'])
    except (KeyError, TypeError, ValueError):
        return False


def check_trace(row, records):
    """Check recorded generations, their complete action queues and poses."""
    errors, queue = [], []
    step = calls = invalid = 0
    mapping = {'STOP': 0, '↑': 1, '←': 2, '→': 3}
    for item in records:
        if not trace_identity_matches(row, item):
            errors.append('Trace run/seed/rank/scene/episode/instruction identity differs from completed record')
        if item['status'] == 'generation':
            calls += 1
            if queue or item['step'] != step:
                errors.append('Generation occurs before the previous queue is exhausted or at the wrong step')
            parsed = [mapping[token] for token in re.findall('STOP|↑|←|→', item['raw_text'])]
            if parsed != item['parsed_actions'] or bool(item['invalid_output']) != (not parsed):
                errors.append('Raw generation and recorded action parsing differ')
            invalid += int(not parsed)
            queue = parsed or [0]
        elif item['status'] == 'action':
            if not queue or queue.pop(0) != item['action']:
                errors.append('Executed action does not match the unmodified generation queue')
            if step >= len(row['actions']):
                errors.append('Trace contains actions beyond the completed record')
                continue
            if (item['step'] != step + 1 or item['action'] != row['actions'][step] or
                    item['agent_state'] != row['trajectory'][step + 1]):
                errors.append('Action step, action ID or resulting pose differs from completed record')
            step += 1
        else:
            errors.append('Unexpected trace record type')
    if (step != row['steps'] or calls != row['inference_calls'] or
            invalid != row['invalid_output_count']):
        errors.append('Trace action/generation/invalid-output counts differ from completed record')
    if 0 in row['actions'][:-1]:
        errors.append('Actions occurred after STOP')
    if row['actions'] and row['actions'][-1] == 0:
        expected_reason = 'invalid_output_stop' if invalid else 'stop'
    else:
        expected_reason = 'max_episode_steps' if step >= 500 else 'environment_episode_over'
    if row['termination_reason'] != expected_reason:
        errors.append('Termination reason does not match the executed STOP/step-limit behavior')
    return {'passed': not errors, 'errors': errors, 'action_records': step,
            'generation_records': calls, 'invalid_generations': invalid,
            'unused_actions_at_termination': queue}


def check_trace_attempts(row, records):
    """Keep prior attempts visible while matching the adopted completed row."""
    attempts, boundary_error = [], False
    for item in records:
        if item.get('status') == 'generation' and item.get('step') == 0:
            attempts.append([])
        if not attempts:
            boundary_error = True
            attempts.append([])
        attempts[-1].append(item)
    checks = [check_trace(row, attempt) for attempt in attempts]
    matching = [index for index, check in enumerate(checks) if check['passed']]
    identity_error = any(not trace_identity_matches(row, item) for item in records)
    later_nonmatching = [index for index, check in enumerate(checks)
                         if matching and index > matching[0] and not check['passed']]
    # Timings can vary for equivalent reruns; differing generated content is
    # still reported as ambiguous even when it parses into the same actions.
    signatures = {json.dumps([{key: value for key, value in item.items()
                               if key != 'inference_seconds'} for item in attempts[index]],
                             sort_keys=True, ensure_ascii=False) for index in matching}
    ambiguous = boundary_error or len(signatures) > 1 or bool(later_nonmatching)
    return {'passed': bool(matching) and not ambiguous and not identity_error,
            'ambiguous': ambiguous, 'missing_initial_generation_boundary': boundary_error,
            'identity_mismatch_in_any_attempt': identity_error,
            'unexpected_later_nonmatching_attempt_indices': later_nonmatching,
            'attempt_count': len(attempts), 'matching_attempt_indices': matching,
            'equivalent_duplicate_matches': max(0, len(matching) - 1) if not ambiguous else 0,
            'historical_nonmatching_attempt_count': sum(index < matching[0] for index, check in enumerate(checks)
                                                       if matching and not check['passed']),
            'attempt_checks': checks}


def recompute(row, episode, finder):
    import habitat_sim
    import numpy as np
    positions = np.asarray([item['position'] for item in row['trajectory']], dtype=np.float32)
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_ends = np.asarray([goal['position'] for goal in episode['goals']], dtype=np.float32)
    distances, previous, last_distance = [], None, None
    for position in positions:
        # Mirror Habitat-Lab 0.2.4 DistanceToGoal's update tolerance exactly.
        if previous is None or not np.allclose(previous, position, atol=1e-4):
            path.requested_start = position
            finder.find_path(path)
            last_distance = float(path.geodesic_distance)
            previous = tuple(position)
        distances.append(last_distance)
    if not np.isfinite(distances).all() or not np.isfinite(positions).all():
        raise ValueError('Nonfinite recomputed geodesic distance or trajectory')
    distance = 0.0
    for before, after in zip(positions, positions[1:]):
        # Habitat measures float32 state deltas before accumulating in float64.
        distance += np.linalg.norm(after - before, ord=2)
    stopped = bool(row['actions'] and row['actions'][-1] == 0)
    success = float(stopped and distances[-1] < 3.0)
    metrics = {'distance_to_goal': distances[-1], 'success': success,
               'spl': float(success * distances[0] / max(distances[0], distance)),
               'oracle_navigation_error': min(distances),
               'oracle_success': float(min(distances) < 3.0)}
    errors = {key: abs(metrics[key] - row['metrics'][key]) for key in metrics}
    start_ok = bool(np.array_equal(positions[0], np.asarray(episode['start_position'], dtype=np.float32)))
    expected_q = np.asarray([episode['start_rotation'][3]] + episode['start_rotation'][:3])
    actual_q = np.asarray(row['trajectory'][0]['rotation_wxyz'])
    rotation_error = float(min(np.linalg.norm(expected_q - actual_q), np.linalg.norm(expected_q + actual_q)))
    float64_positions = positions.astype(np.float64)
    independent_path = float(sum(np.linalg.norm(b - a) for a, b in zip(float64_positions, float64_positions[1:])))
    path_error = abs(independent_path - row['path_length'])
    return {'passed': max(errors.values()) <= 1e-5 and start_ok and rotation_error <= 1e-6 and path_error <= 1e-8,
            'metrics': metrics, 'metric_absolute_errors': errors,
            'initial_geodesic_distance_m': distances[0], 'geodesic_distance_by_step_m': distances,
            'habitat_spl_path_length_m': float(distance), 'record_path_length_absolute_error_m': path_error,
            'official_start_unchanged': start_ok, 'start_rotation_quaternion_error': rotation_error,
            'stop_executed': stopped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--verify-videos', action='store_true', help='Decode all videos present in this run')
    parser.add_argument('--video-selection', type=Path,
                        help='Decode only videos listed by analyze_benchmark.py demo_selection.json')
    args = parser.parse_args()
    runtime, run, output = [path.expanduser().resolve() for path in
                            (args.runtime_root, args.run_dir, args.output_dir)]
    if not output.is_relative_to(runtime):
        parser.error('--output-dir must be inside --runtime-root')
    if args.verify_videos and args.video_selection:
        parser.error('Select --verify-videos or --video-selection')
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {'status': 'started', 'scope': 'Independent CPU metric/trace audit; existing video decode only',
              'run_dir': str(run), 'navmesh_recomputed': False,
              'metric_tolerance': 1e-5, 'episodes': [], 'scenes': []}
    try:
        import habitat_sim
        manifest, rows = verified_rows(run)
        metadata = json.loads((run / 'run_metadata.json').read_text())
        report['protocol'] = {'max_episode_steps': 500, 'distance_to': 'POINT',
                              'success_distance_m': 3.0, 'success_comparison': 'strictly less than; STOP required'}
        for rank in {row['rank'] for row in rows}:
            rank_runtime = json.loads((run / f'rank_{rank}_runtime.json').read_text())
            config = rank_runtime['resolved_config']['habitat']
            measures = config['task']['measurements']
            if (config['environment']['max_episode_steps'] != 500 or
                    measures['success']['success_distance'] != 3.0 or
                    measures['distance_to_goal']['distance_to'] != 'POINT'):
                raise ValueError('Resolved scoring protocol differs from the locked 500-step POINT/3-m protocol')
        annotation = runtime / 'data/datasets/r2r/val_unseen/val_unseen.json.gz'
        report['annotation_sha256'] = sha256(annotation)
        if report['annotation_sha256'] != manifest['annotation_sha256']:
            raise ValueError('Annotation hash differs from completed-run manifest')
        with gzip.open(annotation, 'rt') as stream:
            episodes = {episode_key(ep): ep for ep in json.load(stream)['episodes']}
        traces = defaultdict(list)
        known_keys = {row['episode_key'] for row in rows}
        for trace in sorted(run.glob('trace_rank_*.jsonl')):
            with trace.open() as stream:
                for line in stream:
                    item = json.loads(line)
                    if item.get('episode_key') not in known_keys:
                        raise ValueError('Trace contains an episode outside the audited manifest')
                    traces[item['episode_key']].append(item)
        expected_videos = [row for row in rows if row.get('save_video')]
        available_videos = [row for row in rows if row.get('video_path') and Path(row['video_path']).is_file()]
        missing_videos = [row['episode_key'] for row in expected_videos
                          if not row.get('video_path') or not Path(row['video_path']).is_file()]
        report['video_coverage'] = {'requested_verification': bool(args.verify_videos or args.video_selection),
                                    'expected_record_count': len(expected_videos),
                                    'available_record_count': len(available_videos),
                                    'missing_expected_episode_keys': missing_videos}
        if (args.verify_videos or args.video_selection) and missing_videos:
            raise ValueError('A run saved with video enabled has missing expected video files')
        selected = set()
        if args.video_selection:
            selection = json.loads(args.video_selection.read_text())
            known = {row['episode_key']: row for row in rows}
            for item in selection['videos']:
                row = known[item['episode_key']]
                if Path(item['video_path']).resolve() != Path(row['video_path']).resolve():
                    raise ValueError('Selected video does not match its completed episode')
                selected.add(item['episode_key'])
        if args.verify_videos:
            selected = {row['episode_key'] for row in rows if row.get('video_path')}
        report['video_coverage']['selected_record_count'] = len(selected)
        scenes = defaultdict(list)
        for row in rows:
            scenes[str(relative_scene(row['scene_id']))].append(row)
        for scene, scene_rows in scenes.items():
            navmesh = runtime / 'data/scene_datasets' / Path(scene).with_suffix('.navmesh')
            navmesh_hash = sha256(navmesh)
            fixed_meshes = [item for item in metadata['identity']['scene_files']
                            if Path(item['path']).suffix == '.navmesh' and
                            str(relative_scene(Path(item['path']).with_suffix('.glb'))) == scene]
            if len(fixed_meshes) != 1 or fixed_meshes[0].get('sha256') != navmesh_hash:
                raise ValueError('Original navmesh SHA256 differs from the evaluated run identity')
            finder = habitat_sim.PathFinder()
            if not finder.load_nav_mesh(str(navmesh)) or not finder.is_loaded:
                raise ValueError('Original navmesh failed to load: ' + str(navmesh))
            report['scenes'].append({'scene_id': scene, 'navmesh_sha256': navmesh_hash,
                                     'navmesh_matches_run_identity': True})
            for row in scene_rows:
                result = {'episode_key': row['episode_key'], 'episode_id': row['episode_id'],
                          'scene_id': scene, 'recorded_metrics': row['metrics'],
                          'termination_reason': row['termination_reason'], 'steps': row['steps']}
                result['metrics_check'] = recompute(row, episodes[row['episode_key']], finder)
                result['trace_check'] = check_trace_attempts(row, traces[row['episode_key']])
                result['passed'] = result['metrics_check']['passed'] and result['trace_check']['passed']
                if row['episode_key'] in selected:
                    from export_demo import verify_video
                    video = Path(row['video_path']).resolve()
                    if not video.is_relative_to(run):
                        raise ValueError('Recorded video lies outside the audited run')
                    info = verify_video(video, output / 'videos' / video.stem)
                    info['expected_frames'] = row['steps'] + 1
                    info['frame_count_matches_actions'] = int(info['streams'][0]['nb_read_frames']) == row['steps'] + 1
                    info['video_sha256'] = sha256(video)
                    info['visual_review_status'] = 'Extracted first/middle/last frames; human or image-tool review still required'
                    result['video_check'] = info
                    result['passed'] = result['passed'] and info['frame_count_matches_actions']
                report['episodes'].append(result)
        report.update(status='passed' if all(item['passed'] for item in report['episodes']) else 'failed',
                      checked_episodes=len(rows), checked_videos=len(selected),
                      elapsed_seconds=time.perf_counter() - started)
        dump(output / 'report.json', report)
        print(json.dumps({key: value for key, value in report.items() if key not in ('episodes', 'scenes')}, indent=2))
        return int(report['status'] != 'passed')
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc),
                      elapsed_seconds=time.perf_counter() - started)
        dump(output / 'report.json', report)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
