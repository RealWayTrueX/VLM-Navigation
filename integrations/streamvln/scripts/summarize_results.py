#!/usr/bin/env python3
"""Merge per-rank records by episode identity; never average GPU percentages."""
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict
from eval_support import atomic_json, load_manifest, read_records, valid_completed
import memory_probe
import prompt_arms


def metric_summary(rows):
    count = len(rows)
    return {
        'completed': count,
        'successes': sum(row['metrics']['success'] for row in rows),
        'sr': sum(row['metrics']['success'] for row in rows) / count if count else None,
        'failure_rate': sum(1 - row['metrics']['success'] for row in rows) / count if count else None,
        'spl': sum(row['metrics']['spl'] for row in rows) / count if count else None,
        'oracle_success': sum(row['metrics']['oracle_success'] for row in rows) / count if count else None,
        'distance_to_goal': sum(row['metrics']['distance_to_goal'] for row in rows) / count if count else None,
    }


def summarize(run_dir):
    run = Path(run_dir)
    metadata = json.loads((run / 'run_metadata.json').read_text())
    manifest, keys = load_manifest(run / 'manifest.json')
    signature = metadata['config_fingerprint']
    rows, problems = read_records(run, signature, keys)
    by_key = defaultdict(list)
    for row in rows:
        by_key[row['episode_key']].append(row)
    completed, errors, incomplete, duplicates, conflicts = [], [], [], [], []
    for key in keys:
        records = by_key.get(key, [])
        done = [row for row in records if valid_completed(row, signature)]
        if done:
            # Deterministic: retain the first valid completion. Conflicting reruns
            # are explicitly reported, never select whichever result is better.
            completed.append(done[0])
            if len(done) > 1:
                duplicates.append({'episode_key': key, 'completed_records': len(done)})
                baseline = (done[0]['metrics'], done[0]['actions'], done[0]['trajectory'], done[0]['seed'])
                if any((r['metrics'], r['actions'], r['trajectory'], r['seed']) != baseline for r in done[1:]):
                    conflicts.append(key)
        else:
            failed = [row for row in records if row['status'] == 'technical_error']
            if failed:
                errors.append(failed[-1])
            elif records:
                incomplete.append(key)
    scenes = defaultdict(list)
    for row in completed:
        scenes[row['scene_id']].append(row)
    expected, attempted = len(keys), len(by_key)
    summary = {
        'run_id': metadata['run_id'], 'config_fingerprint': signature,
        'dataset': manifest['dataset'], 'split': manifest['split'],
        'expected': expected, 'attempted': attempted, 'completed': len(completed),
        'technical_error': len(errors), 'technical_error_attempts': sum(r['status'] == 'technical_error' for r in rows),
        'missing': expected - attempted, 'incomplete': len(incomplete),
        'unique_count': attempted, 'coverage': len(completed) / expected,
        'coverage_definition': 'valid unique completed / expected; missing = never attempted',
        'metric_scope': 'full_manifest' if len(completed) == expected else 'partial_completed_only',
        'metrics': metric_summary(completed), 'per_scene': {s: metric_summary(rs) for s, rs in sorted(scenes.items())},
        'author_reference': {'sr': 0.564, 'spl': 0.502, 'comparison': 'reference only; subset is not full benchmark'},
        'duplicate_completed': duplicates, 'conflicting_completed': conflicts,
        'record_problems': problems, 'error_types': dict(Counter(r['error_type'] for r in errors)),
        'missing_episode_keys': [key for key in keys if key not in by_key],
        'incomplete_episode_keys': incomplete,
        'technical_error_episode_keys': [r['episode_key'] for r in errors],
        'navigation_observations': {
            'never_entered_success_region': sum(not r['metrics']['oracle_success'] for r in completed if not r['metrics']['success']),
            'entered_region_but_not_successful': sum(bool(r['metrics']['oracle_success']) for r in completed if not r['metrics']['success']),
            'stop_unsuccessful': sum(r['termination_reason'] in ('stop', 'invalid_output_stop') for r in completed if not r['metrics']['success']),
            'step_limit': sum(r['termination_reason'] == 'max_episode_steps' for r in completed),
            'causal_interpretation': 'observational, overlapping categories; stuck/looping causes require trace review',
        },
        'ready_for_full_claim': len(completed) == expected and not conflicts and not errors and not incomplete and not problems,
    }
    summary['full_val_unseen_complete'] = summary['ready_for_full_claim'] and expected == 1839
    # Runs created before the memory probe carry no memory_mode: upstream uniform.
    memory_mode = metadata.get('identity', {}).get('parameters', {}).get('memory_mode', memory_probe.DEFAULT_MODE)
    spec = memory_probe.mode_spec(memory_mode)
    summary['memory_probe'] = {'mode': memory_mode, 'protocol': spec['protocol'],
                               'diagnostic_intervention': memory_probe.is_diagnostic(memory_mode),
                               'uses_reference_path': spec['uses_reference_path'],
                               'description': spec['description']}
    if memory_probe.is_diagnostic(memory_mode):
        summary['author_reference']['comparison'] = ('not comparable: diagnostic memory intervention; '
                                                     'compare paired with the uniform baseline run instead')
    prompt_arm = metadata.get('identity', {}).get('parameters', {}).get('prompt_arm', prompt_arms.DEFAULT_ARM)
    summary['prompt_arm'] = prompt_arms.arm_spec(prompt_arm)
    if prompt_arm != prompt_arms.DEFAULT_ARM:
        summary['author_reference']['comparison'] = ('not comparable: text arm (ADR 0002); '
                                                     'compare paired with the uniform baseline run instead')
    summary['rank_process_error_reports'] = [json.loads(path.read_text()) for path in sorted(run.glob('rank_*_error.json'))]
    atomic_json(run / 'summary.json', summary)
    with (run / 'episodes.jsonl').open('w') as stream:
        for row in completed:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    fields = ['episode_key', 'scene_id', 'episode_id', 'instruction_id', 'seed', 'steps', 'termination_reason',
              'success', 'spl', 'oracle_success', 'distance_to_goal', 'elapsed_seconds', 'inference_seconds', 'peak_gpu_allocated_bytes', 'video_path']
    with (run / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in completed:
            writer.writerow(dict(row, **row['metrics']))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    summary = summarize(args.run_dir)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('missing_episode_keys', 'incomplete_episode_keys', 'technical_error_episode_keys', 'per_scene')}, indent=2))
    return 3 if args.require_complete and not summary['ready_for_full_claim'] else 0


if __name__ == '__main__':
    sys.exit(main())
