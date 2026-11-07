#!/usr/bin/env python3
"""LightNav-0's results (LN-R record) as one run in this project's format, so that compare_systems.py can pair them by episode.

Reads <results>/shard_*/results.jsonl of LightNav-0's evaluation and writes <output>/rank_0.jsonl with the fields the
analysis reads. LightNav-0's evaluation forces STOP at step 500, so an episode that ends there within 3 m counts as a
success; in this project's evaluation it counts as a failure. --strict-step-limit writes those as failures too.

Usage: adapt_lightnav_results.py --results DIR --output DIR [--strict-step-limit] [--step-limit 500]
"""
import argparse
import json
from pathlib import Path


def episode_key(row, dataset='R2R_VLNCE_v1-3', split='val_unseen'):
    """The key of the project's records: the scene as mp3d/<house>/<house>.glb, the episode id as text."""
    house = Path(row['scene_id']).parent.name
    return json.dumps([dataset, split, f'mp3d/{house}/{house}.glb', str(row['habitat_episode_id']), None], separators=(',', ':'))


def adapt(row, strict=False, step_limit=500):
    forced = int(row['steps']) >= step_limit
    success = float(row['success'])
    spl = float(row['spl'])
    if strict and forced:
        success, spl = 0.0, 0.0
    return {'status': 'completed', 'episode_key': episode_key(row), 'steps': int(row['steps']), 'forced_stop': forced,
            'metrics': {'success': success, 'spl': spl, 'oracle_success': float(bool(row['oracle_success'])),
                        'distance_to_goal': float(row['final_distance'])}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--strict-step-limit', action='store_true', help='count episodes that reach the step limit as failures')
    parser.add_argument('--step-limit', type=int, default=500)
    args = parser.parse_args(argv)
    rows = {}
    for path in sorted(args.results.glob('shard_*/results.jsonl')):
        for line in path.read_text().splitlines():
            row = adapt(json.loads(line), args.strict_step_limit, args.step_limit)
            if row['episode_key'] in rows:
                raise SystemExit(f"{row['episode_key']} appears twice")
            rows[row['episode_key']] = row
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'rank_0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows.values()))
    n = len(rows)
    mean = lambda name: sum(r['metrics'][name] for r in rows.values()) / max(n, 1)
    forced = [r for r in rows.values() if r['forced_stop']]
    print(json.dumps({'episodes': n, 'SR': round(100 * mean('success'), 2), 'SPL': round(100 * mean('spl'), 2),
                      'OSR': round(100 * mean('oracle_success'), 2), 'NE': round(mean('distance_to_goal'), 2),
                      'step_limit_episodes': len(forced), 'of_them_success': int(sum(r['metrics']['success'] for r in forced))}))


if __name__ == '__main__':
    main()
