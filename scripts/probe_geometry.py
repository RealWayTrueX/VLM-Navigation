#!/usr/bin/env python3
"""Geometry and determinism of the hidden-state probe runs (SV2 record, extension 3).

For every episode of the patch-v8 probe runs (each a third of val-unseen): checks that its actions equal
the baseline run's (M1), and records, at every decision call kept in its hidden-state file, the geodesic
distance from the decision pose to the goal and the path length from that pose to the executed stop.
Needs habitat_sim (navigator environment); the probe itself is fitted elsewhere (probe_lookback.py).

With --own-outcomes the probe runs' own outcomes label the stops instead of a baseline run's, for a navigator
other than M1's (DL record: the probe of the fine-tuned navigator).

Usage: probe_geometry.py {--baseline-run DIR | --own-outcomes} --probe-run DIR [--probe-run DIR ...] --data-root DIR
                         --output FILE
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'integrations/streamvln/scripts'))
import analyze_lookback as al  # noqa: E402


def completed(run):
    rows = {}
    for path in sorted(Path(run).glob('rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            if row.get('status') == 'completed':
                rows[row['episode_key']] = row
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', type=Path)
    parser.add_argument('--own-outcomes', action='store_true', help="label with the probe runs' own outcomes")
    parser.add_argument('--probe-run', required=True, type=Path, action='append')
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    if args.own_outcomes == (args.baseline_run is not None):
        parser.error('give either --baseline-run or --own-outcomes')
    rows, files = {}, {}
    for run in args.probe_run:
        for key, row in completed(run).items():
            rows[key] = row
        for path in sorted(Path(run).glob('hidden_rank_*/*.npz')):
            files[str(np.load(path)['episode_key'])] = str(path)
    base = rows if args.own_outcomes else completed(args.baseline_run)
    geometry = al.episode_geometry(list(rows.values()), args.data_root)
    episodes, mismatched, missing = [], [], []
    for key, row in sorted(rows.items()):
        if row['actions'] != base[key]['actions']:
            mismatched.append(key)
        if key not in files:
            missing.append(key)
            continue
        steps = [int(s) for s in np.load(files[key])['steps']]
        stopped = row['termination_reason'] != 'max_episode_steps'
        stop = len(row['actions']) - 1 if stopped else len(row['actions'])
        positions = [s['position'] for s in row['trajectory'][:stop + 1]]
        back = al.lookback.path_back(positions)
        distances = geometry[key]['distances']
        episodes.append({'episode_key': key, 'house': json.loads(key)[2], 'hidden_file': files[key],
                         'stopped': stopped, 'stop': stop, 'steps': steps,
                         'distance': [distances[s] for s in steps], 'path_back': [back[s] if s <= stop else None for s in steps],
                         'path_to_step': [back[0] - back[s] if s <= stop else None for s in steps],
                         'shortest': geometry[key]['shortest'], 'path_length': back[0],
                         'success_baseline': float(base[key]['metrics']['success']),
                         'spl_baseline': float(base[key]['metrics']['spl'])})
    report = {'probe_runs': [p.name for p in args.probe_run], 'episodes': len(rows),
              'outcome_labels': 'own' if args.own_outcomes else args.baseline_run.name,
              'with_hidden_states': len(episodes), 'missing_hidden_states': missing,
              'actions_differ_from_baseline': mismatched, 'rows': episodes}
    args.output.write_text(json.dumps(report) + '\n')
    print(f"episodes {len(rows)}, with hidden states {len(episodes)}, actions differing from the baseline {len(mismatched)}, "
          f"decision rows {sum(len(e['steps']) for e in episodes)} -> {args.output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
