#!/usr/bin/env python3
"""Online probe-gate runs against the baseline (SV2 record, extension 4).

Pairs the episodes of one or more runs with stop gate mode 'probe' (each a part of the split) with the
baseline run over all of the baseline's episodes (episodes not in a run keep the baseline's outcome),
checks that the actions before the first rejection equal the baseline's, and counts what the gate did:
rejections of wrong and of correct stops (by the true distance recorded for analysis only), the outcome
after a rejection, and stops made by the probe while STOP was masked.

Usage: analyze_probe_gate.py --baseline-run DIR --run DIR [--run DIR ...] --output FILE
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_memory_probe import mcnemar_exact, paired_delta  # noqa: E402

GOAL_RADIUS_M = 3.0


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
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path, action='append')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    base = completed(args.baseline_run)
    rows = {}
    for run in args.run:
        rows.update(completed(run))
    pairs, mismatches = [], 0
    counts = dict(rejections=0, rejected_wrong=0, rejected_correct=0, rejected_wrong_then_success=0,
                  rejected_correct_then_failure=0, probe_stops=0, probe_stops_inside=0)
    for key, b in sorted(base.items()):
        row = rows.get(key)
        success, spl = float(b['metrics']['success']), float(b['metrics']['spl'])
        if row is not None:
            gate = row.get('stop_gate') or {}
            events = gate.get('events') or []
            reject = next((e for e in events if e.get('decision') == 'reject'), None)
            prefix = len(b['actions']) if reject is None else reject['step']
            mismatches += row['actions'][:prefix] != b['actions'][:prefix]
            success, spl = float(row['metrics']['success']), float(row['metrics']['spl'])
            if reject is not None:
                counts['rejections'] += 1
                wrong = reject['goal_distance_m'] >= GOAL_RADIUS_M
                counts['rejected_wrong' if wrong else 'rejected_correct'] += 1
                counts['rejected_wrong_then_success'] += wrong and success > 0
                counts['rejected_correct_then_failure'] += (not wrong) and success == 0
            for e in events:
                if e.get('decision') == 'probe_stop':
                    counts['probe_stops'] += 1
                    counts['probe_stops_inside'] += e.get('goal_distance_m', 99.0) < GOAL_RADIUS_M
        pairs.append({'episode_key': key, 'scene': json.loads(key)[2], 'success_baseline': float(b['metrics']['success']),
                      'success_probe': success, 'spl_baseline': float(b['metrics']['spl']), 'spl_probe': spl})
    rng = random.Random(20261028)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    d = paired_delta(pairs, 'success', 2000, rng)
    c = paired_delta(pairs, 'success', 2000, rng, by_scene=True)
    s = paired_delta(pairs, 'spl', 2000, rng)
    report = {'baseline_run': args.baseline_run.name, 'runs': [r.name for r in args.run], 'episodes': len(pairs),
              'episodes_in_runs': len(rows), 'prefix_mismatches': mismatches,
              'sr_baseline': sum(p['success_baseline'] for p in pairs) / len(pairs),
              'sr_probe': sum(p['success_probe'] for p in pairs) / len(pairs), 'delta_sr': d,
              'delta_sr_scene_clusters': c, 'delta_spl': s, 'gained': gained, 'lost': lost,
              'mcnemar_exact_p': mcnemar_exact(gained, lost), 'gate': counts}
    args.output.write_text(json.dumps(report, indent=1) + '\n')
    print(f"episodes {len(pairs)} (in runs {len(rows)}), prefix mismatches {mismatches}; SR {100 * report['sr_baseline']:.2f} -> "
          f"{100 * report['sr_probe']:.2f}, dSR {100 * d['delta']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] "
          f"scene CI [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] +{gained}/-{lost} p={report['mcnemar_exact_p']:.2g} "
          f"dSPL {100 * s['delta']:+.2f}; gate {counts}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
