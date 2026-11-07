#!/usr/bin/env python3
"""Collect the paired G1 reports of one baseline into the rows of the memory-ladder tables.

Each input is a report.json written by analyze_memory_probe.py with one probe run, all
paired with the same baseline run. The output lists, per condition, the success measures,
the paired difference in SR with its two bootstrap intervals, the stop endpoints and the
stopping details, plus the baseline row; nothing is recomputed from episodes except the
counts that the reports keep per category.
"""
import argparse
import json
from pathlib import Path

LABELS = {'uniform': 'Standard', 'oracle': 'True-route pick', 'oracle_distinct': 'True-route pick (distinct)', 'shuffle': 'Shuffled', 'reverse': 'Reversed',
          'foreign': 'Other route', 'current': 'Current x8', 'black': 'Black x8', 'none': 'Removed'}
STOPS = ('success', 'stop_after_entering', 'stop_never_entered_near', 'stop_never_entered_far')


def side(summary, which):
    metrics, ends = summary['metrics'], summary['stop_endpoints'][which]
    counts = summary['category_counts'][which]
    return {'sr': metrics['success'][which], 'spl': metrics['spl'][which], 'osr': metrics['oracle_success'][which],
            'ne_m': metrics['distance'][which], 'never_stop': ends['limit_hit_rate'], 'limit_hits': ends['limit_hits'],
            'sr_among_stoppers': ends['sr_among_stoppers'], 'forced_stop_sr': ends['forced_stop_sr'],
            'stops': sum(counts.get(c, 0) for c in STOPS), 'wrong_stop_near_goal': counts.get('stop_after_entering', 0),
            'near_goal_no_stop': counts.get('limit_after_entering', 0), 'median_actions': ends['median_steps'],
            'seconds_per_episode': summary['resources']['elapsed_seconds'][which]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path, help='report.json files, one probe each, in table order')
    parser.add_argument('--label', action='append', default=[], help='override as mode=label, e.g. shuffle_s1=Shuffled (seed 1)')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    overrides = dict(item.split('=', 1) for item in args.label)
    rows, baseline = [], None
    for path in args.reports:
        report = json.loads(path.read_text(encoding='utf-8'))
        probe = report['probes'][0]
        summary = probe['summary']
        base = dict(side(summary, 'baseline'), run_id=report['baseline']['run_id'], episodes=summary['episodes'])
        if baseline is None:
            baseline = base
        elif base != baseline:
            raise SystemExit(f'{path}: baseline differs from the first report')
        success = summary['metrics']['success']
        flips = summary['success_flips']
        key = path.parent.name if path.name == 'report.json' else path.stem
        rows.append(dict(side(summary, 'probe'), source=key, run_id=probe['run_id'], mode=probe['mode'],
                         label=overrides.get(key, LABELS.get(probe['mode'], probe['mode'])),
                         uses_reference_path=probe['uses_reference_path'], delta_sr=success['paired']['delta'],
                         ci_episodes=success['paired']['ci95'], ci_houses=success['paired_scene_clusters']['ci95'],
                         gained=flips['gained'], lost=flips['lost'], mcnemar_p=flips['mcnemar_exact_p'],
                         prefix_mismatches=summary['determinism_check']['prefix_mismatches'],
                         technical_error_attempts=probe['technical_error_attempts']))
    baseline['label'] = LABELS['uniform']
    out = {'baseline': baseline, 'conditions': rows}
    args.output.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    pct = lambda x: f'{100 * x:.2f}'
    print('| Condition | SR | SPL | dSR | CI episodes | CI houses | +/- | p | never stop | SR (stop) | forced SR | stops | wrong stop near | near, no stop | median | s/ep |')
    print('|' + ' --- |' * 16)
    b = baseline
    print(f"| {b['label']} | {pct(b['sr'])} | {pct(b['spl'])} | | | | | | {pct(b['never_stop'])} | {pct(b['sr_among_stoppers'])} | "
          f"{pct(b['forced_stop_sr'])} | {b['stops']} | {b['wrong_stop_near_goal']} | {b['near_goal_no_stop']} | {b['median_actions']} | {b['seconds_per_episode']:.1f} |")
    for r in rows:
        ci = lambda c: f'[{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]'
        print(f"| {r['label']} | {pct(r['sr'])} | {pct(r['spl'])} | {100 * r['delta_sr']:+.2f} | {ci(r['ci_episodes'])} | {ci(r['ci_houses'])} | "
              f"{r['gained']}/{r['lost']} | {r['mcnemar_p']:.1e} | {pct(r['never_stop'])} | {pct(r['sr_among_stoppers'])} | {pct(r['forced_stop_sr'])} | "
              f"{r['stops']} | {r['wrong_stop_near_goal']} | {r['near_goal_no_stop']} | {r['median_actions']} | {r['seconds_per_episode']:.1f} |")


if __name__ == '__main__':
    main()
