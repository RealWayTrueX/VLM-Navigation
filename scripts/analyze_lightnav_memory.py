#!/usr/bin/env python3
"""The memory ladder of the second navigator (CVPR memory study): LightNav-0 runs under the memory conditions of
integrations/lightnav/memory_conditions.py, each paired by episode with the baseline condition (``nocache``).

Reads LightNav-0's raw results (<run>/shard_*/results.jsonl) and scores them as this project does: an episode that
reaches the step limit is a failure, although LightNav-0's own evaluation forces STOP there and counts it a success
within 3 m (that reading is kept as ``forced_stop_sr``). Per condition: SR, SPL, OSR, the paired difference in SR
with 95% bootstrap intervals over episodes and over houses (2,000 resamples), the exact McNemar test, and the stop
endpoints of the StreamVLN study. Refuses unless every run holds the same complete set of episodes exactly once.
The output holds aggregates only (no episode keys or instructions).

Usage: analyze_lightnav_memory.py --baseline nocache=RUN --run removed=RUN [--run MODE=RUN ...]
                                  [--reference standard=RUN] --expected-episodes 1839 --output FILE
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt_lightnav_results import episode_key  # noqa: E402
from analyze_memory_probe import mcnemar_exact, paired_delta  # noqa: E402

STEP_LIMIT = 500


def load(run):
    """Episode key -> scored row of one run; refuses duplicates."""
    rows = {}
    files = sorted(Path(run).glob('shard_*/results.jsonl'))
    if not files:
        sys.exit(f'{run}: no shard_*/results.jsonl')
    for path in files:
        for line in path.read_text(encoding='utf-8').splitlines():
            raw = json.loads(line)
            key = episode_key(raw)
            if key in rows:
                sys.exit(f'{run}: episode {key} appears twice')
            forced = bool(raw.get('forced_stop')) or int(raw['steps']) >= STEP_LIMIT
            lenient = float(raw['success'])
            rows[key] = {'scene': json.loads(key)[2], 'forced': forced, 'success': 0.0 if forced else lenient,
                         'lenient_success': lenient, 'spl': 0.0 if forced else float(raw['spl']),
                         'oracle_success': float(bool(raw['oracle_success'])), 'distance': float(raw['final_distance']),
                         'steps': int(raw['steps'])}
    return rows


def endpoints(rows):
    n = len(rows)
    stoppers = [r for r in rows if not r['forced']]
    return {'episodes': n, 'sr': sum(r['success'] for r in rows) / n, 'spl': sum(r['spl'] for r in rows) / n,
            'osr': sum(r['oracle_success'] for r in rows) / n, 'ne_m': sum(r['distance'] for r in rows) / n,
            'never_stop': 1 - len(stoppers) / n, 'limit_hits': n - len(stoppers),
            'sr_among_stoppers': sum(r['success'] for r in stoppers) / len(stoppers) if stoppers else None,
            'forced_stop_sr': sum(r['lenient_success'] for r in rows) / n, 'stops': len(stoppers),
            'wrong_stop_near_goal': sum(1 for r in stoppers if not r['success'] and r['oracle_success']),
            'near_goal_no_stop': sum(1 for r in rows if r['forced'] and r['oracle_success']),
            'median_steps': statistics.median(r['steps'] for r in rows)}


def compare(base, rows, keys, seed):
    pairs = [{'scene': base[k]['scene'], 'success_baseline': base[k]['success'], 'success_probe': rows[k]['success'],
              'spl_baseline': base[k]['spl'], 'spl_probe': rows[k]['spl']} for k in keys]
    rng = random.Random(seed)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    return {'delta_sr': paired_delta(pairs, 'success', 2000, rng), 'delta_sr_houses': paired_delta(pairs, 'success', 2000, rng, by_scene=True),
            'delta_spl': paired_delta(pairs, 'spl', 2000, rng), 'gained': gained, 'lost': lost,
            'mcnemar_exact_p': mcnemar_exact(gained, lost),
            'identical_outcome': sum(base[k]['success'] == rows[k]['success'] and base[k]['steps'] == rows[k]['steps'] for k in keys) / len(keys)}


def named(items):
    out = []
    for item in items:
        mode, sep, run = item.partition('=')
        if not sep or not mode or not run:
            sys.exit(f'expected MODE=RUN, got {item!r}')
        out.append((mode, Path(run)))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline', required=True, help='MODE=RUN the others are paired with (nocache)')
    parser.add_argument('--run', action='append', default=[], help='MODE=RUN of one condition; repeat')
    parser.add_argument('--reference', action='append', default=[], help='MODE=RUN compared with the baseline only as a check (standard)')
    parser.add_argument('--expected-episodes', type=int, required=True)
    parser.add_argument('--seed', type=int, default=20261010)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    (base_mode, base_run), = named([args.baseline])
    base = load(base_run)
    keys = sorted(base)
    if len(keys) != args.expected_episodes:
        sys.exit(f'{base_mode}: {len(keys)} episodes, expected {args.expected_episodes}')
    report = {'step_limit': STEP_LIMIT, 'scoring': 'step limit counts as failure', 'resamples': 2000, 'seed': args.seed,
              'baseline': dict(endpoints([base[k] for k in keys]), mode=base_mode), 'conditions': [], 'references': []}
    for section, items in (('conditions', args.run), ('references', args.reference)):
        for mode, run in named(items):
            rows = load(run)
            if set(rows) != set(keys):
                sys.exit(f'{mode}: {len(set(keys) - set(rows))} episodes missing, {len(set(rows) - set(keys))} extra')
            report[section].append(dict(endpoints([rows[k] for k in keys]), mode=mode, **compare(base, rows, keys, args.seed)))
    args.output.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    pct = lambda x: '' if x is None else f'{100 * x:.2f}'
    ci = lambda d: f"{100 * d['delta']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]"
    print('| Condition | SR | SPL | dSR [CI episodes] | CI houses | +/- | p | never stop | SR (stop) | forced SR | wrong stop near | near, no stop | median steps |')
    print('|' + ' --- |' * 13)
    b = report['baseline']
    print(f"| {base_mode} | {pct(b['sr'])} | {pct(b['spl'])} | | | | | {pct(b['never_stop'])} | {pct(b['sr_among_stoppers'])} | "
          f"{pct(b['forced_stop_sr'])} | {b['wrong_stop_near_goal']} | {b['near_goal_no_stop']} | {b['median_steps']} |")
    for r in report['conditions'] + report['references']:
        h = r['delta_sr_houses']['ci95']
        print(f"| {r['mode']} | {pct(r['sr'])} | {pct(r['spl'])} | {ci(r['delta_sr'])} | [{100 * h[0]:+.2f}, {100 * h[1]:+.2f}] | "
              f"{r['gained']}/{r['lost']} | {r['mcnemar_exact_p']:.1e} | {pct(r['never_stop'])} | {pct(r['sr_among_stoppers'])} | "
              f"{pct(r['forced_stop_sr'])} | {r['wrong_stop_near_goal']} | {r['near_goal_no_stop']} | {r['median_steps']} |")
    return 0


if __name__ == '__main__':
    sys.exit(main())
