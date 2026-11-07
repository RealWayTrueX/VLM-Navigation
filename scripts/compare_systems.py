#!/usr/bin/env python3
"""Two systems paired by episode (DL2 record): each system is a set of runs.

An episode's outcome in a system is its completed record in the system's runs, or, with --count-as-failure
PREFIX, a failure (success 0, SPL 0) if a run of the system ended it with a technical error whose message starts
with PREFIX (DL record: the fine-tuned navigator's malformed chunks). The pairs are the baseline run's completed
episodes, or those of the --within manifests. An episode that a system neither completed nor ended so, or that
it completed twice with different outcomes, makes the tool refuse: unlike analyze_probe_gate.py, no episode
falls back to the baseline's outcome. Same bootstrap (2,000 resamples, seed 20261028, over episodes and over
scene clusters) and exact McNemar test as analyze_probe_gate.py; differences are B minus A.

Usage: compare_systems.py --baseline-run DIR --a RUN [RUN ...] --b RUN [RUN ...] [--within MANIFEST ...]
                          [--count-as-failure PREFIX] --output FILE
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_memory_probe import mcnemar_exact, paired_delta  # noqa: E402
from analyze_probe_gate import completed, failed, manifest_keys  # noqa: E402


def outcomes(runs, keys, prefix):
    """(success, SPL) of every key in the system of these runs, the keys it lacks, and how many count as failures."""
    rows = {}
    for run in runs:
        for key, row in completed(run).items():
            if key in rows and rows[key]['metrics']['success'] != row['metrics']['success']:
                sys.exit(f'{key} completed twice with different outcomes')
            rows[key] = row
    failures = set().union(*(failed(run, prefix) for run in runs)) - set(rows) if prefix else set()
    found, missing = {}, []
    for key in keys:
        if key in rows:
            found[key] = (float(rows[key]['metrics']['success']), float(rows[key]['metrics']['spl']))
        elif key in failures:
            found[key] = (0.0, 0.0)
        else:
            missing.append(key)
    return found, missing, len(failures & set(keys))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path, help='the episodes to pair (M1)')
    parser.add_argument('--a', required=True, type=Path, nargs='+')
    parser.add_argument('--b', required=True, type=Path, nargs='+')
    parser.add_argument('--within', type=Path, action='append', help='pair only the episodes of these manifests')
    parser.add_argument('--count-as-failure', metavar='PREFIX')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    keys = set(completed(args.baseline_run))
    if args.within:
        keys &= set().union(*(manifest_keys(m) for m in args.within))
    keys = sorted(keys)
    a, missing_a, failures_a = outcomes(args.a, keys, args.count_as_failure)
    b, missing_b, failures_b = outcomes(args.b, keys, args.count_as_failure)
    if missing_a or missing_b:
        sys.exit(f'episodes without an outcome: {len(missing_a)} in A, {len(missing_b)} in B')
    pairs = [{'episode_key': k, 'scene': json.loads(k)[2], 'success_baseline': a[k][0], 'success_probe': b[k][0],
              'spl_baseline': a[k][1], 'spl_probe': b[k][1]} for k in keys]
    rng = random.Random(20261028)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    d = paired_delta(pairs, 'success', 2000, rng)
    c = paired_delta(pairs, 'success', 2000, rng, by_scene=True)
    s = paired_delta(pairs, 'spl', 2000, rng)
    n = len(pairs)
    report = {'a': [r.name for r in args.a], 'b': [r.name for r in args.b], 'within': [m.name for m in args.within or []],
              'episodes': n, 'counted_as_failure_a': failures_a, 'counted_as_failure_b': failures_b,
              'sr_a': sum(p['success_baseline'] for p in pairs) / n, 'sr_b': sum(p['success_probe'] for p in pairs) / n,
              'spl_a': sum(p['spl_baseline'] for p in pairs) / n, 'spl_b': sum(p['spl_probe'] for p in pairs) / n,
              'delta_sr_b_minus_a': d, 'delta_sr_scene_clusters': c, 'delta_spl': s, 'gained': gained, 'lost': lost,
              'mcnemar_exact_p': mcnemar_exact(gained, lost)}
    args.output.write_text(json.dumps(report, indent=1) + '\n')
    print(f"episodes {n} (failures counted: A {failures_a}, B {failures_b}); "
          f"SR {100 * report['sr_a']:.2f} -> {100 * report['sr_b']:.2f}, "
          f"dSR {100 * d['delta']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] "
          f"scene CI [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] +{gained}/-{lost} "
          f"p={report['mcnemar_exact_p']:.2g} dSPL {100 * s['delta']:+.2f} "
          f"[{100 * s['ci95'][0]:+.2f}, {100 * s['ci95'][1]:+.2f}]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
