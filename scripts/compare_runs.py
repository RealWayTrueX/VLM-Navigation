#!/usr/bin/env python3
"""Check that runs reproduce a reference run episode by episode.

Engineering check only (launch layout, logging switches, hardware): runs that should
be equivalent must agree on every episode's actions, trajectory and metrics. Each run
must be complete and verified, and all runs must cover the same episodes.
"""
import argparse
import json
from pathlib import Path
import sys

from analyze_benchmark import read_verified_run


def first_divergence(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(reference_dir, other_dirs):
    _, reference, _ = read_verified_run(Path(reference_dir))
    by_key = {row['episode_key']: row for row in reference}
    report = {'reference': Path(reference_dir).name, 'episodes': len(reference), 'runs': []}
    for other_dir in other_dirs:
        _, rows, _ = read_verified_run(Path(other_dir))
        if {row['episode_key'] for row in rows} != set(by_key):
            raise ValueError(f'{Path(other_dir).name} covers different episodes than the reference')
        differing = []
        for row in rows:
            base = by_key[row['episode_key']]
            fields = [name for name in ('actions', 'trajectory', 'metrics') if row[name] != base[name]]
            if fields:
                differing.append({'episode_key': row['episode_key'], 'fields': fields,
                                  'first_action_divergence': first_divergence(base['actions'], row['actions'])})
        report['runs'].append({'run': Path(other_dir).name, 'identical_episodes': len(rows) - len(differing),
                               'differing': differing})
    report['all_identical'] = all(not run['differing'] for run in report['runs'])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference', type=Path)
    parser.add_argument('others', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, help='Write the JSON report here; never overwrites')
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    report = compare(args.reference, args.others)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + '\n')
    print(text)
    return 0 if report['all_identical'] else 1


if __name__ == '__main__':
    sys.exit(main())
