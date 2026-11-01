#!/usr/bin/env python3
"""Training folders of DL-T: the DAgger parts repeated so that DAgger data make up about half of the segments.

Upstream's VLNActionDataset makes one training segment of every started 32-action window of a trajectory and
reads a folder once per listing. This counts the segments of the expert (DL-E) and the kept DAgger (DL-D)
trajectories, lists the DAgger part folders r = min(8, max(1, expert / dagger rounded, halves up)) times and the expert part
folders once, prints the comma-separated list and writes the counts to --summary. Every part must have its
annotations.json, so that training starts only after all parts have finished. With several --dagger folders (the
rounds of the DL2 record, each with --dagger-parts parts), the rule applies to their union.
"""
import argparse
import json
import sys
from pathlib import Path

MAX_REPEAT = 8


def segments(actions_len, num_frames=32):
    """Training segments of one trajectory with actions_len entries in 'actions', as VLNActionDataset counts them."""
    if actions_len < 4:
        return 0
    return actions_len // num_frames + (0 if actions_len % num_frames == 0 else 1)


def repeat(expert, dagger):
    """How often the DAgger folders are listed: about as many DAgger segments as expert ones, at most MAX_REPEAT."""
    if dagger == 0:
        return 0
    return min(MAX_REPEAT, max(1, int(expert / dagger + 0.5)))  # halves round up


def count(folders):
    total = trajectories = 0
    for folder in folders:
        rows = json.loads((folder / 'annotations.json').read_text())
        trajectories += len(rows)
        total += sum(segments(len(r['actions'])) for r in rows)
    return trajectories, total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--expert', required=True, type=Path)
    parser.add_argument('--dagger', required=True, type=Path, action='append', help='repeat for several rounds')
    parser.add_argument('--expert-parts', required=True, type=int)
    parser.add_argument('--dagger-parts', required=True, type=int, help='parts of each --dagger folder')
    parser.add_argument('--summary', required=True, type=Path)
    args = parser.parse_args(argv)
    sources = {}
    for name, roots, parts in (('expert', [args.expert], args.expert_parts), ('dagger', args.dagger, args.dagger_parts)):
        listed = []
        for root in roots:
            folders = sorted(root.glob('part_*'))
            missing = [f.name for f in folders if not (f / 'annotations.json').exists()]
            if len(folders) != parts or missing:
                sys.exit(f'{root}: {len(folders)} of {parts} parts, without annotations.json: {missing}')
            listed += folders
        sources[name] = (listed, *count(listed))
    expert, dagger = sources['expert'][2], sources['dagger'][2]
    r = repeat(expert, dagger)
    listing = [str(f) for _ in range(r) for f in sources['dagger'][0]] + [str(f) for f in sources['expert'][0]]
    summary = {'expert_trajectories': sources['expert'][1], 'expert_segments': expert,
               'dagger_trajectories': sources['dagger'][1], 'dagger_segments': dagger, 'dagger_repeat': r,
               'training_segments': expert + r * dagger}
    args.summary.write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary), file=sys.stderr)
    print(','.join(listing))


if __name__ == '__main__':
    main()
