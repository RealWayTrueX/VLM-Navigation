#!/usr/bin/env python3
"""Subset of a run manifest: the episodes an intervention can change (SV2 record, extensions 4 and 5).

Up to its first intervention a gated run takes the baseline's actions (checked in every run so far), so
an episode the intervention never touches has the baseline's outcome and need not run again. Selectors
(their union is kept, in the manifest's order):

  --rejected-by FILE   episodes whose executed stop the probe gate rejects: score below the house's tau
                       in probe_stop_scores.json (the gate's scores reproduce these to 4e-7)
  --stuck-in RUN       episodes in which RUN (the baseline) made K forward moves in a row that did not
                       move the agent (--stuck-k, default 4), the trigger of the collision recovery

Usage: subset_manifest.py --manifest FILE [--rejected-by FILE] [--stuck-in RUN [--stuck-k 4]] --output FILE
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
from eval_support import episode_key  # noqa: E402

BLOCKED_M = 1e-3  # a forward move shorter than this did not move the agent


def rejected(path):
    return {r['episode_key'] for r in json.loads(Path(path).read_text())['rows'] if r['probe'] < r['tau']}


def longest_blocked_run(actions, trajectory):
    """Most forward moves in a row (turns in between allowed) that left the position unchanged."""
    run = longest = 0
    for i, action in enumerate(actions):
        if action != 1:
            continue
        blocked = math.dist(trajectory[i]['position'], trajectory[i + 1]['position']) < BLOCKED_M
        run = run + 1 if blocked else 0
        longest = max(longest, run)
    return longest


def stuck(run, k):
    found = set()
    for path in sorted(Path(run).glob('rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            if row.get('status') == 'completed' and longest_blocked_run(row['actions'], row['trajectory']) >= k:
                found.add(row['episode_key'])
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--rejected-by', type=Path)
    parser.add_argument('--stuck-in', type=Path)
    parser.add_argument('--stuck-k', type=int, default=4)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    if not (args.rejected_by or args.stuck_in):
        parser.error('pass --rejected-by and/or --stuck-in')
    manifest = json.loads(args.manifest.read_text())
    keep, notes = set(), []
    if args.rejected_by:
        keep |= rejected(args.rejected_by)
        notes.append(f'stop rejected by the probe gate ({args.rejected_by.name})')
    if args.stuck_in:
        keep |= stuck(args.stuck_in, args.stuck_k)
        notes.append(f'{args.stuck_k} blocked forward moves in a row in {args.stuck_in.name}')
    rows = [e for e in manifest['episodes'] if episode_key(e, manifest['dataset'], manifest['split']) in keep]
    if not rows:
        parser.error('no episode selected')
    subset = dict(manifest, episodes=rows, expected_episodes=len(rows),
                  scene_counts=dict(sorted(collections.Counter(e['scene_id'] for e in rows).items())),
                  selection=f"{manifest['selection']}; subset: {' or '.join(notes)}")
    args.output.write_text(json.dumps(subset, indent=1) + '\n')
    print(f"{len(rows)} of {len(manifest['episodes'])} episodes -> {args.output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
