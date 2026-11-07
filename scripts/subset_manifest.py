#!/usr/bin/env python3
"""Subset of a run manifest: the episodes an intervention can change (SV2 record, extensions 4 and 5), or one
part of a manifest, so that a long run can be split into shorter jobs (extension 7).

Up to its first intervention a gated run takes the baseline's actions (checked in every run so far), so
an episode the intervention never touches has the baseline's outcome and need not run again. Selectors
(their union is kept, in the manifest's order):

  --rejected-by FILE   episodes whose executed stop the probe gate rejects: score below the house's tau
                       in probe_stop_scores.json (the gate's scores reproduce these to 4e-7)
  --stuck-in RUN       episodes in which RUN (the baseline) made K forward moves in a row that did not
                       move the agent (--stuck-k, default 4), the trigger of the collision recovery
  --unfinished-in RUN  episodes that no given run (repeat the option) completed, to run the rest of an
                       interrupted run; with --except-error PREFIX not those that a given run ended with a
                       technical error whose message starts with PREFIX (DL record: they count as failures)

--part I/K keeps the I-th of K contiguous parts (sizes differ by at most one) of the selection, or of the
whole manifest when no selector is given.

Usage: subset_manifest.py --manifest FILE [--rejected-by FILE] [--stuck-in RUN [--stuck-k 4]]
                          [--unfinished-in RUN ... [--except-error PREFIX]] [--part I/K] --output FILE
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
from eval_support import episode_key  # noqa: E402
import collision_recovery  # noqa: E402


def rejected(path):
    return {r['episode_key'] for r in json.loads(Path(path).read_text())['rows'] if r['probe'] < r['tau']}


def longest_blocked_run(actions, trajectory):
    """Most forward moves in a row (turns in between allowed) that left the agent in place, by the rule of
    the collision recovery (collision_recovery.py)."""
    recovery = collision_recovery.CollisionRecovery('escape')
    longest = 0
    for i, action in enumerate(actions):
        recovery.moved(action, trajectory[i]['position'], trajectory[i + 1]['position'])
        longest = max(longest, recovery.run)
    return longest


def stuck(run, k):
    found = set()
    for path in sorted(Path(run).glob('rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            if row.get('status') == 'completed' and longest_blocked_run(row['actions'], row['trajectory']) >= k:
                found.add(row['episode_key'])
    return found


def finished(runs, except_error=None):
    """Episodes that one of the runs completed or ended with a technical error of the except_error prefix."""
    found = set()
    for run in runs:
        for path in sorted(Path(run).glob('rank_*.jsonl')):
            for line in path.open():
                row = json.loads(line)
                if row.get('status') == 'completed' or (
                        except_error and row.get('status') == 'technical_error'
                        and str(row.get('error_message', '')).startswith(except_error)):
                    found.add(row['episode_key'])
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--rejected-by', type=Path)
    parser.add_argument('--stuck-in', type=Path)
    parser.add_argument('--stuck-k', type=int, default=4)
    parser.add_argument('--unfinished-in', type=Path, action='append')
    parser.add_argument('--except-error', metavar='PREFIX')
    parser.add_argument('--part', help='I/K: the I-th of K contiguous parts of the selection')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    if not (args.rejected_by or args.stuck_in or args.unfinished_in or args.part):
        parser.error('pass --rejected-by, --stuck-in, --unfinished-in and/or --part')
    if args.except_error and not args.unfinished_in:
        parser.error('--except-error needs --unfinished-in')
    if args.part:
        try:
            index, count = (int(v) for v in args.part.split('/'))
        except ValueError:
            parser.error('--part must be I/K')
        if not 1 <= index <= count:
            parser.error('--part needs 1 <= I <= K')
    manifest = json.loads(args.manifest.read_text())
    keep, notes = set(), []
    if args.rejected_by:
        keep |= rejected(args.rejected_by)
        notes.append(f'stop rejected by the probe gate ({args.rejected_by.name})')
    if args.stuck_in:
        keep |= stuck(args.stuck_in, args.stuck_k)
        notes.append(f'{args.stuck_k} blocked forward moves in a row in {args.stuck_in.name}')
    if args.unfinished_in:
        done = finished(args.unfinished_in, args.except_error)
        keep |= {episode_key(e, manifest['dataset'], manifest['split']) for e in manifest['episodes']} - done
        notes.append(f"not completed in {', '.join(r.name for r in args.unfinished_in)}"
                     + (f' nor ended there by {args.except_error}' if args.except_error else ''))
    rows = manifest['episodes']
    if notes:
        rows = [e for e in rows if episode_key(e, manifest['dataset'], manifest['split']) in keep]
    if args.part:
        bounds = [round(len(rows) * j / count) for j in range(count + 1)]
        rows = rows[bounds[index - 1]:bounds[index]]
    if not rows:
        parser.error('no episode selected')
    selection = manifest['selection'] + (f"; subset: {' or '.join(notes)}" if notes else '')
    if args.part:
        selection += f'; part {index} of {count}'
    subset = dict(manifest, episodes=rows, expected_episodes=len(rows),
                  scene_counts=dict(sorted(collections.Counter(e['scene_id'] for e in rows).items())),
                  selection=selection)
    args.output.write_text(json.dumps(subset, indent=1) + '\n')
    print(f"{len(rows)} of {len(manifest['episodes'])} episodes -> {args.output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
