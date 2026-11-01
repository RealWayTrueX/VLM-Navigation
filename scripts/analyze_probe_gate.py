#!/usr/bin/env python3
"""Online probe-gate, collision-recovery and mirror-ensemble runs against the baseline (SV2 record, extensions 4,
5 and 7).

Pairs the episodes of one or more runs (each a part of the split, for example a third or the episodes an
intervention can change) with the baseline run over all of the baseline's episodes, or over the episodes
of the --within manifests; an episode not in a run keeps the baseline's outcome, except that with
--count-as-failure an episode whose run ended it with a technical error of that message prefix (and has no
completed record) counts as a failure (DL record: the fine-tuned navigator's malformed chunks). Checks that the actions
before the first intervention (a rejected stop, an escape or an executed mirrored reply) equal the
baseline's, and counts what the gate did (rejections of wrong and of correct stops by the true distance
recorded for analysis only, the outcome after a rejection, stops made by the probe while STOP was masked),
what the collision recovery did (episodes with an escape, their gains and losses, baseline step-limit
episodes that now end with a stop) and what the mirror ensemble did (decision calls, calls whose two
first actions differ, executed mirrored replies).

Usage: analyze_probe_gate.py --baseline-run DIR --run DIR [--run DIR ...] [--within MANIFEST ...]
         [--count-as-failure PREFIX] --output FILE
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
from analyze_memory_probe import mcnemar_exact, paired_delta  # noqa: E402
from eval_support import episode_key  # noqa: E402

GOAL_RADIUS_M = 3.0
STEP_LIMIT = 'max_episode_steps'


def completed(run):
    rows = {}
    for path in sorted(Path(run).glob('rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            if row.get('status') == 'completed':
                rows[row['episode_key']] = row
    return rows


def failed(run, prefix):
    """Episodes of the run with a technical error whose message starts with prefix."""
    keys = set()
    for path in sorted(Path(run).glob('rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            if row.get('status') == 'technical_error' and str(row.get('error_message', '')).startswith(prefix):
                keys.add(row['episode_key'])
    return keys


def manifest_keys(path):
    manifest = json.loads(Path(path).read_text())
    return {episode_key(e, manifest['dataset'], manifest['split']) for e in manifest['episodes']}


def first_intervention(row):
    """Step of the first rejected stop, escape or executed mirrored reply, or None."""
    steps = [e['step'] for e in ((row.get('stop_gate') or {}).get('events') or []) if e.get('decision') == 'reject']
    steps += [e['step'] for e in ((row.get('recovery') or {}).get('events') or [])]
    steps += [e['step'] for e in ((row.get('ensemble') or {}).get('events') or []) if e.get('decision') == 'mirrored']
    return min(steps, default=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path, action='append')
    parser.add_argument('--within', type=Path, action='append', help='pair only the episodes of these manifests')
    parser.add_argument('--count-as-failure', metavar='PREFIX',
                        help='an episode that a run ended with a technical error of this message prefix counts as a failure')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    base = completed(args.baseline_run)
    if args.within:
        keep = set().union(*(manifest_keys(m) for m in args.within))
        base = {k: v for k, v in base.items() if k in keep}
    rows = {}
    for run in args.run:
        rows.update(completed(run))
    failures = set()
    if args.count_as_failure:
        failures = (set().union(*(failed(run, args.count_as_failure) for run in args.run)) & set(base)) - set(rows)
    pairs, mismatches = [], 0
    counts = dict(rejections=0, rejected_wrong=0, rejected_correct=0, rejected_wrong_then_success=0,
                  rejected_correct_then_failure=0, probe_stops=0, probe_stops_inside=0)
    recovery = dict(episodes=0, escapes=0, gained=0, lost=0, baseline_step_limit=0, baseline_step_limit_now_stopped=0)
    ensemble = dict(calls=0, differing_first_actions=0, mirrored_chosen=0, episodes_with_mirrored=0)
    for key, b in sorted(base.items()):
        row = rows.get(key)
        success, spl = float(b['metrics']['success']), float(b['metrics']['spl'])
        if row is not None:
            events = (row.get('stop_gate') or {}).get('events') or []
            escapes = (row.get('recovery') or {}).get('events') or []
            first = first_intervention(row)
            prefix = len(b['actions']) if first is None else first
            mismatches += row['actions'][:prefix] != b['actions'][:prefix]
            success, spl = float(row['metrics']['success']), float(row['metrics']['spl'])
            reject = next((e for e in events if e.get('decision') == 'reject'), None)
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
            if escapes:
                recovery['episodes'] += 1
                recovery['escapes'] += len(escapes)
                recovery['gained'] += success > float(b['metrics']['success'])
                recovery['lost'] += success < float(b['metrics']['success'])
                if b.get('termination_reason') == STEP_LIMIT:
                    recovery['baseline_step_limit'] += 1
                    recovery['baseline_step_limit_now_stopped'] += row.get('termination_reason') != STEP_LIMIT
            mirror = row.get('ensemble') or {}
            for name in ('calls', 'differing_first_actions', 'mirrored_chosen'):
                ensemble[name] += mirror.get(name, 0)
            ensemble['episodes_with_mirrored'] += mirror.get('mirrored_chosen', 0) > 0
        elif key in failures:
            success, spl = 0.0, 0.0
        pairs.append({'episode_key': key, 'scene': json.loads(key)[2], 'success_baseline': float(b['metrics']['success']),
                      'success_probe': success, 'spl_baseline': float(b['metrics']['spl']), 'spl_probe': spl})
    rng = random.Random(20261028)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    d = paired_delta(pairs, 'success', 2000, rng)
    c = paired_delta(pairs, 'success', 2000, rng, by_scene=True)
    s = paired_delta(pairs, 'spl', 2000, rng)
    report = {'baseline_run': args.baseline_run.name, 'runs': [r.name for r in args.run],
              'within': [m.name for m in args.within or []], 'episodes': len(pairs),
              'episodes_in_runs': sum(k in rows for k in base), 'counted_as_failure': sorted(failures),
              'prefix_mismatches': mismatches,
              'sr_baseline': sum(p['success_baseline'] for p in pairs) / len(pairs),
              'sr_probe': sum(p['success_probe'] for p in pairs) / len(pairs), 'delta_sr': d,
              'delta_sr_scene_clusters': c, 'delta_spl': s, 'gained': gained, 'lost': lost,
              'mcnemar_exact_p': mcnemar_exact(gained, lost), 'gate': counts, 'recovery': recovery,
              'ensemble': ensemble}
    args.output.write_text(json.dumps(report, indent=1) + '\n')
    print(f"episodes {len(pairs)} (in runs {report['episodes_in_runs']}, counted as failures {len(failures)}), "
          f"prefix mismatches {mismatches}; "
          f"SR {100 * report['sr_baseline']:.2f} -> {100 * report['sr_probe']:.2f}, "
          f"dSR {100 * d['delta']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] "
          f"scene CI [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] +{gained}/-{lost} "
          f"p={report['mcnemar_exact_p']:.2g} dSPL {100 * s['delta']:+.2f}; gate {counts}; recovery {recovery}; "
          f"ensemble {ensemble}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
