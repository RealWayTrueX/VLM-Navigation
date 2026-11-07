#!/usr/bin/env python3
"""The hidden-state probe across memory conditions (CVPR memory study): does the navigator's state still
encode that it stands within 3 m of the goal when its memory changes?

Inputs: the per-house probes that export_probe_gate.py fitted on a Standard run with hidden states (each house's
probe saw only the other ten houses), and probe_geometry.py files (--own-outcomes) of runs with hidden states under
memory conditions, the Standard run among them. Each house's decision calls are scored by that house's probe. Per
condition: the AUROC of "within 3 m at this call" over all calls and per house, the mean probability inside and
outside 3 m; for the episodes that came within 3 m and then reached the step limit without STOP, the share of their
calls inside 3 m that the probe scores above 0.5; and the AUROC of the probe at the executed stop for correct
against wrong stops. The output holds aggregates only.

Usage: probe_memory_transfer.py --probe FILE.npz --condition NAME=GEOMETRY [--condition ...] --output FILE
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

GOAL_RADIUS_M = 3.0


def auroc(scores, labels):
    """Mann-Whitney AUROC with tied ranks averaged; None when one class is empty."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_condition(rows, probe, layer):
    houses = {str(h): k for k, h in enumerate(probe['houses'])}
    calls, by_house, limit_inside, stops = [], {}, [], []
    for e in rows:
        k = houses[e['house']]
        with np.load(e['hidden_file']) as data:
            h = data[f'layer{layer}'].astype(np.float32)
        p = 1.0 / (1.0 + np.exp(-(h @ probe['w'][k] + probe['b'][k])))
        inside = np.array(e['distance']) < GOAL_RADIUS_M
        calls.append((p, inside))
        by_house.setdefault(e['house'], []).append((p, inside))
        if not e['stopped'] and inside.any():
            limit_inside.append(p[inside])
        if e['stopped']:
            i = max(j for j, s in enumerate(e['steps']) if s <= e['stop'])
            stops.append((float(p[i]), bool(e['success_baseline'] > 0)))
    p_all = np.concatenate([p for p, _ in calls])
    in_all = np.concatenate([i for _, i in calls])
    limit_p = np.concatenate(limit_inside) if limit_inside else np.array([])
    return {'episodes': len(rows), 'calls': int(len(p_all)), 'calls_within_3m': int(in_all.sum()),
            'auroc_within_3m': auroc(p_all, in_all),
            'auroc_within_3m_per_house': {house: auroc(np.concatenate([p for p, _ in v]), np.concatenate([i for _, i in v]))
                                          for house, v in sorted(by_house.items())},
            'mean_p_within_3m': float(p_all[in_all].mean()) if in_all.any() else None,
            'mean_p_outside_3m': float(p_all[~in_all].mean()) if (~in_all).any() else None,
            'limit_episodes_that_were_within_3m': len(limit_inside),
            'their_calls_within_3m': int(len(limit_p)),
            'share_of_those_calls_scored_above_half': float((limit_p > 0.5).mean()) if len(limit_p) else None,
            'stops': len(stops), 'auroc_correct_vs_wrong_stop': auroc([s for s, _ in stops], [ok for _, ok in stops])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--probe', required=True, type=Path, help='export_probe_gate.py output (.npz) of the Standard run')
    parser.add_argument('--condition', required=True, action='append', help='NAME=probe_geometry.py output; repeat')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    with np.load(args.probe) as data:
        probe = {k: data[k] for k in ('houses', 'w', 'b', 'layer')}
    layer = int(probe['layer'])
    report = {'probe': args.probe.name, 'layer': layer, 'goal_radius_m': GOAL_RADIUS_M, 'conditions': {}}
    for item in args.condition:
        name, sep, path = item.partition('=')
        if not sep:
            parser.error(f'expected NAME=GEOMETRY, got {item!r}')
        rows = json.loads(Path(path).read_text())['rows']
        report['conditions'][name] = result = score_condition(rows, probe, layer)
        print(f"{name}: {result['episodes']} episodes, {result['calls']} calls ({result['calls_within_3m']} within 3 m), "
              f"AUROC within 3 m {result['auroc_within_3m']}, limit episodes once within 3 m "
              f"{result['limit_episodes_that_were_within_3m']}, their calls within 3 m scored > 0.5: "
              f"{result['share_of_those_calls_scored_above_half']}, stop AUROC {result['auroc_correct_vs_wrong_stop']}")
    args.output.write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
