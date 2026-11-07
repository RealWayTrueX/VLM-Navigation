#!/usr/bin/env python3
"""Per-house hidden-state probes for the stop gate's mode 'probe' (SV2 record, extension 4).

For every house of the probe runs (probe_geometry.py output), fits the probe on the decision calls of the
other houses (standardize, PCA to 256 dimensions, L2 logistic regression) and folds it into one linear
map on the hidden state: logit = h . w + b. The threshold tau is the score below which the given share of
the training houses' correct stops falls. Checks that the folded map reproduces the fitted pipeline.

With --single-for H1,H2,... (DL5 final-system record) one probe is fitted on all decision calls of the geometry, which
then comes from houses that are never tested (val-seen), and the same map and threshold are written for each listed
test house, so that the stop gate finds a probe for every episode.

Usage: export_probe_gate.py --geometry FILE --output FILE.npz [--layer 28] [--C 0.01] [--false-reject 0.02]
                            [--single-for HOUSE,HOUSE,...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lookback as pl  # noqa: E402


def fold(model):
    """(w, b) such that h . w + b is the pipeline's logit."""
    scaler, pca, lr = model
    u = pca.components_.T @ lr.coef_[0]          # PCA space -> standardized space
    w = u / scaler.scale_
    b = float(lr.intercept_[0] - (scaler.mean_ / scaler.scale_ + pca.mean_) @ u)
    return w.astype(np.float32), b


def stop_scores(episodes, w, b, layer):
    """(score at the decision call of the executed stop, stop correct) of every stopped episode."""
    out = []
    for e in episodes:
        if not e['stopped']:
            continue
        i = max(j for j, s in enumerate(e['steps']) if s <= e['stop'])
        z = float(e['h'][layer][i] @ w + b)
        out.append((float(1.0 / (1.0 + np.exp(-z))), bool(e['success_baseline'] > 0)))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--layer', type=int, default=28)
    parser.add_argument('--C', type=float, default=0.01)
    parser.add_argument('--false-reject', type=float, default=0.02)
    parser.add_argument('--single-for', help='fit one probe on all calls and write it for these comma-separated houses')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    from sklearn.metrics import roc_auc_score
    episodes = json.loads(args.geometry.read_text())['rows']
    for e in episodes:
        with np.load(e['hidden_file']) as data:
            e['h'] = {args.layer: data[f'layer{args.layer}'].astype(np.float32)}
    if args.single_for:
        targets = sorted(h for h in args.single_for.split(',') if h)
        fitted = {e['house'] for e in episodes}
        if set(targets) & fitted:
            parser.error('--single-for houses must not be among the fitted houses')
        # The stop gate looks a probe up by the episode key's scene id (mp3d/<house>/<house>.glb), the form of 'house'.
        if any(('/' in h) != ('/' in next(iter(fitted))) for h in targets):
            parser.error('--single-for houses must be written like the fitted houses, e.g. ' + next(iter(fitted)))
        model = pl.fit(episodes, args.layer, [args.C])[args.C]
        w, b = fold(model)
        x, _ = pl.stack(episodes[:20], args.layer)
        error = float(np.max(np.abs(1 / (1 + np.exp(-(x @ w + b))) - model[2].predict_proba(
            model[1].transform(model[0].transform(x)))[:, 1])))
        scores = stop_scores(episodes, w, b, args.layer)
        correct = np.sort([s for s, ok in scores if ok])
        tau = float(correct[int(args.false_reject * len(correct))])
        labels = [ok for _, ok in scores]
        auc = roc_auc_score(labels, [s for s, _ in scores]) if 0 < sum(labels) < len(labels) else None
        report = {'fitted_on_houses': sorted({e['house'] for e in episodes}), 'episodes': len(episodes),
                  'written_for': targets, 'tau': tau, 'fold_check_max_error': error,
                  'in_sample_stop_auroc': None if auc is None else float(auc),
                  'rejected_wrong': int(sum(bool(s < tau) and not ok for s, ok in scores)),
                  'wrong': int(sum(not ok for _, ok in scores)),
                  'rejected_correct': int(sum(bool(s < tau) and ok for s, ok in scores)), 'correct': int(sum(labels))}
        print(json.dumps(report), flush=True)
        np.savez(args.output, houses=np.array(targets), w=np.stack([w] * len(targets)), b=np.array([b] * len(targets)),
                 tau=np.array([tau] * len(targets)), layer=np.array(args.layer), C=np.array(args.C),
                 false_reject=np.array(args.false_reject))
        args.output.with_suffix('.json').write_text(json.dumps(report, indent=1) + '\n')
        print('saved', args.output)
        return 0
    houses = sorted({e['house'] for e in episodes})
    ws, bs, taus, report = [], [], [], []
    for house in houses:
        train = [e for e in episodes if e['house'] != house]
        held = [e for e in episodes if e['house'] == house]
        model = pl.fit(train, args.layer, [args.C])[args.C]
        w, b = fold(model)
        x, _ = pl.stack(held[:20], args.layer)
        error = float(np.max(np.abs(1 / (1 + np.exp(-(x @ w + b))) - model[2].predict_proba(
            model[1].transform(model[0].transform(x)))[:, 1])))
        correct = np.sort([s for s, ok in stop_scores(train, w, b, args.layer) if ok])
        tau = float(correct[int(args.false_reject * len(correct))])
        held_scores = stop_scores(held, w, b, args.layer)
        labels = [ok for _, ok in held_scores]
        auc = roc_auc_score(labels, [s for s, _ in held_scores]) if 0 < sum(labels) < len(labels) else None
        ws.append(w)
        bs.append(b)
        taus.append(tau)
        report.append({'house': house, 'tau': tau, 'fold_check_max_error': error,
                       'held_out_stop_auroc': None if auc is None else float(auc),
                       'held_out_rejected_wrong': int(sum(bool(s < tau) and not ok for s, ok in held_scores)),
                       'held_out_wrong': int(sum(not ok for _, ok in held_scores)),
                       'held_out_rejected_correct': int(sum(bool(s < tau) and ok for s, ok in held_scores)),
                       'held_out_correct': int(sum(bool(ok) for _, ok in held_scores))})
        print(json.dumps(report[-1]), flush=True)
    np.savez(args.output, houses=np.array(houses), w=np.stack(ws), b=np.array(bs), tau=np.array(taus),
             layer=np.array(args.layer), C=np.array(args.C), false_reject=np.array(args.false_reject))
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=1) + '\n')
    print('saved', args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
