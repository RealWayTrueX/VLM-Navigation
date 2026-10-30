#!/usr/bin/env python3
"""Per-house hidden-state probes for the stop gate's mode 'probe' (SV2 record, extension 4).

For every house of the probe runs (probe_geometry.py output), fits the probe on the decision calls of the
other houses (standardize, PCA to 256 dimensions, L2 logistic regression) and folds it into one linear
map on the hidden state: logit = h . w + b. The threshold tau is the score below which the given share of
the training houses' correct stops falls. Checks that the folded map reproduces the fitted pipeline.

Usage: export_probe_gate.py --geometry FILE --output FILE.npz [--layer 28] [--C 0.01] [--false-reject 0.02]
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
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    from sklearn.metrics import roc_auc_score
    episodes = json.loads(args.geometry.read_text())['rows']
    for e in episodes:
        with np.load(e['hidden_file']) as data:
            e['h'] = {args.layer: data[f'layer{args.layer}'].astype(np.float32)}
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
