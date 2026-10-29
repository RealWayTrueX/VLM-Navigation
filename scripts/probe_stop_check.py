#!/usr/bin/env python3
"""How well the hidden-state probe separates wrong from correct stops (SV2 record, extension 3, gate diagnostic).

Leave one val-unseen house out: the probe (standardize, PCA 256, L2 logistic regression; layer and C fixed
here at the values the stopping analysis chose in most folds) is fitted on the decision calls of the other
houses. The score of the decision call at the executed STOP is the probability that the stop pose lies
within 3 m of the goal. For each target share of correct stops rejected on the training houses (the
threshold is set there), reports on the held-out house how many wrong and correct stops it would reject.

Usage: probe_stop_check.py --geometry FILE [--layer 28] [--C 0.01]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lookback as pl  # noqa: E402

TARGETS = (0.02, 0.05, 0.1, 0.2)


def stop_rows(episodes, probs):
    """(score at the executed stop, stop correct) for every episode that ended with STOP."""
    out = []
    for e, p in zip(episodes, probs):
        if not e['stopped']:
            continue
        i = max(j for j, s in enumerate(e['steps']) if s <= e['stop'])
        out.append((float(p[i]), e['success_baseline'] > 0))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--layer', type=int, default=28)
    parser.add_argument('--C', type=float, default=0.01)
    args = parser.parse_args(argv)
    from sklearn.metrics import roc_auc_score
    episodes = json.loads(args.geometry.read_text())['rows']
    for e in episodes:
        e['h'] = {args.layer: np.load(e['hidden_file'])[f'layer{args.layer}'].astype(np.float32)}
    pl.LAYERS = (args.layer,)
    totals = {t: [0, 0, 0, 0] for t in TARGETS}  # wrong rejected, wrong, correct rejected, correct
    held_scores = []
    for house in sorted({e['house'] for e in episodes}):
        train = [e for e in episodes if e['house'] != house]
        held = [e for e in episodes if e['house'] == house]
        model = pl.fit(train, args.layer, [args.C])[args.C]
        tr = stop_rows(train, pl.score(model, train, args.layer))
        te = stop_rows(held, pl.score(model, held, args.layer))
        held_scores += te
        correct_train = np.sort([s for s, ok in tr if ok])
        for t in TARGETS:
            threshold = correct_train[int(t * len(correct_train))] if len(correct_train) else 0.0
            for s, ok in te:
                if ok:
                    totals[t][3] += 1
                    totals[t][2] += s < threshold
                else:
                    totals[t][1] += 1
                    totals[t][0] += s < threshold
    scores = np.array([s for s, _ in held_scores])
    labels = np.array([ok for _, ok in held_scores])
    print(f'held-out stops {len(held_scores)} (correct {labels.sum()}), AUROC of the stop score for a correct stop: '
          f'{roc_auc_score(labels, scores):.3f}')
    for t, (wr, w, cr, c) in totals.items():
        print(f'threshold for {100 * t:.0f}% of training correct stops: rejects {wr}/{w} wrong ({100 * wr / max(w, 1):.1f}%) '
              f'and {cr}/{c} correct ({100 * cr / max(c, 1):.1f}%) on held-out houses')
    return 0


if __name__ == '__main__':
    sys.exit(main())
