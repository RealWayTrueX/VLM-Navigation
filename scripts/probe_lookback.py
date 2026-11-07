#!/usr/bin/env python3
"""Hidden-state probe for where to stop, tested by leaving one val-unseen house out (SV2 record, extension 3).

Rows are the decision calls of the patch-v8 probe runs (probe_geometry.py); the label is whether the
decision pose lies within 3 m of the goal. A probe (standardize, PCA to 256 dimensions, L2 logistic
regression) on one decoder layer scores every decision call. Policies: P-E stops at the first decision
call before the executed STOP whose score exceeds theta; P-L goes, at the executed STOP, to the keyframe
within 3 m of path whose score exceeds the score at the stop by a margin (returns from
simulate_lookback_returns.py); P-EL is P-E, then P-L. Layer and C are chosen by house-wise inner
cross-validation (log loss), then the policy family and its parameter (highest gain; ties to the smaller
intervention). The held-out outcomes of the 11 folds are paired with the baseline over all episodes.

Usage: probe_lookback.py --geometry FILE --index-dir DIR --outcomes FILE --output FILE [--processes N]
"""
import argparse
import json
import multiprocessing
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LAYERS = (12, 18, 24, 28)
CS = (0.01, 0.1, 1.0)
THETAS = (0.5, 0.6, 0.7, 0.8, 0.9)
MARGINS = (0.0, 0.1, 0.2, 0.3)
GOAL_RADIUS_M = 3.0
MAX_STEPS = 500
DATA = {}


def load(geometry, index_dir):
    episodes = json.loads(Path(geometry).read_text())['rows']
    index = {e['episode_key']: e for part in sorted(Path(index_dir).glob('index_*of*.json'))
             for e in json.loads(part.read_text())['episodes']}
    landed = {}
    for part in sorted(Path(index_dir).glob('returns_*of*.json')):
        landed.update(json.loads(part.read_text()))
    for e in episodes:
        data = np.load(e['hidden_file'])
        if [int(s) for s in data['steps']] != e['steps']:
            raise ValueError(f"steps differ in {e['hidden_file']}")
        e['h'] = {layer: data[f'layer{layer}'].astype(np.float32) for layer in LAYERS}
        e['keyframes'] = []
        entry = index.get(e['episode_key'])
        if entry is None:
            continue  # never stopped: no look-back candidates
        for step, back in entry['keyframes']:
            ret = landed[e['episode_key']]['returns'][str(step)]
            if entry['stop'] + ret['plan'] + 1 <= MAX_STEPS and step in e['steps']:
                e['keyframes'].append({'step': step, 'back': back,
                                       'inside': ret['landing_goal_distance'] < GOAL_RADIUS_M})
    return episodes


def stack(episodes, layer):
    x = np.concatenate([e['h'][layer] for e in episodes])
    y = np.concatenate([np.array(e['distance']) < GOAL_RADIUS_M for e in episodes]).astype(np.int64)
    return x, y


def fit(episodes, layer, cs):
    """{C: fitted pipeline} sharing one scaler and PCA per layer."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x, y = stack(episodes, layer)
    scaler = StandardScaler().fit(x)
    pca = PCA(256, svd_solver='randomized', random_state=0).fit(scaler.transform(x))
    z = pca.transform(scaler.transform(x))
    return {c: (scaler, pca, LogisticRegression(C=c, max_iter=3000).fit(z, y)) for c in cs}


def score(model, episodes, layer):
    scaler, pca, lr = model
    out, i = [], 0
    x, _ = stack(episodes, layer)
    p = lr.predict_proba(pca.transform(scaler.transform(x)))[:, 1]
    for e in episodes:
        out.append(p[i:i + len(e['steps'])])
        i += len(e['steps'])
    return out


def outcome(e, p, family, value):
    """(success, SPL, moved) of one episode under a policy."""
    base = (e['success_baseline'], e['spl_baseline'], False)
    steps = e['steps']
    if family in ('E', 'EL'):
        early = [i for i, s in enumerate(steps) if s < e['stop'] and p[i] > value[0]]
        if early:
            i = early[0]
            success = float(e['distance'][i] < GOAL_RADIUS_M)
            walked = e['path_to_step'][i]
            spl = success * e['shortest'] / max(walked, e['shortest']) if e['shortest'] > 0 else success
            return success, spl, True
    if family in ('L', 'EL') and e['stopped'] and e['keyframes']:
        at_stop = max(i for i, s in enumerate(steps) if s <= e['stop'])
        scores = {s: p[i] for i, s in enumerate(steps)}
        best = max(e['keyframes'], key=lambda k: (scores[k['step']], k['step']))
        if scores[best['step']] - p[at_stop] > value[-1]:
            success = float(best['inside'])
            walked = e['path_length'] + best['back']
            spl = success * e['shortest'] / max(walked, e['shortest']) if e['shortest'] > 0 else success
            return success, spl, True
    return base


def policies():
    """(family, value) in the order of preference for ties: smaller intervention first."""
    out = [('E', (t,)) for t in sorted(THETAS, reverse=True)]
    out += [('L', (m,)) for m in sorted(MARGINS, reverse=True)]
    out += [('EL', (t, m)) for t in sorted(THETAS, reverse=True) for m in sorted(MARGINS, reverse=True)]
    return out


def gain(episodes, probs, family, value):
    return sum(outcome(e, p, family, value)[0] - e['success_baseline'] for e, p in zip(episodes, probs))


def run_fold(house):
    episodes = DATA['episodes']
    train = [e for e in episodes if e['house'] != house]
    held = [e for e in episodes if e['house'] == house]
    houses = sorted({e['house'] for e in train})
    random.Random(0).shuffle(houses)
    folds = [houses[i::5] for i in range(5)]
    from sklearn.metrics import log_loss, roc_auc_score
    losses = {(layer, c): 0.0 for layer in LAYERS for c in CS}
    inner = {}
    for fold in folds:
        tr = [e for e in train if e['house'] not in fold]
        te = [e for e in train if e['house'] in fold]
        for layer in LAYERS:
            models = fit(tr, layer, CS)
            _, y = stack(te, layer)
            for c, model in models.items():
                p = score(model, te, layer)
                losses[(layer, c)] += log_loss(y, np.concatenate(p), labels=[0, 1]) * len(y)
                inner[(tuple(fold), layer, c)] = (te, p)
    layer, c = min(losses, key=lambda k: (losses[k], -k[1]))
    totals = {}
    for family, value in policies():
        totals[(family, value)] = sum(gain(te, p, family, value) for fold in folds
                                      for te, p in [inner[(tuple(fold), layer, c)]])
    best = max(policies(), key=lambda pv: (totals[pv], -policies().index(pv)))
    model = fit(train, layer, [c])[c]
    p = score(model, held, layer)
    _, y = stack(held, layer)
    auc = roc_auc_score(y, np.concatenate(p)) if 0 < y.sum() < len(y) else None
    results = {e['episode_key']: outcome(e, pe, *best) for e, pe in zip(held, p)}
    return {'house': house, 'episodes': len(held), 'layer': layer, 'C': c, 'policy': list(best[0]) + list(best[1]),
            'inner_gain': totals[best], 'held_out_auroc': auc, 'gain': sum(r[0] for r in results.values()) -
            sum(e['success_baseline'] for e in held), 'moved': sum(r[2] for r in results.values()), 'results': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--index-dir', required=True, type=Path)
    parser.add_argument('--outcomes', required=True, type=Path, help='baseline_outcomes.json of every episode')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--processes', type=int, default=11)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    DATA['episodes'] = load(args.geometry, args.index_dir)
    houses = sorted({e['house'] for e in DATA['episodes']})
    with multiprocessing.get_context('fork').Pool(min(args.processes, len(houses))) as pool:
        folds = pool.map(run_fold, houses)
    from analyze_memory_probe import mcnemar_exact, paired_delta
    results = {k: v for f in folds for k, v in f['results'].items()}
    outcomes = json.loads(args.outcomes.read_text())
    pairs = []
    for key, base in sorted(outcomes.items()):
        success, spl, _ = results.get(key, (base['success'], base['spl'], False))
        pairs.append({'episode_key': key, 'scene': json.loads(key)[2], 'success_baseline': base['success'],
                      'success_probe': success, 'spl_baseline': base['spl'], 'spl_probe': spl})
    rng = random.Random(20261028)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    d = paired_delta(pairs, 'success', 2000, rng)
    c = paired_delta(pairs, 'success', 2000, rng, by_scene=True)
    s = paired_delta(pairs, 'spl', 2000, rng)
    summary = {'episodes': len(pairs), 'probe_episodes': len(results),
               'sr_baseline': sum(p['success_baseline'] for p in pairs) / len(pairs),
               'sr_probe': sum(p['success_probe'] for p in pairs) / len(pairs), 'delta_sr': d,
               'delta_sr_scene_clusters': c, 'delta_spl': s, 'gained': gained, 'lost': lost,
               'mcnemar_exact_p': mcnemar_exact(gained, lost),
               'folds': [{k: v for k, v in f.items() if k != 'results'} for f in folds]}
    args.output.write_text(json.dumps(summary, indent=1) + '\n')
    for f in summary['folds']:
        print(json.dumps(f))
    print(f"SR {100 * summary['sr_baseline']:.2f} -> {100 * summary['sr_probe']:.2f}, dSR {100 * d['delta']:+.2f} "
          f"[{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] scene CI [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] "
          f"+{gained}/-{lost} p={summary['mcnemar_exact_p']:.2g} dSPL {100 * s['delta']:+.2f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
