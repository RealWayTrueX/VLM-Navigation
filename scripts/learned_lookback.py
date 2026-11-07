#!/usr/bin/env python3
"""Learned stop correction, tested by leaving one val-unseen house out (SV2 record, extension 2).

At the executed STOP the candidates are: stay, the R target and the keyframes within 3 m of path (the
render_lookback_views.py index). A gradient-boosted classifier predicts, per candidate, whether its
landing pose (simulate_lookback_returns.py) lies within 3 m of the goal, from features that do not use
the goal: path back, SigLIP 2 image-text similarities, the navigator's first-action STOP probability
near the candidate and episode-level counts. The agent moves to the best candidate if its probability
exceeds that of staying by a margin m chosen by house-wise inner cross-validation on the training data.
Training data: the development episodes (val-seen) plus the val-unseen houses not held out.

Usage: learned_lookback.py --dev-index DIR --dev-run DIR --dev-traces DIR
                           --test-index DIR --test-run DIR --test-traces DIR --output FILE
"""
import argparse
import glob
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'integrations/streamvln/scripts'))
import lookback  # noqa: E402

GOAL_RADIUS_M = 3.0
MAX_STEPS = 500
MARGINS = (0.0, 0.05, 0.1, 0.2, 0.3)
FEATURES = ['back_m', 'back_steps', 'is_stop', 'is_rtarget', 'sig_full', 'sig_last', 'sig_full_rel', 'sig_last_rel',
            'sim_stop', 'p_stop_at', 'p_stop_max_1m', 'ep_path_m', 'ep_steps', 'ep_candidates']


def records(run):
    out = {}
    for path in sorted(Path(run).glob('rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            if row.get('status') == 'completed':
                out[row['episode_key']] = row
    return out


def stop_probabilities(traces):
    found = {}
    for path in sorted(Path(traces).glob('trace_rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            first = (row.get('decision_logprobs') or {}).get('action_at_first_action') if row.get('status') == 'generation' else None
            if first and 'STOP' in first:
                found.setdefault(row['episode_key'], {})[int(row['step'])] = math.exp(first['STOP'])
    return found


def load_split(index_dir, run, traces):
    index_dir = Path(index_dir)
    index = [e for part in sorted(index_dir.glob('index_*of*.json')) for e in json.loads(part.read_text())['episodes']]
    landed = {}
    for part in sorted(index_dir.glob('returns_*of*.json')):
        landed.update(json.loads(part.read_text()))
    frames, texts = {}, {}
    for part in sorted(index_dir.glob('embeddings_*of*.npz')):
        data = np.load(part, allow_pickle=False)
        for name, vector in zip(data['frame_names'], data['frame_vectors']):
            frames[str(name)] = vector
        if 'text_keys' in data:
            for key, full, last in zip(data['text_keys'], data['text_full'], data['text_last']):
                texts[str(key)] = (full, last)
    rows_by_key = records(run)
    probs = stop_probabilities(traces)
    outcomes = json.loads((index_dir / 'baseline_outcomes.json').read_text())
    episodes = []
    for e in index:
        key, stop = e['episode_key'], e['stop']
        row = rows_by_key[key]
        positions = [s['position'] for s in row['trajectory'][:stop + 1]]
        back = lookback.path_back(positions)
        p = {k: v for k, v in probs.get(key, {}).items() if k <= stop}
        full, last = texts[key]
        steps = sorted(int(s) for s in e['path_back'])
        cands = []
        for s in steps:
            if s != stop:
                ret = landed[key]['returns'][str(s)]
                if stop + ret['plan'] + 1 > MAX_STEPS:
                    continue  # the return would not fit into the step limit: not a choice
                distance = ret['landing_goal_distance']
            else:
                distance = e['goal_distance'][str(stop)]
            image = frames[f"{e['name']}_step{s:03d}.png"]
            before = [k for k in p if k <= s]
            near = [k for k in p if abs(back[k] - back[s]) <= 1.0]
            cands.append({'step': s, 'inside': distance < GOAL_RADIUS_M, 'back_m': back[s], 'back_steps': stop - s,
                          'is_stop': float(s == stop), 'is_rtarget': float(s == e['retreat_target']),
                          'sig_full': float(image @ full), 'sig_last': float(image @ last),
                          'sim_stop': float(image @ frames[f"{e['name']}_step{stop:03d}.png"]),
                          'p_stop_at': p[max(before)] if before else 0.0,
                          'p_stop_max_1m': max((p[k] for k in near), default=0.0)})
        for c in cands:
            c['sig_full_rel'] = c['sig_full'] - max(x['sig_full'] for x in cands)
            c['sig_last_rel'] = c['sig_last'] - max(x['sig_last'] for x in cands)
            c.update(ep_path_m=back[0], ep_steps=stop, ep_candidates=len(cands))
        episodes.append({'key': key, 'house': json.loads(key)[2], 'stop': stop, 'cands': cands,
                         'path_length': back[0], 'shortest': e['shortest'], 'back': {c['step']: c['back_m'] for c in cands}})
    return episodes, outcomes


def matrix(episodes):
    x = np.array([[c[f] for f in FEATURES] for e in episodes for c in e['cands']], dtype=np.float64)
    y = np.array([c['inside'] for e in episodes for c in e['cands']], dtype=np.int64)
    return x, y


def fit(episodes):
    from sklearn.ensemble import HistGradientBoostingClassifier
    x, y = matrix(episodes)
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                           early_stopping=True, validation_fraction=0.15, random_state=0)
    return model.fit(x, y)


def choose(model, episodes, margin):
    """{episode key: chosen candidate} under the policy."""
    x, _ = matrix(episodes)
    prob = model.predict_proba(x)[:, 1]
    chosen, i = {}, 0
    for e in episodes:
        p = prob[i:i + len(e['cands'])]
        i += len(e['cands'])
        stay = next(j for j, c in enumerate(e['cands']) if c['is_stop'])
        best = max((j for j in range(len(p)) if j != stay), key=lambda j: p[j], default=stay)
        chosen[e['key']] = e['cands'][best if best != stay and p[best] - p[stay] > margin else stay]
    return chosen


def gain(episodes, chosen):
    stay = {e['key']: next(c for c in e['cands'] if c['is_stop']) for e in episodes}
    return sum(int(chosen[k]['inside']) - int(stay[k]['inside']) for k in chosen)


def pick_margin(train):
    houses = sorted({e['house'] for e in train})
    rng = random.Random(0)
    rng.shuffle(houses)
    folds = [houses[i::5] for i in range(5)]
    totals = {m: 0 for m in MARGINS}
    for fold in folds:
        inner_train = [e for e in train if e['house'] not in fold]
        inner_test = [e for e in train if e['house'] in fold]
        model = fit(inner_train)
        for m in MARGINS:
            totals[m] += gain(inner_test, choose(model, inner_test, m))
    return max(MARGINS, key=lambda m: (totals[m], m)), totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for split in ('dev', 'test'):
        parser.add_argument(f'--{split}-index', required=True, type=Path)
        parser.add_argument(f'--{split}-run', required=True, type=Path)
        parser.add_argument(f'--{split}-traces', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('refusing to overwrite')
    from analyze_memory_probe import mcnemar_exact, paired_delta
    dev, _ = load_split(args.dev_index, args.dev_run, args.dev_traces)
    test, outcomes = load_split(args.test_index, args.test_run, args.test_traces)
    houses = sorted({e['house'] for e in test})
    chosen, folds = {}, []
    for house in houses:
        train = dev + [e for e in test if e['house'] != house]
        held = [e for e in test if e['house'] == house]
        margin, totals = pick_margin(train)
        model = fit(train)
        picks = choose(model, held, margin)
        chosen.update(picks)
        folds.append({'house': house, 'episodes': len(held), 'margin': margin, 'inner_gain_by_margin': totals,
                      'moved': sum(not p['is_stop'] for p in picks.values()), 'gain': gain(held, picks)})
        print(json.dumps(folds[-1]), flush=True)
    by_key = {e['key']: e for e in test}
    pairs = []
    for key, base in sorted(outcomes.items()):
        success, spl = base['success'], base['spl']
        if key in chosen and not chosen[key]['is_stop']:
            e, c = by_key[key], chosen[key]
            success = float(c['inside'])
            walked = e['path_length'] + c['back_m']
            spl = success * e['shortest'] / max(walked, e['shortest']) if e['shortest'] > 0 else success
        pairs.append({'episode_key': key, 'scene': json.loads(key)[2], 'success_baseline': base['success'],
                      'success_probe': success, 'spl_baseline': base['spl'], 'spl_probe': spl})
    rng = random.Random(20261028)
    gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
    lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
    d = paired_delta(pairs, 'success', 2000, rng)
    c = paired_delta(pairs, 'success', 2000, rng, by_scene=True)
    s = paired_delta(pairs, 'spl', 2000, rng)
    summary = {'episodes': len(pairs), 'sr_baseline': sum(p['success_baseline'] for p in pairs) / len(pairs),
               'sr_probe': sum(p['success_probe'] for p in pairs) / len(pairs), 'delta_sr': d,
               'delta_sr_scene_clusters': c, 'delta_spl': s, 'gained': gained, 'lost': lost,
               'mcnemar_exact_p': mcnemar_exact(gained, lost), 'moved': sum(not v['is_stop'] for v in chosen.values()),
               'folds': folds, 'features': FEATURES}
    args.output.write_text(json.dumps(summary, indent=1) + '\n')
    print(f"SR {100 * summary['sr_baseline']:.2f} -> {100 * summary['sr_probe']:.2f}, dSR {100 * d['delta']:+.2f} "
          f"[{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] scene CI [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] "
          f"+{gained}/-{lost} p={summary['mcnemar_exact_p']:.2g} dSPL {100 * s['delta']:+.2f}; moved {summary['moved']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
