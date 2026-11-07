#!/usr/bin/env python3
"""Per-stop scores for the verification figure (SV2 record, extension 4).

For every val-unseen episode that ended with STOP: the held-out probe score at the decision call of the
executed stop (the probe of its house from export_probe_gate.py, fitted without that house), the
navigator's own first-action STOP probability at that call (v6 traces, whose actions equal M1's up to the
stop), and whether the stop was within 3 m of the goal.

Usage: probe_stop_scores.py --geometry FILE --probe FILE.npz --traces DIR --output FILE
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'integrations/streamvln/scripts'))
import stop_gate  # noqa: E402


def stop_probabilities(traces):
    found = {}
    for path in sorted(Path(traces).glob('trace_rank_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            first = (row.get('decision_logprobs') or {}).get('action_at_first_action') if row.get('status') == 'generation' else None
            if first and 'STOP' in first:
                found.setdefault(row['episode_key'], {})[int(row['step'])] = math.exp(first['STOP'])
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument('--probe', required=True, type=Path)
    parser.add_argument('--traces', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    probe = stop_gate.load_probe(args.probe)
    probs = stop_probabilities(args.traces)
    rows = []
    for e in json.loads(args.geometry.read_text())['rows']:
        if not e['stopped']:
            continue
        i = max(j for j, s in enumerate(e['steps']) if s <= e['stop'])
        step = e['steps'][i]
        with np.load(e['hidden_file']) as data:
            h = data[f"layer{probe['layer']}"][i].astype(np.float32)
        w, b, tau = probe['houses'][e['house']]
        rows.append({'episode_key': e['episode_key'], 'house': e['house'], 'correct': e['success_baseline'] > 0,
                     'probe': 1.0 / (1.0 + math.exp(-(float(h @ w) + b))), 'tau': tau,
                     'p_stop': probs.get(e['episode_key'], {}).get(step)})
    args.output.write_text(json.dumps({'probe_sha256': probe['sha256'], 'rows': rows}) + '\n')
    print('stops', len(rows), 'with navigator probability', sum(r['p_stop'] is not None for r in rows), '->', args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
