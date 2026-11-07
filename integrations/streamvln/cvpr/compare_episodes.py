"""Per-episode comparison of runs split into parts with one reference run (in step 9b: the follow-up's 27 removed-memory
parts against HPC-M3, hpc_m3_none_full): counts of the episodes whose outcome, SPL, final distance, steps and full action
sequence are identical. Usage: compare_episodes.py OUT.json REFERENCE_RUN RUN..."""
import glob
import hashlib
import json
import os
import sys


def load(dirs):
    rows = {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, 'rank_*.jsonl')):
            for line in open(path):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get('status') != 'completed':
                    continue
                m = r['metrics']
                rows[r['episode_key']] = (m['success'], round(m['spl'], 9), round(m['distance_to_goal'], 6), r['steps'],
                                          hashlib.sha1(json.dumps(r['actions']).encode()).hexdigest())
    return rows


out, m3, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
ours, ref = load(runs), load([m3])
common = set(ours) & set(ref)
fields = ['success', 'spl', 'distance_to_goal', 'steps', 'actions']
result = {'episodes_followup': len(ours), 'episodes_m3': len(ref), 'in_both': len(common),
          'identical': {f: sum(ours[k][i] == ref[k][i] for k in common) for i, f in enumerate(fields)},
          'sr_followup': sum(v[0] for v in ours.values()) / max(1, len(ours)),
          'sr_m3': sum(v[0] for v in ref.values()) / max(1, len(ref))}
json.dump(result, open(out, 'w'), indent=1)
print(json.dumps(result))
