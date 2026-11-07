"""Completed episodes of one run against its manifest: prints done/expected, exit 0 when every episode is done."""
import glob
import json
import os
import sys

run, manifest = sys.argv[1], sys.argv[2]
want = {(e['scene_id'], str(e['episode_id'])) for e in json.load(open(manifest))['episodes']}
done = set()
for path in glob.glob(os.path.join(run, 'rank_*.jsonl')):
    for line in open(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get('status') == 'completed':
            key = json.loads(row['episode_key'])
            done.add((key[2], str(key[3])))
print(f'{len(done & want)}/{len(want)}')
sys.exit(0 if want <= done else 1)
