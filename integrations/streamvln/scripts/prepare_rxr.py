#!/usr/bin/env python3
"""RxR-CE val-unseen with English instructions, in the R2R format that StreamVLN's Habitat reader loads (RxR record).

Reads the guide annotations of VLN-CE's RxR_VLNCE_v0 (the archive StreamVLN's README links for evaluation), keeps the
episodes whose instruction language is en-US or en-IN, and writes, never changing an existing file:
  data/datasets/rxr_en/val_unseen/val_unseen.json.gz  R2RVLN-v1 format: instruction text only, an empty vocabulary
  configs/vln_rxr_en.yaml                             configs/vln_r2r.yaml with only the data path changed
  configs/manifests/rxr_en_full.json                  every converted episode, for eval_support.py
  configs/manifests/rxr_en-US.json, rxr_en-IN.json    the same episodes, by instruction language
Scenes, sensors, actions, step limit and success radius stay those of the R2R config: StreamVLN's own RxR training
trajectories were collected with that config.

Usage: prepare_rxr.py --source DIR/RxR_VLNCE_v0 [--root RUNTIME_ROOT]
"""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

DATASET = 'RxR_VLNCE_v0_en'
SPLIT = 'val_unseen'
LANGUAGES = ('en-US', 'en-IN')
EPISODE_FIELDS = ('episode_id', 'trajectory_id', 'scene_id', 'start_position', 'start_rotation', 'info', 'goals',
                  'reference_path')
R2R_TAIL = 'datasets/r2r/{split}/{split}.json.gz'
RXR_TAIL = 'datasets/rxr_en/{split}/{split}.json.gz'


def convert(episodes):
    """The English episodes, with only the fields Habitat's VLNEpisode and InstructionData accept."""
    rows = []
    for episode in episodes:
        if episode['instruction']['language'] not in LANGUAGES:
            continue
        row = {key: episode[key] for key in EPISODE_FIELDS}
        row['goals'] = [{key: goal[key] for key in ('position', 'radius') if key in goal} for goal in episode['goals']]
        row['instruction'] = {'instruction_text': episode['instruction']['instruction_text']}
        rows.append(row)
    ids = [str(row['episode_id']) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate episode ids among the English episodes')
    return rows


def rxr_config(r2r_config):
    """The R2R config with only its data path changed (relative as upstream, or absolute as in a runtime root)."""
    lines = r2r_config.split('\n')
    hits = [i for i, line in enumerate(lines) if line.strip().startswith('data_path:') and line.rstrip().endswith(R2R_TAIL)]
    if len(hits) != 1:
        raise ValueError(f'Expected exactly one data_path ending in {R2R_TAIL} in the R2R config')
    line = lines[hits[0]].rstrip()
    lines[hits[0]] = line[:-len(R2R_TAIL)] + RXR_TAIL
    return '\n'.join(lines)


def gzip_bytes(value):
    """Deterministic gzip (no file name, mtime 0), so that the annotation's SHA-256 is reproducible."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buffer, mtime=0) as stream:
        stream.write(value)
    return buffer.getvalue()


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f'Refusing to change existing file: {path}')
        return
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path, help='the extracted RxR_VLNCE_v0 folder')
    parser.add_argument('--root', type=Path, default=os.environ.get('VLN_PROJECT_ROOT'),
                        help='runtime root holding data/ and configs/vln_r2r.yaml')
    args = parser.parse_args()
    source = args.source / f'{SPLIT}/{SPLIT}_guide.json.gz'
    episodes = convert(json.load(gzip.open(source, 'rt', encoding='utf-8'))['episodes'])
    annotation = gzip_bytes(json.dumps({'episodes': episodes, 'instruction_vocab': {'word_list': []}},
                                       ensure_ascii=False, sort_keys=True).encode())
    root = Path(args.root)
    write_once(root / f'data/datasets/rxr_en/{SPLIT}/{SPLIT}.json.gz', annotation)
    write_once(root / 'configs/vln_rxr_en.yaml', rxr_config((root / 'configs/vln_r2r.yaml').read_text()).encode())
    manifest = {'dataset': DATASET, 'split': SPLIT, 'languages': list(LANGUAGES),
                'selection': 'RxR-CE val-unseen guide annotations with English instructions (en-US, en-IN)',
                'source': f'RxR_VLNCE_v0/{SPLIT}/{SPLIT}_guide.json.gz',
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'annotation_sha256': hashlib.sha256(annotation).hexdigest(),
                'episodes': [{'scene_id': row['scene_id'], 'episode_id': str(row['episode_id'])} for row in episodes]}
    write_once(root / 'configs/manifests/rxr_en_full.json', (json.dumps(manifest, indent=2) + '\n').encode())
    language = {str(e['episode_id']): e['instruction']['language']
                for e in json.load(gzip.open(source, 'rt', encoding='utf-8'))['episodes']}
    for code in LANGUAGES:
        part = dict(manifest, languages=[code], selection=f'RxR-CE val-unseen guide annotations with {code} instructions',
                    episodes=[row for row in manifest['episodes'] if language[row['episode_id']] == code])
        write_once(root / f'configs/manifests/rxr_{code}.json', (json.dumps(part, indent=2) + '\n').encode())
    print(json.dumps({'episodes': len(episodes), 'scenes': len({row['scene_id'] for row in episodes}),
                      'annotation_sha256': manifest['annotation_sha256']}))


if __name__ == '__main__':
    main()
