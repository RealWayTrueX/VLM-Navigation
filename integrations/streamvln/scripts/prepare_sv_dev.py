#!/usr/bin/env python3
"""Development episodes for the stop verifier (SV record), fixed before any development run.

Extracts R2R-CE val-seen from the stored R2R_VLNCE_v1-3 archive into the runtime's
data directory, draws 6 of its scenes with seed 20261028, keeps all their episodes in
numeric episode order (a seeded subsample of 150 if there are more), and writes the
development manifest, a 6-episode smoke manifest (the first episode of each drawn scene,
for engineering checks only) and the scene list for scripts/prepare_mp3d.py. Existing
files are never changed. val-unseen is not touched.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import zipfile

SEED = 20261028
SCENES = 6
MAX_EPISODES = 150
SPLIT = 'val_seen'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_fixed(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f'Refusing to change existing fixed file: {path}')
    path.write_text(text)


def scene_name(scene_id):
    return PurePosixPath(scene_id).parent.name


def select(episodes, seed=SEED, scenes=SCENES, max_episodes=MAX_EPISODES):
    """(drawn scene names, chosen episodes in numeric episode order)."""
    rng = random.Random(seed)
    drawn = sorted(rng.sample(sorted({scene_name(e['scene_id']) for e in episodes}), scenes))
    chosen = sorted((e for e in episodes if scene_name(e['scene_id']) in drawn), key=lambda e: int(e['episode_id']))
    if len(chosen) > max_episodes:
        chosen = sorted(rng.sample(chosen, max_episodes), key=lambda e: int(e['episode_id']))
    return drawn, chosen


def entry(item):
    result = {'scene_id': item['scene_id'], 'episode_id': str(item['episode_id'])}
    if 'instruction_id' in item:
        result['instruction_id'] = item['instruction_id']
    return result


def manifest(picked, annotation_sha256, selection):
    return dict(dataset='R2R_VLNCE_v1-3', split=SPLIT, seed=SEED, selection=selection,
                annotation_sha256=annotation_sha256, expected_episodes=len(picked),
                scene_counts=dict(sorted(collections.Counter(e['scene_id'] for e in picked).items())),
                episodes=[entry(e) for e in picked])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Runtime root whose data/ holds archives/R2R_VLNCE_v1-3.zip')
    parser.add_argument('--manifest-dir', type=Path, required=True)
    parser.add_argument('--scenes-out', type=Path, required=True)
    args = parser.parse_args(argv)
    archive = args.data_root / 'data/archives/R2R_VLNCE_v1-3.zip'
    target = args.data_root / f'data/datasets/r2r/{SPLIT}/{SPLIT}.json.gz'
    with zipfile.ZipFile(archive) as package:
        members = [name for name in package.namelist() if name.endswith(f'/{SPLIT}/{SPLIT}.json.gz')]
        if len(members) != 1:
            raise ValueError(f'Expected one {SPLIT} annotation in the archive, found {members}')
        payload = package.read(members[0])  # ZipFile checks the member's CRC on read
    if target.exists() and target.read_bytes() != payload:
        raise FileExistsError(f'Refusing to overwrite {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(payload)
    with gzip.open(target, 'rt') as stream:
        episodes = json.load(stream)['episodes']
    if len({str(e['episode_id']) for e in episodes}) != len(episodes):
        raise ValueError('val_seen episode IDs are not unique')
    drawn, chosen = select(episodes)
    digest = sha256(target)
    dev = manifest(chosen, digest, f'{SCENES} scenes drawn with random.Random({SEED}).sample from the sorted '
                   f'val_seen scenes; all their episodes in numeric order, a seeded subsample of '
                   f'{MAX_EPISODES} if more (SV record)')
    first = {}
    for item in chosen:
        first.setdefault(scene_name(item['scene_id']), item)
    smoke = manifest([first[name] for name in drawn if name in first], digest,
                     'first development episode of each drawn scene; engineering checks only, never interpreted')
    write_fixed(args.manifest_dir / 'sv_dev.json', json.dumps(dev, indent=2, ensure_ascii=False) + '\n')
    write_fixed(args.manifest_dir / 'sv_dev_smoke.json', json.dumps(smoke, indent=2, ensure_ascii=False) + '\n')
    write_fixed(args.scenes_out, ''.join(name + '\n' for name in drawn))
    print(json.dumps({'annotation': str(target), 'annotation_sha256': digest, 'val_seen_episodes': len(episodes),
                      'val_seen_scenes': len({scene_name(e['scene_id']) for e in episodes}), 'drawn_scenes': drawn,
                      'dev_episodes': len(chosen), 'scene_counts': dev['scene_counts'],
                      'manifests': {name: sha256(args.manifest_dir / f'{name}.json')
                                    for name in ('sv_dev', 'sv_dev_smoke')}}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
