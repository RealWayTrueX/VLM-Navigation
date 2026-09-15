#!/usr/bin/env python3
"""Fetch official v1-3 annotations and create immutable evaluation manifests.

Scene files are never downloaded here: MP3D requires the user's own authorized
access. Only requested scene paths are checked, without filesystem scanning.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import urllib.request
import zipfile

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
SOURCE_PAGE = 'https://jacobkrantz.github.io/vlnce/data'
SOURCE_URL = 'https://drive.usercontent.google.com/download?id=1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm&export=download&confirm=t'
SEED = 20260915

def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = json.dumps(obj, indent=2, ensure_ascii=False) + '\n'
    if path.exists() and path.read_text() != value:
        raise FileExistsError(f'Refusing to change existing fixed file: {path}')
    path.write_text(value)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenes-dir', type=Path, default=ROOT / 'data/scene_datasets')
    args = parser.parse_args()
    archive = ROOT / 'data/archives/R2R_VLNCE_v1-3.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix('.zip.incomplete')
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output, 8 << 20)
        if not zipfile.is_zipfile(temporary):
            raise ValueError('Google Drive did not return a ZIP archive')
        temporary.replace(archive)
    target = ROOT / 'data/datasets/r2r/val_unseen/val_unseen.json.gz'
    with zipfile.ZipFile(archive) as package:
        bad = package.testzip()
        if bad is not None:
            raise ValueError(f'ZIP CRC failure: {bad}')
        members = package.namelist()
        selected = [name for name in members if name.endswith('/val_unseen/val_unseen.json.gz')]
        assert len(selected) == 1, selected
        payload = package.read(selected[0])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError(f'Refusing to overwrite {target}')
        target.write_bytes(payload)
    with gzip.open(target, 'rt') as handle:
        data = json.load(handle)
    episodes = data['episodes']
    assert len(episodes) == 1839
    scenes = sorted({item['scene_id'] for item in episodes})
    assert len(scenes) == 11
    assert len({str(item['episode_id']) for item in episodes}) == len(episodes)
    def entry(item):
        result = {'scene_id': item['scene_id'], 'episode_id': str(item['episode_id'])}
        if 'instruction_id' in item:
            result['instruction_id'] = item['instruction_id']
        return result
    # Choose all subsets before seeing any model outcomes. A scene-stratified
    # round robin ensures all 11 scenes occur in both 20- and 200-episode sets.
    # This deliberate balanced pilot is not an unbiased estimate of full SR.
    rng = random.Random(SEED)
    by_scene = collections.defaultdict(list)
    for item in sorted(episodes, key=lambda x: int(x['episode_id'])):
        by_scene[item['scene_id']].append(item)
    for scene in scenes:
        rng.shuffle(by_scene[scene])
    scene_order = list(scenes)
    rng.shuffle(scene_order)
    chosen = []
    for offset in range(max(map(len, by_scene.values()))):
        for scene in scene_order:
            if offset < len(by_scene[scene]):
                chosen.append(by_scene[scene][offset])
    manifests = {}
    for name, count in [('1', 1), ('20', 20), ('200', 200), ('full', len(episodes))]:
        picked = chosen[:count] if name != 'full' else sorted(episodes, key=lambda x: int(x['episode_id']))
        manifest = dict(dataset='R2R_VLNCE_v1-3', split='val_unseen', seed=SEED,
                        selection='sorted episodes, seeded per-scene shuffle, seeded scene order, round robin; full uses numeric episode order',
                        annotation_sha256=sha256(target), expected_episodes=count,
                        scene_counts=dict(sorted(collections.Counter(x['scene_id'] for x in picked).items())),
                        episodes=[entry(item) for item in picked])
        path = ROOT / 'configs/manifests' / (name + '.json')
        write_json(path, manifest)
        manifests[name] = dict(path=str(path), sha256=sha256(path), episodes=count, scenes=len(manifest['scene_counts']))
    config = (ROOT / 'src/StreamVLN/config/vln_r2r.yaml').read_text()
    config = config.replace('split: val_seen', 'split: val_unseen').replace('scenes_dir: data/scene_datasets/', 'scenes_dir: ' + str(ROOT / 'data/scene_datasets') + '/').replace('data_path: data/datasets/r2r/{split}/{split}.json.gz', 'data_path: ' + str(ROOT / 'data/datasets/r2r/{split}/{split}.json.gz'))
    config_path = ROOT / 'configs/vln_r2r.yaml'
    if config_path.exists() and config_path.read_text() != config + '\n':
        raise FileExistsError(f'Refusing to change existing config: {config_path}')
    config_path.write_text(config + '\n')
    scene_paths = [{'scene_id': scene, 'glb': str(args.scenes_dir / scene), 'present': (args.scenes_dir / scene).is_file(), 'navmesh': str((args.scenes_dir / scene).with_suffix('.navmesh')), 'navmesh_present': (args.scenes_dir / scene).with_suffix('.navmesh').is_file()} for scene in scenes]
    report = dict(dataset='R2R_VLNCE_v1-3', source_page=SOURCE_PAGE, source_url=SOURCE_URL,
                  archive=dict(path=str(archive), bytes=archive.stat().st_size, sha256=sha256(archive), zip_crc_verified=True, members=members),
                  annotation=dict(path=str(target), bytes=target.stat().st_size, sha256=sha256(target), episodes=len(episodes), scenes=len(scenes), episode_ids_unique=True, episode_fields=sorted(episodes[0]), instruction_fields=sorted(episodes[0]['instruction']), instruction_vocab_size=data['instruction_vocab'].get('num_vocab')),
                  auxiliary_files=dict(gt_required=False, glove_required=False, reason='Locked StreamVLN R2R config uses Habitat R2RVLN-v1 and distance_to_goal/success/spl/oracle measures; its active loader reads annotation instruction_vocab only. GT/embeddings are not referenced by active evaluation. Raw v1-3 annotations are sufficient; no preprocessed training/envdrop archive was downloaded.'),
                  manifests=manifests, scenes=scene_paths,
                  mp3d_status='available' if all(x['present'] for x in scene_paths) else 'blocked_pending_user_authorized_scene_path')
    # Availability is intentionally refreshable; fixed manifests above are not.
    (ROOT / 'docs/data_inventory.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ['annotation', 'manifests', 'mp3d_status']}, indent=2), flush=True)

if __name__ == '__main__':
    main()
