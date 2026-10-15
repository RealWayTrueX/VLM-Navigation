#!/usr/bin/env python3
"""Prepare the official public HM3D example and matching LangMap annotations.

Standalone Python 3.8+, standard library only. Run on a login node for data
preparation; rendering remains a Slurm GPU task. Uses only publicly published
official examples; no API credentials or full-dataset access is requested.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request

SCENE = '00861-GLAQ4DNUx5U'
REVISION = '9b74d5aa58e371c9bc16b2ccb64748cddf9bf1c6'
DATASET_REVISION = 'b6683a38d5ed441114cd62bc6426948b3d07a53f'
MEDIA = 'https://media.githubusercontent.com/media/matterport/habitat-matterport-3dresearch/' + REVISION + '/example/'
RAW = 'https://raw.githubusercontent.com/matterport/habitat-matterport-3dresearch/' + REVISION + '/example/'
ARCHIVES = (
    ('hm3d-example-habitat-v0.2.tar', MEDIA,
     'bbafcfb13e84f404e95fb99022f0d6702571be795f3f711ad396d0bae5b33ef7', 161792000,
     (SCENE + '/GLAQ4DNUx5U.basis.glb', SCENE + '/GLAQ4DNUx5U.basis.navmesh')),
    ('hm3d-example-semantic-annots-v0.2.tar', MEDIA,
     '3d7a1bfeeba7da3757dfa46383af77fe497813de80d931d072cbba18a979a48c', 62955520,
     (SCENE + '/GLAQ4DNUx5U.semantic.txt', SCENE + '/GLAQ4DNUx5U.semantic.glb')),
    ('hm3d-example-semantic-configs-v0.2.tar', RAW,
     '7fb824cf53d39511165cebff9954573939da90e5a3119b78b546827f6f1f5b84', 30720,
     ('hm3d_annotated_example_basis.scene_dataset_config.json',)),
)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def inside(path, root):
    try:
        path.resolve().relative_to(root)
    except ValueError:
        raise ValueError('Derived output path escapes the runtime root: ' + str(path))
    return path


def fetch(url, target, expected, root, size=None):
    inside(target, root)
    if target.exists():
        if digest(target) != expected or (size is not None and target.stat().st_size != size):
            raise ValueError('Existing file differs; preserved: ' + str(target))
        print('VERIFIED EXISTING:', target.name, flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = inside(target.with_name(target.name + '.incomplete'), root)
    print('DOWNLOAD:', target.name, flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'LangMap-public-example-preparation'})
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)
    if digest(temporary) != expected or (size is not None and temporary.stat().st_size != size):
        raise ValueError('Downloaded file failed checksum/size validation: ' + target.name)
    temporary.replace(target)
    print('VERIFIED DOWNLOAD:', target.name, flush=True)


def extract_selected(archive, names, destination, root):
    records = []
    with tarfile.open(str(archive), 'r:') as package:
        for name in names:
            member = package.getmember(name)
            if not member.isfile():
                raise ValueError('Expected a regular archive member: ' + name)
            target = inside(destination / name, root)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = inside(target.with_name(target.name + '.incomplete'), root)
            with package.extractfile(member) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            extracted_hash = digest(temporary)
            if target.exists():
                if digest(target) != extracted_hash:
                    raise ValueError('Existing scene file differs; preserved: ' + str(target))
                temporary.unlink()
                print('VERIFIED EXISTING MEMBER:', name, flush=True)
            else:
                temporary.replace(target)
                print('EXTRACTED:', name, flush=True)
            records.append({'path': name, 'bytes': member.size, 'sha256': extracted_hash})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', default=os.environ.get('VLN_LANGMAP_RUNTIME_ROOT', os.environ.get('VLN_HPC_ROOT')))
    args = parser.parse_args()
    if not args.runtime_root:
        parser.error('Pass --runtime-root or set VLN_LANGMAP_RUNTIME_ROOT')
    root = Path(args.runtime_root).expanduser().resolve()
    if root == Path(root.anchor):
        parser.error('runtime-root must be a dedicated project directory')
    repository = Path(__file__).resolve().parents[1]
    if root == repository or repository in root.parents:
        parser.error('Store runtime data outside the code repository')
    cache = inside(root / 'cache/langmap-public-example', root)
    scenes = inside(root / 'data/hm3d/val', root)
    sources, assets = [], []
    for filename, base, expected, size, members in ARCHIVES:
        archive = cache / filename
        fetch(base + filename, archive, expected, root, size)
        assets.extend(extract_selected(archive, members, scenes, root))
        sources.append({'name': filename, 'url': base + filename,
                        'sha256': expected, 'bytes': size})
    annotation = inside(root / 'data/LangMap/annotations' / (SCENE + '.json.gz'), root)
    annotation_hash = '63771483ef3da937c34b0696e5e47181f0076dd1be83dd0b9848782be90e8bc9'
    annotation_url = ('https://huggingface.co/datasets/bo-miao/LangMap/resolve/' +
                      DATASET_REVISION + '/annotations/' + SCENE + '.json.gz')
    fetch(annotation_url, annotation, annotation_hash, root)
    report = {'scene': SCENE, 'example_repository_commit': REVISION,
              'langmap_dataset_revision': DATASET_REVISION,
              'archive_sources': sources, 'extracted_assets': assets,
              'annotation_sha256': annotation_hash,
              'scope': 'official public example preparation only; rendering and navigation not executed'}
    report_path = inside(cache / 'prepared_example.json', root)
    payload = json.dumps(report, indent=2) + '\n'
    if report_path.exists():
        if report_path.read_text(encoding='utf-8') != payload:
            raise ValueError('Existing preparation report differs; preserved: ' + str(report_path))
    else:
        report_path.write_text(payload, encoding='utf-8')
    print('PUBLIC_EXAMPLE_READY:', SCENE, flush=True)
    print('SCENES_ROOT:', scenes, flush=True)
    print('ANNOTATION:', annotation, flush=True)
    print('REPORT:', report_path, flush=True)


if __name__ == '__main__':
    main()
