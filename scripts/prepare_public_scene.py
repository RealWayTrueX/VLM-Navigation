#!/usr/bin/env python3
"""Fetch and verify the small official Habitat diagnostic scene archive."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request
import zipfile

SOURCE = 'https://dl.fbaipublicfiles.com/habitat/habitat-test-scenes_v1.0.zip'
# Hash of the official archive used in the initial deployment, not a vendor signature.
SHA256 = '072c053c00d8e49132e48837eea38f8b6cd19e3079c40fd705ffef12347d7302'
FILES = {
    'skokloster-castle.glb': 'b14e29e17f5e31d86a1002eefd77b7d345b265006481739ae480a847e6623f56',
    'skokloster-castle.navmesh': '1a9a5bd123af8001f0ea2c5c8d326cb3fd39808ca771fc766856af8f0772391d',
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', default=os.environ.get('VLN_RUNTIME_ROOT'))
    args = parser.parse_args()
    if not args.runtime_root:
        parser.error('Set VLN_RUNTIME_ROOT or pass --runtime-root')
    root = Path(args.runtime_root).expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    if root == repo or repo in root.parents:
        parser.error('Store scenes outside the publishable repository')
    folder = root / 'data/public'
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / 'habitat-test-scenes_v1.0.zip'
    if not archive.exists():
        temporary = archive.with_suffix('.zip.incomplete')
        with urllib.request.urlopen(SOURCE, timeout=60) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output)
        if sha(temporary) != SHA256:
            raise ValueError('Official archive differs from the pinned diagnostic artifact')
        temporary.rename(archive)
    if sha(archive) != SHA256:
        raise ValueError('Existing archive failed SHA256 verification')
    target = folder / 'habitat-test-scenes_v1.0'
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for name, expected in FILES.items():
            members = [item for item in package.namelist() if Path(item).name == name]
            if len(members) != 1:
                raise ValueError('Missing or ambiguous scene archive member')
            payload = package.read(members[0])
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError('Scene member failed SHA256 verification: ' + name)
            dest = target / name
            if dest.exists() and sha(dest) != expected:
                raise FileExistsError('Existing scene differs; file preserved: ' + name)
            if not dest.exists():
                dest.write_bytes(payload)
    print('Public diagnostic scene and original navmesh verified; no R2R benchmark data downloaded.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
