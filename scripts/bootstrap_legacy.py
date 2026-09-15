#!/usr/bin/env python3
"""Fetch pinned upstream code into the private runtime; preserve existing edits."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

CODE = Path(__file__).resolve().parents[1]
BUNDLE = CODE / 'integrations/streamvln'


def git(path, *args, check=True):
    return subprocess.run(['git', '-C', str(path), *args], check=check,
                          capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', default=os.environ.get('VLN_RUNTIME_ROOT'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not args.runtime_root:
        parser.error('Set VLN_RUNTIME_ROOT or pass --runtime-root')
    root = Path(args.runtime_root).expanduser().resolve()
    if root == CODE or CODE in root.parents:
        parser.error('The legacy runtime must be outside the publishable repository')
    lock = json.loads((BUNDLE / 'upstream.lock.json').read_text())
    if not args.check_only:
        for name in ('src', 'configs', 'docs', 'logs', 'outputs', 'tmp', 'cache', 'data', 'weights', 'envs'):
            (root / name).mkdir(parents=True, exist_ok=True)
        for source in (BUNDLE / 'configs').iterdir():
            dest = root / 'configs' / source.name
            if dest.exists() and source.read_bytes() != dest.read_bytes():
                raise FileExistsError('Existing runtime configuration differs: ' + dest.name)
            if not dest.exists():
                shutil.copyfile(source, dest)
    for name, spec in lock.items():
        target = root / 'src' / name
        if not target.exists():
            if args.check_only:
                raise FileNotFoundError('Missing upstream checkout: ' + name)
            subprocess.run(['git', 'clone', '--no-checkout', spec['url'], str(target)], check=True)
            git(target, 'checkout', '--detach', spec['commit'])
        if git(target, 'rev-parse', 'HEAD').stdout.strip() != spec['commit']:
            raise RuntimeError('Pinned commit mismatch; existing checkout preserved: ' + name)
        if spec.get('patch'):
            patch = str(BUNDLE / spec['patch'])
            if git(target, 'apply', '--reverse', '--check', patch, check=False).returncode:
                if args.check_only:
                    raise RuntimeError('Required evaluation patch is not applied')
                # apply --check refuses overlapping edits; never reset a checkout.
                git(target, 'apply', '--check', patch)
                git(target, 'apply', patch)
    print('Pinned upstream sources and evaluation patch verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
