#!/usr/bin/env python3
"""Fetch pinned upstream code into the private runtime; preserve existing edits.

When the evaluation patch changes, an existing checkout carrying an older,
recorded patch is upgraded only with --upgrade-patch: the exact older patch is
reversed (git apply is all-or-nothing) and the current patch applied. Unknown
edits are never reset; if the current patch cannot be applied afterwards, the
older patch is restored and the command fails.
"""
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


def applied(target, patch):
    return git(target, 'apply', '--reverse', '--check', str(patch), check=False).returncode == 0


def sync_patch(target, patch, previous=(), check_only=False, upgrade=False):
    """Return 'current', 'applied' or 'upgraded'; raise when action is required but not allowed."""
    # git -C resolves relative patch paths against the checkout, so pin them first.
    patch, previous = Path(patch).resolve(), [Path(path).resolve() for path in previous]
    if applied(target, patch):
        return 'current'
    older = [path for path in previous if applied(target, path)]
    if older:
        if check_only or not upgrade:
            raise RuntimeError(f'An older evaluation patch ({Path(older[-1]).name}) is applied; '
                               'run python scripts/bootstrap_legacy.py --upgrade-patch')
        git(target, 'apply', '--reverse', str(older[-1]))
        if git(target, 'apply', '--check', str(patch), check=False).returncode:
            git(target, 'apply', str(older[-1]))
            raise RuntimeError('Current patch does not apply after reversing the older patch; '
                               'older patch restored, checkout otherwise unchanged')
        git(target, 'apply', str(patch))
        return 'upgraded'
    if check_only:
        raise RuntimeError('Required evaluation patch is not applied')
    # apply --check refuses overlapping edits; never reset a checkout.
    git(target, 'apply', '--check', str(patch))
    git(target, 'apply', str(patch))
    return 'applied'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runtime-root', default=os.environ.get('VLN_RUNTIME_ROOT'))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--upgrade-patch', action='store_true',
                        help='Replace a recorded older evaluation patch with the current one')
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
            state = sync_patch(target, BUNDLE / spec['patch'],
                               [BUNDLE / path for path in spec.get('previous_patches', [])],
                               check_only=args.check_only, upgrade=args.upgrade_patch)
            print(f'{name}: evaluation patch {state}')
    print('Pinned upstream sources and evaluation patch verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
