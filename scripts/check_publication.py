#!/usr/bin/env python3
"""Review publish candidates, the complete Git index, or reachable Git history.

Only filenames and rule names are printed; matched secret values are never
echoed. This conservative local check is a guardrail, not a secret detector
with complete coverage. Review public documents before publishing.
"""
import argparse
import ipaddress
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT_FILES = {'.gitignore', '.gitattributes', 'README.md', 'CONTRIBUTING.md',
              'SECURITY.md', 'THIRD_PARTY.md', 'pyproject.toml'}
ROOT_DIRS = {'src', 'scripts', 'tests', 'configs', 'examples', 'integrations',
             'doc', '.github', '.githooks'}
PRIVATE_PARTS = {'.local', 'internal', 'private', 'secrets', 'credentials', 'data', 'weights',
                 'cache', 'envs', 'outputs', 'logs', 'tmp', 'vendor', '__pycache__',
                 'node_modules', '.venv'}
PRIVATE_SUFFIXES = {'.pem', '.key', '.safetensors', '.pt', '.pth', '.ckpt', '.bin',
                    '.glb', '.navmesh', '.mp4', '.npz', '.zip', '.gz', '.tar', '.pyc'}
RULES = {
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    'provider_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{16,})\b'),
    'credential_in_url': re.compile(r'https?://[^\s/@:]+:[^\s/@]+@'),
    'machine_home_path': re.compile(r'/(?:home|Users)/[A-Za-z0-9_.-]+'),
    'machine_mount_path': re.compile(r'/mnt/[A-Za-z0-9_.-]+'),
    'assigned_secret': re.compile(r'''(?i)(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|client[_-]?secret)['"]?\s*[:=]\s*['"](?!\$|<|YOUR_|REPLACE_|example|placeholder)[A-Za-z0-9_+/=.-]{12,}['"]'''),
    'signed_download_url': re.compile(r'(?i)[?&](?:x-amz-signature|x-goog-signature|sig|access_token|token)=[A-Za-z0-9%+/_.=-]{12,}'),
}
IPV4 = re.compile(r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])')
MAX_BYTES = 1024 * 1024


def inspect_blob(name, data, mode='100644'):
    issues = []
    path = PurePosixPath(name)
    parts = path.parts
    if not parts or (len(parts) == 1 and name not in ROOT_FILES) or (len(parts) > 1 and parts[0] not in ROOT_DIRS):
        issues.append('unapproved_partition')
    if (any(part in PRIVATE_PARTS for part in parts)
            or name.startswith('configs/local/')
            or path.suffix.lower() in PRIVATE_SUFFIXES
            or path.name.startswith(('.env', 'id_rsa', 'id_ed25519'))
            or path.name.endswith(('local.json', 'local.yaml', 'local.yml'))
            or path.name in {'pip-freeze.txt', 'conda-explicit.txt'}):
        issues.append('private_or_runtime_file')
    if mode in {'120000', '160000'}:
        issues.append('symlink_or_embedded_repository')
    if len(data) > MAX_BYTES:
        issues.append('file_over_1_MiB')
    try:
        content = data.decode('utf-8')
    except UnicodeDecodeError:
        return issues + ['unreviewed_binary']
    if '\x00' in content:
        issues.append('unreviewed_binary')
    for rule, regex in RULES.items():
        if regex.search(content):
            issues.append(rule)
    for candidate in IPV4.findall(content):
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if not address.is_global:
            issues.append('nonpublic_network_address')
            break
    return sorted(set(issues))


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def index_entries(root, ref=None):
    if ref:
        raw = git(root, 'ls-tree', '-r', '-z', ref)
    else:
        raw = git(root, 'ls-files', '--stage', '-z')
    for row in raw.split(b'\0'):
        if not row:
            continue
        metadata, name = row.split(b'\t', 1)
        fields = metadata.decode().split()
        mode, blob = fields[0], fields[2] if ref else fields[1]
        yield name.decode(), mode, blob


def candidates(root, scope):
    if scope == 'worktree':
        names = git(root, 'ls-files', '--cached', '--others', '--exclude-standard', '-z')
        for name in sorted(set(names.decode().split('\0')) - {''}):
            path = root / name
            if path.is_symlink():
                yield name, '120000', b''
            elif path.is_file():
                with path.open('rb') as handle:
                    yield name, '100644', handle.read(MAX_BYTES + 1)
        return
    seen = set()
    refs = git(root, 'rev-list', '--all').decode().splitlines() if scope == 'history' else [None]
    for ref in refs:
        for name, mode, blob in index_entries(root, ref):
            identity = (name, mode, blob)
            if identity in seen:
                continue
            seen.add(identity)
            if mode == '160000':
                data = b''
            elif int(git(root, 'cat-file', '-s', blob)) > MAX_BYTES:
                # Reject a large model/blob without loading it into process RAM.
                data = b'x' * (MAX_BYTES + 1)
            else:
                data = git(root, 'cat-file', 'blob', blob)
            yield name, mode, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--staged', action='store_true', help='Inspect every file in the index, including previously committed files')
    scope.add_argument('--history', action='store_true', help='Inspect file blobs reachable from all local refs')
    args = parser.parse_args()
    mode = 'history' if args.history else 'staged' if args.staged else 'worktree'
    issues, count = [], 0
    try:
        for name, file_mode, data in candidates(args.repo.resolve(), mode):
            count += 1
            rules = inspect_blob(name, data, file_mode)
            if rules:
                issues.append({'file': name, 'rules': rules})
    except (OSError, subprocess.CalledProcessError) as exc:
        print(json.dumps({'scope': mode, 'passed': False, 'error_type': type(exc).__name__}))
        return 2
    passed = not issues and (count > 0 or mode == 'history')
    print(json.dumps({'scope': mode, 'scanned_files': count, 'passed': passed, 'issues': issues}, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
