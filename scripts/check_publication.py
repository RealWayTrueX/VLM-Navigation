#!/usr/bin/env python3
"""Review publish candidates, the complete Git index, or reachable Git history.

Only filenames and rule names are printed; matched secret values are never
echoed. This conservative local check is a guardrail, not a secret detector
with complete coverage. Review public documents before publishing.
"""
import argparse
import hashlib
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
# Only these reviewed, byte-identical files (research demos, the course presentation) may cross the binary/size
# boundary. Keep old entries when adding a new reviewed version so history can
# still be checked: a file reviewed in several versions maps to a list of (size, SHA-256)
# pairs. A filename or a user-editable manifest alone is not approval.
REVIEWED_VIDEOS = {
    'doc/demos/2026-09-16/01_episode_433_QUCTc6BB5sX_step_limit.mp4': (11121120, '9030f5ad787c2a8d3fd04f458d130f1c306637d42968dc15a9c0d0e1c5aad532'),
    'doc/demos/2026-09-16/02_episode_495_2azQ1b91cZZ_stop_outside_success_region.mp4': (5618557, 'b11ba5bd34d5981532250beb2c3ad3d56500e9bec493f9c0fb5a87f8f647ac91'),
    'doc/demos/2026-09-16/03_episode_1460_2azQ1b91cZZ_success.mp4': (5654940, '600e36912795d0e10360dd7903e7bbb7e8900fb201b2437d6fecc31c66b23ee0'),
    'doc/demos/2026-09-16/04_episode_211_EU6Fwq7SyZv_stop_outside_success_region.mp4': (9455984, 'a156d21ec2a1576294636f92caf02ea6298c9840bd2ea484dea6182bd8358329'),
    'doc/demos/2026-09-16/05_episode_730_8194nk5LbLH_stop_outside_success_region.mp4': (8567170, 'f82d14691f71fd1f7b36ee3da41a351b620b32bb4e230a0d845142628b3475a7'),
    'doc/demos/2026-09-16/06_episode_1121_TbHJrupSAjP_stop_outside_success_region.mp4': (6493120, 'c5bba2abc1deb63acf6ffac292bc11143e3f96581827c80859fbf2fccc456cff'),
    'doc/demos/2026-09-16/07_episode_47_X7HyMhZNoso_stop_outside_success_region.mp4': (9200669, '6230c4213ecf254b56939dfbc369ff28275b298a6a1eb0de6628b7aacd3aa7e1'),
    'doc/demos/2026-09-16/08_episode_1590_Z6MFQCViBuw_stop_outside_success_region.mp4': (5538924, 'a0ae4d88d75c92f6fccb10dcc6f1757691b2ca00d63a2360ae70338596ed9680'),
    # Already reviewed on online-debug; history scanning includes that ref too.
    'doc/demos/2026-10-11_g1_memory_probe_20/01_2azQ1b91cZZ_ep495_uniform_vs_none_vs_foreign.mp4': (9766804, '81c4296f78fcc8e843ff5ff03005006fa2c5a3e5f45e9169fdc9bbb16da9d211'),
    'doc/demos/2026-10-11_g1_memory_probe_20/02_QUCTc6BB5sX_ep1421_uniform_vs_none_vs_foreign.mp4': (7634443, '4d09a5a59d7d411c0c241e4f807677622afe5e7042efcd16abc66d6ac1ed5601'),
    'doc/demos/2026-10-11_g1_memory_probe_20/03_oLBMNvg9in8_ep1736_uniform_vs_none_vs_foreign.mp4': (13207810, '10347a2bb1f223a8348b9c4bc07c0b17c478f4189ff0a0c1600cd43a83634b21'),
    'doc/demos/2026-10-11_g1_memory_probe_20/04_x8F5xyUWy9e_ep555_uniform_vs_none_vs_foreign.mp4': (7304248, '937fceaa3c53589c83aa10966bf2d061306f2bc87f50dfedf11caf2cf148eae3'),
    'doc/demos/2026-10-11_g1_memory_probe_20/05_zsNo4HB9uLZ_ep367_uniform_vs_none_vs_foreign.mp4': (2269040, '2aba9af366bb116762f5fa237b2afcb9607cc29ecdba2318229d77306ba94159'),
    'doc/demos/2026-10-11_g1_memory_probe_20/06_zsNo4HB9uLZ_ep53_uniform_vs_none_vs_foreign.mp4': (6809039, '1f8c1a5b221bd91d5b0b35bd8dfbd9d36bcdede08b2c83a37598290565045a6a'),
    # The course presentation: no machine paths, accounts or private data in its slides or notes. Reviewed
    # 2026-11-03, again 2026-11-04 after its update to the three-round final system, 2026-11-13 after its
    # redesign around the report's figures, and 2026-11-17 after it took over the explanatory slides of the
    # 9 November progress report; the last two versions embed video 01 of doc/demos/2026-11-10_r2r_final_system
    # unchanged (compared byte for byte).
    'doc/presentation/From_Goal_Verification_to_Learning_from_Mistakes.pptx': [
        (238875, 'f07f51279b468645b8e746611cbac781ba54dd277b44fb2c89b59ff78543b7b5'),
        (239255, '0f624efa4797d3c38c46397946e261b79156b0a3b8893074ddaae0ec1dc9c75d'),
        (244379, '7efb1480562f876beeb31ee9e12d5810304a66a307ba9b50cbd0458a36fb1325'),
        (6073441, 'f1086e425b855c0c5d93b08f859c75a8671d7daaae371a24b79b444361d63905'),
        (6622808, 'e950013e54f45d2d7ac000407268cb57084de472682370906c96cb830debb565'),
    ],
    # Final system on R2R-CE, side by side (reviewed 2026-11-10: full decode, contact sheet).
    'doc/demos/2026-11-10_r2r_final_system/01_QUCTc6BB5sX_ep97_baseline_vs_finetuned_vs_modules.mp4': (2721115, 'fb2d64b71f328232f25417e784107d93831cd34367caaf562aee7f9c3c63cdd7'),
    'doc/demos/2026-11-10_r2r_final_system/02_QUCTc6BB5sX_ep149_baseline_vs_finetuned_vs_modules.mp4': (9029068, '22e43574a2293f4992e6f48cced9a83417e1e909bfab02f12ccbb756c55363a1'),
    'doc/demos/2026-11-10_r2r_final_system/03_2azQ1b91cZZ_ep158_baseline_vs_finetuned_vs_modules.mp4': (2881386, '40830c2c6441cdf967dae6eee5094eb4e81f0eaa193038e7876c689670a92ffa'),
    'doc/demos/2026-11-10_r2r_final_system/04_QUCTc6BB5sX_ep209_baseline_vs_finetuned_vs_modules.mp4': (4626980, 'e4202c2ef211c6972351e94290a8bf84fbeecc8e07537643bf9ac90c5f8963a1'),
    'doc/demos/2026-11-10_r2r_final_system/05_zsNo4HB9uLZ_ep14_baseline_vs_finetuned_vs_modules.mp4': (2226826, '5c5754cb62c9fc579ee4c4dcd29ca196c77b4976081403a531e1af9aac9801d9'),
    'doc/demos/2026-11-10_r2r_final_system/06_QUCTc6BB5sX_ep51_baseline_vs_finetuned_vs_modules.mp4': (9506343, '5eec6b72a32c54c297b7c891b77e08dfe3d1a14d6fe588477198eb977ee5b841'),
    'doc/demos/2026-11-12_rxr_transfer/01_oLBMNvg9in8_ep484_baseline_vs_finetuned_vs_modules.mp4': (2439660, '5ea8f9ca68a5c6e6b551219e3011ad6d98a0005d58c665523298424fb42d9442'),
    'doc/demos/2026-11-12_rxr_transfer/02_TbHJrupSAjP_ep487_baseline_vs_finetuned_vs_modules.mp4': (7455231, '488bd5e47db5a9f6fc8b10e663187c031dbdc207f895433fc9f3b34da6cbee7a'),
    'doc/demos/2026-11-12_rxr_transfer/03_2azQ1b91cZZ_ep1809_baseline_vs_finetuned_vs_modules.mp4': (6333080, 'eb27745847fedcb98ca93d53383914fe6fc058b14f2c888b3cef78c0034c793a'),
    'doc/demos/2026-11-12_rxr_transfer/04_QUCTc6BB5sX_ep187_baseline_vs_finetuned_vs_modules.mp4': (4614542, '308ceb9ef2010f9aa1dd0fde0f1ac9a47258282029f5f2511b5460f8a32cb4f4'),
    'doc/demos/2026-11-12_rxr_transfer/05_Z6MFQCViBuw_ep28_baseline_vs_finetuned_vs_modules.mp4': (4440182, '0928398193e81531891e5773c04b38c5a2bf1fd229ec1f5b57957407c5700156'),
    'doc/demos/2026-11-12_rxr_transfer/06_TbHJrupSAjP_ep72_baseline_vs_finetuned_vs_modules.mp4': (16997402, 'cf0eb89385ee5ff3a5794e69946ff29c3fa5805922fd8e155bc56acc1ae24c09'),
}


def reviewed_versions(name):
    """The reviewed (size, SHA-256) pairs of a path: one pair, or a list for a file reviewed in several versions."""
    entry = REVIEWED_VIDEOS.get(name)
    if entry is None:
        return []
    return list(entry) if isinstance(entry, list) else [entry]


def read_limit(name):
    versions = reviewed_versions(name)
    return max(size for size, _ in versions) if versions else MAX_BYTES


def inspect_blob(name, data, mode='100644'):
    issues = []
    path = PurePosixPath(name)
    parts = path.parts
    versions = reviewed_versions(name)
    reviewed_video = bool(versions)
    if not parts or (len(parts) == 1 and name not in ROOT_FILES) or (len(parts) > 1 and parts[0] not in ROOT_DIRS):
        issues.append('unapproved_partition')
    if (any(part in PRIVATE_PARTS for part in parts)
            or name.startswith('configs/local/')
            or (path.suffix.lower() in PRIVATE_SUFFIXES and not reviewed_video)
            or path.name.startswith(('.env', 'id_rsa', 'id_ed25519'))
            or path.name.endswith(('local.json', 'local.yaml', 'local.yml'))
            or path.name in {'pip-freeze.txt', 'conda-explicit.txt'}):
        issues.append('private_or_runtime_file')
    if mode in {'120000', '160000'}:
        issues.append('symlink_or_embedded_repository')
    if reviewed_video:
        if mode != '100644':
            issues.append('reviewed_video_requires_regular_file')
        if (len(data), hashlib.sha256(data).hexdigest()) not in versions:
            issues.append('reviewed_video_content_mismatch')
        return sorted(set(issues))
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
                    yield name, '100644', handle.read(read_limit(name) + 1)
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
            elif int(git(root, 'cat-file', '-s', blob)) > read_limit(name):
                # Reject a large model/blob without loading it into process RAM.
                data = b'x' * (read_limit(name) + 1)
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
