#!/usr/bin/env python3
"""Capture local versions, source diffs, and artifact hashes without credentials."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()


def command(args, cwd=None):
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    return {'exit_code': result.returncode, 'stdout': result.stdout.strip(), 'stderr': result.stderr.strip()}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = {'captured_at': datetime.datetime.now().astimezone().isoformat(),
              'project_root': str(ROOT), 'python_executable': sys.executable,
              'source': {}, 'artifacts': {}, 'hardware': {}, 'cache_paths': {}}
    for name in ('StreamVLN', 'habitat-lab'):
        directory = ROOT / 'src' / name
        diff = subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=directory)
        path = ROOT / 'docs' / (name.lower() + '.patch')
        path.write_bytes(diff)
        report['source'][name] = {
            'remote': command(['git', 'remote', 'get-url', 'origin'], directory)['stdout'],
            'commit': command(['git', 'rev-parse', 'HEAD'], directory)['stdout'],
            'patch': str(path), 'patch_sha256': sha(path)}
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout
    (ROOT / 'configs/pip-freeze.txt').write_text(freeze)
    for pattern in ('configs/*.txt', 'configs/*.yaml', 'configs/*.yml', 'configs/manifests/*.json', 'scripts/*.py', 'scripts/*.sh', 'tests/*.py'):
        for path in sorted(ROOT.glob(pattern)):
            report['artifacts'][str(path.relative_to(ROOT))] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    for name in ('task_prompt.md', 'host_initial.json', 'data_inventory.json', 'data_validation.json',
                 'model_inventory.json', 'model_integrity.json', 'model_tokenizer_compatibility.json'):
        path = ROOT / 'docs' / name
        if path.is_file():
            report['artifacts'][str(path.relative_to(ROOT))] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    for name in ('outputs/environment_check.json', 'outputs/model_smoke_gpu0/summary.json',
                 'outputs/model_smoke_gpu1/summary.json', 'outputs/public_navigation_diagnostic/result.json',
                 'outputs/benchmark_status.json', 'outputs/r2r_full_preflight/preflight.json',
                 'outputs/demos/index.json', 'docs/eval_harness_test.json'):
        path = ROOT / name
        if path.is_file():
            report['artifacts'][name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    for key in ('VLN_ENV_PREFIX', 'CONDA_PKGS_DIRS', 'PIP_CACHE_DIR', 'HF_HOME', 'HF_HUB_CACHE',
                'TORCH_HOME', 'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TMPDIR'):
        report['cache_paths'][key] = os.environ.get(key)
    commands = {
        'nvidia_smi': ['nvidia-smi', '--query-gpu=index,name,uuid,pci.bus_id,driver_version,memory.total,memory.free', '--format=csv'],
        'disk': ['df', '-h', '/', str(ROOT)], 'memory': ['free', '-h'], 'cpu_threads': ['nproc'],
        'pip_check': [sys.executable, '-m', 'pip', 'check'],
        'nvcc': ['/usr/local/cuda-11.8/bin/nvcc', '--version'],
        'gcc': ['/usr/bin/gcc', '--version'], 'g++': ['/usr/bin/g++', '--version']}
    for key, args in commands.items():
        report['hardware'][key] = command(args)
    path = ROOT / 'docs/provenance.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(path)


if __name__ == '__main__':
    main()
