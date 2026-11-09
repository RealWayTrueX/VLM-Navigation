#!/usr/bin/env python3
"""Standard-library evaluation provenance, recovery, and strict launch preflight.

No simulator/model imports occur at module import time; tests use synthetic records.
"""
import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

# Sibling standard-library helper; callers may load this file by path only.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))
import memory_probe  # noqa: E402
import prompt_arms  # noqa: E402
import stop_gate  # noqa: E402
import lookback  # noqa: E402
import collision_recovery  # noqa: E402
import warmup  # noqa: E402
import mirror_ensemble  # noqa: E402

SCHEMA_VERSION = 1
DATASET = 'R2R_VLNCE_v1-3'
# RxR-CE val-unseen with English instructions (RxR record), converted to the R2R format by prepare_rxr.py.
RXR_DATASET = 'RxR_VLNCE_v0_en'
# Each dataset's annotation folder under data/datasets and its controlled Habitat config.
DATASET_FILES = {DATASET: ('r2r', 'configs/vln_r2r.yaml'), RXR_DATASET: ('rxr_en', 'configs/vln_rxr_en.yaml')}
# val_seen serves only the stop verifier's development episodes (SV record); results use val_unseen.
SPLITS = ('val_unseen', 'val_seen')
REQUIRED_METRICS = ('success', 'spl', 'oracle_success', 'distance_to_goal')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def canonical_scene(scene):
    # Habitat prepends scenes_dir; keep the dataset-relative filename in the key.
    scene = str(scene).replace('\\', '/')
    if '/mp3d/' in scene:
        return 'mp3d/' + scene.split('/mp3d/', 1)[1]
    return scene.removeprefix('data/scene_datasets/').removeprefix('./')


def episode_key(episode, dataset=DATASET, split='val_unseen'):
    instruction_id = episode.get('instruction_id')
    if instruction_id is None and isinstance(episode.get('instruction'), dict):
        instruction_id = episode['instruction'].get('instruction_id')
    return canonical_json([dataset, split, canonical_scene(episode['scene_id']),
                           str(episode['episode_id']),
                           None if instruction_id is None else str(instruction_id)])


def stable_seed(base_seed, key):
    return int.from_bytes(hashlib.sha256(f'{base_seed}\0{key}'.encode()).digest()[:4], 'big')


def scene_grouped_keys(keys):
    """Sort canonical scene names, retaining manifest order within each scene.

    Call only after rank assignment/recovery filtering. Stable sorting changes
    execution order without changing membership, identities, or episode seeds.
    """
    return sorted(keys, key=lambda key: json.loads(key)[2])


def annotation_path(root, split, dataset=DATASET):
    return Path(root) / f'data/datasets/{DATASET_FILES[dataset][0]}/{split}/{split}.json.gz'


def load_manifest(path):
    value = json.loads(Path(path).read_text())
    if isinstance(value, list):
        value = {'dataset': DATASET, 'split': 'val_unseen', 'episodes': value}
    if (value.get('dataset') not in DATASET_FILES or value.get('split') not in SPLITS
            or (value['dataset'] == RXR_DATASET and value['split'] != 'val_unseen')):
        raise ValueError('This baseline requires dataset R2R_VLNCE_v1-3 and split val_unseen '
                         '(val_seen for stop-verifier development), or RxR_VLNCE_v0_en and split val_unseen')
    rows = value['episodes']
    if not isinstance(rows, list):
        raise ValueError('Manifest episodes must be a list')
    if not rows:
        raise ValueError('Manifest is empty')
    keys = [episode_key(e, value['dataset'], value['split']) for e in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Manifest contains duplicate unique episode keys')
    return value, keys


def append_jsonl(path, row):
    """One writer per rank; preserve damaged trailing records as separate lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (canonical_json(row) + '\n').encode()
    with path.open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b'\n':
                stream.write(b'\n')
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def valid_completed(row, expected_fingerprint):
    if (row.get('status') != 'completed' or
            row.get('config_fingerprint') != expected_fingerprint or
            not row.get('episode_key') or not row.get('termination_reason')):
        return False
    metrics = row.get('metrics', {})
    for name in REQUIRED_METRICS:
        val = metrics.get(name)
        if not isinstance(val, (int, float)) or not math.isfinite(val):
            return False
    if metrics['success'] not in (0, 1) or metrics['oracle_success'] not in (0, 1):
        return False
    if not 0 <= metrics['spl'] <= 1 or metrics['distance_to_goal'] < 0:
        return False
    steps = row.get('steps')
    return (isinstance(steps, int) and steps >= 0 and
            isinstance(row.get('actions'), list) and len(row['actions']) == steps and
            all(a in (0, 1, 2, 3) for a in row['actions']) and
            isinstance(row.get('trajectory'), list) and len(row['trajectory']) == steps + 1 and
            isinstance(row.get('seed'), int) and bool(row.get('run_id')) and
            isinstance(row.get('episode_instruction'), str))


def read_records(run_dir, expected_fingerprint, expected_keys=None):
    """Invalid lines/configs never become completed recovery candidates."""
    rows, problems = [], []
    expected_keys = None if expected_keys is None else set(expected_keys)
    for path in sorted(Path(run_dir).glob('rank_*.jsonl')):
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('record must be object')
                    if row.get('config_fingerprint') != expected_fingerprint:
                        raise ValueError('fingerprint mismatch')
                    if row.get('status') not in ('started', 'completed', 'technical_error'):
                        raise ValueError('not an episode record')
                    key = row.get('episode_key')
                    if key != episode_key(row, row.get('dataset', DATASET), row.get('split', 'val_unseen')):
                        raise ValueError('episode key disagrees with identity fields')
                    if not key or (expected_keys is not None and key not in expected_keys):
                        raise ValueError('unexpected episode key')
                    if row['status'] == 'completed' and not valid_completed(row, expected_fingerprint):
                        raise ValueError('incomplete or invalid completed record')
                    if row['status'] == 'technical_error' and not row.get('error_type'):
                        raise ValueError('technical_error without type')
                    rows.append(row)
                except (ValueError, TypeError, KeyError) as exc:
                    problems.append({'file': path.name, 'line': number, 'reason': str(exc)})
    return rows, problems


def completed_keys(run_dir, expected_fingerprint, expected_keys=None):
    rows, _ = read_records(run_dir, expected_fingerprint, expected_keys)
    return {row['episode_key'] for row in rows if valid_completed(row, expected_fingerprint)}


def error_type(exc):
    text = str(exc).lower()
    if 'out of memory' in text or type(exc).__name__ == 'OutOfMemoryError':
        return 'cuda_oom' if 'cuda' in text or type(exc).__name__ == 'OutOfMemoryError' else 'host_oom'
    if isinstance(exc, FileNotFoundError):
        return 'missing_file'
    if 'egl' in text or 'render' in text:
        return 'render_error'
    if 'cuda' in text or 'nccl' in text:
        return 'cuda_error'
    return type(exc).__name__


def file_inventory(folder):
    """Snapshot identity + metadata checks; large-shard content hashes come from HF provenance."""
    folder = Path(folder)
    inventory = []
    for path in sorted(folder.iterdir()):
        if path.is_file():
            stat = path.stat()
            item = {'name': path.name, 'resolved': str(path.resolve()), 'bytes': stat.st_size,
                    'mtime_ns': stat.st_mtime_ns}
            if stat.st_size < 32 * 1024 * 1024:
                item['sha256'] = sha256_file(path)
            inventory.append(item)
    return inventory


def preflight(args):
    root = Path(args.project_root).resolve()
    manifest, keys = load_manifest(args.manifest)
    problems = []
    config = Path(args.config).resolve()
    model = Path(args.model).resolve()
    annotation = annotation_path(root, manifest['split'], manifest['dataset'])
    scenes_root = root / 'data/scene_datasets'
    missing_scenes = []
    for scene in sorted({canonical_scene(row['scene_id']) for row in manifest['episodes']}):
        glb = scenes_root / scene
        if not glb.is_file() or glb.stat().st_size < 20:
            missing_scenes.append(str(glb))
        else:
            with glb.open('rb') as stream:
                if stream.read(4) != b'glTF':
                    problems.append(f'Invalid glTF binary header: {glb}')
            # Do not silently generate a replacement navigation surface.
            navmesh = glb.with_suffix('.navmesh')
            if not navmesh.is_file() or navmesh.stat().st_size == 0:
                problems.append(f'Missing official navmesh: {navmesh}')
    if missing_scenes:
        problems.append('Missing MP3D scenes: ' + ', '.join(missing_scenes))
    if not annotation.is_file():
        problems.append(f'Missing annotation: {annotation}')
    else:
        with gzip.open(annotation, 'rt') as stream:
            data = json.load(stream)
        if manifest.get('annotation_sha256') and manifest['annotation_sha256'] != sha256_file(annotation):
            problems.append('Annotation SHA256 differs from the fixed manifest provenance')
        available = {episode_key(row, manifest['dataset'], manifest['split']) for row in data['episodes']}
        if set(keys) - available:
            problems.append('Manifest includes keys absent from the actual annotation')
    controlled = DATASET_FILES[manifest['dataset']][1]
    if config != (root / controlled).resolve():
        problems.append(f'Only the controlled {controlled} is accepted for {manifest["dataset"]} by this baseline wrapper')
    if not config.is_file():
        problems.append(f'Missing derived Habitat config: {config}')
    if not model.is_dir():
        problems.append(f'Missing local model directory: {model}')
    else:
        for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json'):
            if not (model / name).is_file():
                problems.append(f'Missing model companion: {model / name}')
        index_path = model / 'model.safetensors.index.json'
        if index_path.is_file():
            shards = set(json.loads(index_path.read_text())['weight_map'].values())
            for name in sorted(shards):
                shard = model / name
                if not shard.is_file() or shard.stat().st_size < 1024:
                    problems.append(f'Missing/incomplete model shard: {shard}')
    integrity_path = root / 'docs/model_integrity.json'
    if not integrity_path.is_file():
        problems.append('Model download has not produced docs/model_integrity.json yet')
    elif not json.loads(integrity_path.read_text()).get('complete'):
        problems.append('Model integrity report is not complete')
    if problems:
        report = {'status': 'blocked', 'checked_at': utc_now(), 'problems': problems,
                  'expected': len(keys), 'missing_scenes': missing_scenes}
        if args.report:
            atomic_json(args.report, report)
        print(json.dumps(report, indent=2))
        return 2
    report = {'status': 'file_preflight_passed', 'checked_at': utc_now(),
              'expected': len(keys), 'note': 'Runtime config/model/render checks remain required'}
    if args.report:
        atomic_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0


def gpu_hardware():
    """GPU models and compute capabilities on this host, so different hardware never shares a run."""
    try:
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap',
                                        '--format=csv,noheader'], text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted({row.strip() for row in rows.splitlines() if row.strip()})


def stable_model_integrity(report):
    """Model identity, excluding verification timing/order and diagnostic fields."""
    artifacts = []
    for item in report['artifacts']:
        role = item['role']
        repo, revision = report['repos'][role]
        artifacts.append({
            'role': role, 'filename': item['filename'], 'repo': repo,
            'revision': revision, 'bytes': item['bytes'], 'sha256': item['sha256'],
            'source_integrity_verified': item['source_integrity_verified']})
    return {'complete': report['complete'],
            'artifacts': sorted(artifacts, key=canonical_json)}


def gate_settings(args):
    """Stop-gate run parameters (SV record), as the evaluator checks them; None when the gate is off."""
    mode = getattr(args, 'stop_gate', stop_gate.DEFAULT_MODE)
    if mode == stop_gate.DEFAULT_MODE:
        return None
    settings = {'mode': mode, 'variant': args.gate_variant, 'suppress_steps': args.gate_suppress_steps,
                'max_rejections': args.gate_max_rejections, 'tau': args.gate_tau, 'unresolved': args.gate_unresolved}
    if mode == 'probe':  # the probe file and the high threshold come from the environment (SV2 extension 4)
        probe = stop_gate.load_probe(os.environ['VLN_PROBE_GATE'])
        settings.update(probe_sha256=probe['sha256'], probe_layer=probe['layer'],
                        probe_high=float(os.environ.get('VLN_PROBE_GATE_HIGH', '0.9')))
    return settings


def lookback_settings(args):
    """Look-back run parameters (SV2 record), as the evaluator checks them; None when it is off."""
    return lookback.settings(getattr(args, 'lookback', lookback.DEFAULT_MODE),
                             getattr(args, 'lookback_distance', 1.0), getattr(args, 'lookback_threshold', 0.2),
                             getattr(args, 'lookback_window', 2.0))


def recovery_settings(args):
    """Collision-recovery run parameters (SV2 record, extension 5); None when it is off."""
    return collision_recovery.settings(getattr(args, 'recovery', collision_recovery.DEFAULT_MODE),
                                       getattr(args, 'recovery_blocked', 4))


def warmup_settings(args):
    """Warm-up run parameters (SV2 record, extension 6); None when there is no warm-up."""
    return warmup.settings(getattr(args, 'warmup', warmup.DEFAULT_MODE))


def ensemble_settings(args):
    """Mirror-ensemble run parameters (SV2 record, extension 7); None when there is no ensemble."""
    return mirror_ensemble.settings(getattr(args, 'ensemble', mirror_ensemble.DEFAULT_MODE))


def prepare_run(args):
    root = Path(args.project_root).resolve()
    run = Path(args.run_dir).resolve()
    manifest, keys = load_manifest(args.manifest)
    gate = gate_settings(args)
    if gate and not getattr(args, 'verifier_identity', None):
        raise ValueError('An active stop gate needs --verifier-identity (written by verifier_server.py)')
    look = lookback_settings(args)
    recovery = recovery_settings(args)
    warm = warmup_settings(args)
    ensemble = ensemble_settings(args)
    if look and gate:
        raise ValueError('The stop gate and look-back stopping are separate experiments')
    if look and look['mode'] == 'judge' and not getattr(args, 'verifier_identity', None):
        raise ValueError("Look-back mode 'judge' needs --verifier-identity (written by verifier_server.py)")
    procs_per_gpu = int(getattr(args, 'procs_per_gpu', 1))
    launcher = getattr(args, 'launcher', 'torchrun')
    if procs_per_gpu < 1 or (launcher == 'torchrun' and procs_per_gpu != 1):
        raise ValueError('Several processes per GPU need --launcher procs')
    world_size = len(args.gpus.split(',')) * procs_per_gpu
    source = root / 'src/StreamVLN'
    tracked = subprocess.check_output(['git', 'ls-files', '*.py', '*.yaml', '*.yml'], cwd=source, text=True).splitlines()
    identity = {
        'protocol': 'streamvln-eval-engineering-v1',
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip(),
        'source_files': {name: sha256_file(source / name) for name in tracked if (source / name).is_file()},
        'eval_support_sha256': sha256_file(__file__),
        'run_wrapper_sha256': sha256_file(Path(__file__).with_name('run_eval.sh')),
        'memory_probe_sha256': sha256_file(Path(__file__).with_name('memory_probe.py')),
        'prompt_arms_sha256': sha256_file(Path(__file__).with_name('prompt_arms.py')),
        'stop_gate_sha256': sha256_file(Path(__file__).with_name('stop_gate.py')),
        'lookback_sha256': sha256_file(Path(__file__).with_name('lookback.py')),
        'collision_recovery_sha256': sha256_file(Path(__file__).with_name('collision_recovery.py')),
        'warmup_sha256': sha256_file(Path(__file__).with_name('warmup.py')),
        'mirror_ensemble_sha256': sha256_file(Path(__file__).with_name('mirror_ensemble.py')),
        'verifier_protocol_sha256': sha256_file(Path(__file__).with_name('verifier_protocol.py')),
        'habitat_source_commits': {
            path.name: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
            for path in (root / 'src').glob('habitat*') if (path / '.git').exists()},
        'installed_distributions': subprocess.check_output(
            [sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines(),
        'gpu_hardware': gpu_hardware(),
        'project_dependency_and_provenance_files': {
            str(path.relative_to(root)): sha256_file(path)
            for path in [root / 'configs/constraints.txt', root / 'configs/requirements-inference.txt']
            if path.is_file()},
        # Download/reverification timing and newly added validation diagnostics
        # are not model changes. Actual model/tokenizer bytes remain covered by
        # file_inventory below and the normalized official artifact identities.
        'model_integrity': stable_model_integrity(json.loads(
            (root / 'docs/model_integrity.json').read_text()))
            if (root / 'docs/model_integrity.json').is_file() else None,
        'config_sha256': sha256_file(args.config), 'manifest_sha256': sha256_file(args.manifest),
        'annotation_sha256': sha256_file(annotation_path(root, manifest['split'], manifest['dataset'])),
        'model': file_inventory(args.model),
        'scene_files': [
            dict(path=str(path.resolve()), bytes=path.stat().st_size,
                 mtime_ns=path.stat().st_mtime_ns,
                 sha256=sha256_file(path) if path.suffix == '.navmesh' else None)
            for scene in sorted({canonical_scene(row['scene_id']) for row in manifest['episodes']})
            for glb in [root / 'data/scene_datasets' / scene]
            for path in [glb, glb.with_suffix('.navmesh')]
            if path.is_file()],
        'parameters': {'num_frames': 32, 'num_history': 8, 'num_future_steps': 4,
                       'model_max_length': 4096, 'seed': args.seed, 'save_video': args.save_video,
                       'cuda_visible_devices': args.gpus, 'world_size': world_size,
                       'procs_per_gpu': procs_per_gpu, 'launcher': launcher,
                       'sim_gpu_ids': args.sim_gpu_ids,
                       'memory_mode': getattr(args, 'memory_mode', memory_probe.DEFAULT_MODE),
                       'memory_seed': int(getattr(args, 'memory_seed', 0)),
                       'prompt_arm': getattr(args, 'prompt_arm', prompt_arms.DEFAULT_ARM),
                       'renderer': getattr(args, 'renderer', 'gpu')},
        'seed_protocol': 'first four SHA256 bytes of decimal base seed + NUL + canonical episode key',
    }
    if gate:
        # Judge and encoder weights, prompts and service code, as reported by the running service.
        identity['parameters']['stop_gate'] = gate
        identity['stop_verifier'] = json.loads(Path(args.verifier_identity).read_text())
    if recovery:
        identity['parameters']['recovery'] = recovery
    if warm:
        identity['parameters']['warmup'] = warm
    if ensemble:
        identity['parameters']['ensemble'] = ensemble
    if look:
        identity['parameters']['lookback'] = look
        if look['mode'] == 'judge':
            identity['stop_verifier'] = json.loads(Path(args.verifier_identity).read_text())
    run.mkdir(parents=True, exist_ok=True)
    signature = fingerprint(identity)
    metadata_path = run / 'run_metadata.json'
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text())
        if not args.resume:
            raise ValueError('Run already exists; choose a new run ID or explicitly pass --resume')
        if old['config_fingerprint'] != signature:
            raise ValueError('Resume rejected: model, source, manifest, config, seed, or device assignment changed')
    elif args.resume:
        raise ValueError('Cannot resume a run without run_metadata.json')
    else:
        atomic_json(metadata_path, {'run_id': run.name, 'created_at': utc_now(),
                                  'config_fingerprint': signature, 'identity': identity})
        atomic_json(run / 'manifest.json', manifest)
        (run / 'habitat_config.yaml').write_bytes(Path(args.config).read_bytes())
        atomic_json(run / 'rank_assignments.json', {str(rank): keys[rank::world_size] for rank in range(world_size)})
    print(signature)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('preflight')
    init = sub.add_parser('prepare-run')
    sub.add_parser('manifest-split', help='Print the split a manifest selects').add_argument('--manifest', required=True)
    for command in (check, init):
        command.add_argument('--project-root', required=True)
        command.add_argument('--manifest', required=True)
        command.add_argument('--config', required=True)
        command.add_argument('--model', required=True)
    check.add_argument('--report')
    init.add_argument('--run-dir', required=True)
    init.add_argument('--gpus', required=True)
    init.add_argument('--sim-gpu-ids', required=True)
    init.add_argument('--seed', type=int, default=20260915)
    init.add_argument('--memory-mode', default=memory_probe.DEFAULT_MODE, choices=sorted(memory_probe.MODES))
    init.add_argument('--memory-seed', type=int, default=0)
    init.add_argument('--procs-per-gpu', type=int, default=1)
    init.add_argument('--prompt-arm', choices=sorted(prompt_arms.ARMS), default=prompt_arms.DEFAULT_ARM)
    init.add_argument('--launcher', choices=('torchrun', 'procs'), default='torchrun')
    init.add_argument('--renderer', choices=('gpu', 'llvmpipe'), default='gpu')
    init.add_argument('--stop-gate', choices=stop_gate.MODES, default=stop_gate.DEFAULT_MODE)
    init.add_argument('--gate-variant', choices=stop_gate.VARIANTS, default='checklist')
    init.add_argument('--gate-suppress-steps', type=int, default=8)
    init.add_argument('--gate-max-rejections', type=int, default=2)
    init.add_argument('--gate-tau', type=float, default=0.95)
    init.add_argument('--gate-unresolved', choices=stop_gate.UNRESOLVED_POLICIES, default='reject')
    init.add_argument('--lookback', choices=lookback.MODES, default=lookback.DEFAULT_MODE)
    init.add_argument('--lookback-distance', type=float, default=1.0)
    init.add_argument('--lookback-threshold', type=float, default=0.2)
    init.add_argument('--lookback-window', type=float, default=2.0)
    init.add_argument('--recovery', choices=collision_recovery.MODES, default=collision_recovery.DEFAULT_MODE)
    init.add_argument('--recovery-blocked', type=int, default=4)
    init.add_argument('--warmup', choices=warmup.MODES, default=warmup.DEFAULT_MODE)
    init.add_argument('--ensemble', choices=mirror_ensemble.MODES, default=mirror_ensemble.DEFAULT_MODE)
    init.add_argument('--verifier-identity', help='Identity JSON written by verifier_server.py --identity-out')
    init.add_argument('--save-video', action='store_true')
    init.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'manifest-split':
            print(load_manifest(args.manifest)[0]['split'])
            return 0
        return preflight(args) if args.command == 'preflight' else prepare_run(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f'{args.command} failed: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
