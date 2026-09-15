#!/usr/bin/env python3
"""Synthetic NCCL/CUDA logging infrastructure test, never R2R navigation.

Uses five fabricated records in project tmp, with fresh 3/2 rank assignment and
resume from two seeded completions (remaining tasks 1/2). Does not load a model
or simulator and deletes temporary synthetic episode records after validation.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from eval_support import append_jsonl, atomic_json, completed_keys, episode_key, stable_seed
from summarize_results import summarize


def record(manifest, index):
    item = manifest['episodes'][index]
    key = episode_key(item)
    return dict(item, episode_key=key, instruction_id=None,
                dataset=manifest['dataset'], split=manifest['split'],
                synthetic_infrastructure_test=True, run_id='synthetic_infrastructure',
                config_fingerprint='synthetic-only-not-a-benchmark', status='completed',
                episode_instruction='Synthetic infrastructure record; no robot navigation',
                seed=stable_seed(20260915, key), steps=1, actions=[0],
                trajectory=[{'position': [0, 0, 0]}, {'position': [0, 0, 0]}],
                termination_reason='synthetic_stop',
                metrics={'success': index % 2, 'spl': 0.5 * (index % 2),
                         'oracle_success': 1, 'distance_to_goal': float(index)})


def worker(run):
    import torch
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=90))
    handshake = torch.tensor([rank + 1.0], device=rank)
    dist.all_reduce(handshake)  # Actually instantiate and exercise the NCCL communicator.
    assert handshake.item() == 3.0
    manifest = json.loads((run / 'manifest.json').read_text())
    keys = [episode_key(ep) for ep in manifest['episodes']]
    done = completed_keys(run, 'synthetic-only-not-a-benchmark', keys)
    finished = []
    started = time.perf_counter()
    for index in range(rank, len(keys), dist.get_world_size()):
        if keys[index] in done:
            continue
        seed = stable_seed(20260915, keys[index])
        torch.manual_seed(seed)
        tensor = torch.randn(64, 64, device=rank, dtype=torch.bfloat16)
        product = tensor @ tensor.T
        torch.cuda.synchronize(rank)
        assert torch.isfinite(product).all().item()
        row = record(manifest, index)
        row.update(rank=rank, gpu_name=torch.cuda.get_device_name(rank))
        append_jsonl(run / f'rank_{rank}.jsonl', row)
        finished.append(keys[index])
    atomic_json(run / f'worker_{rank}.json', {'rank': rank, 'executed': finished,
                'skipped': [key for key in keys[rank::dist.get_world_size()] if key in done],
                'elapsed_seconds': time.perf_counter() - started,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(rank),
                'gpu_name': torch.cuda.get_device_name(rank)})
    # Same termination pattern as patched evaluator: no metric all_gather/barrier.
    dist.destroy_process_group()


def controller():
    started = time.perf_counter()
    report = {'test': 'synthetic_two_gpu_infrastructure', 'r2r_benchmark': False,
              'model_loaded': False, 'simulator_loaded': False,
              'scenarios': [], 'passed': False}
    with tempfile.TemporaryDirectory(prefix='synthetic_eval_harness_', dir=ROOT / 'tmp') as directory:
        base = Path(directory)
        for name, seeded in [('fresh_3_2', []), ('resume_1_2_remaining', [0, 2])]:
            run = base / name
            run.mkdir()
            manifest = {'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
                        'synthetic_infrastructure_test': True,
                        'episodes': [{'scene_id': 'mp3d/synthetic/synthetic.glb', 'episode_id': str(i)} for i in range(5)]}
            atomic_json(run / 'manifest.json', manifest)
            atomic_json(run / 'run_metadata.json', {'run_id': 'synthetic_infrastructure',
                        'config_fingerprint': 'synthetic-only-not-a-benchmark'})
            for index in seeded:
                append_jsonl(run / 'rank_0.jsonl', record(manifest, index))
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                       '--nnodes=1', '--nproc_per_node=2', __file__, '--worker', str(run)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1', PYTHONUNBUFFERED='1')
            proc = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, env=env, timeout=180)
            (ROOT / 'logs' / f'eval_harness_{name}.log').write_text(proc.stdout)
            if proc.returncode:
                raise RuntimeError(f'{name} failed exit {proc.returncode}; see logs/eval_harness_{name}.log')
            summary = summarize(run)
            workers = [json.loads((run / f'worker_{rank}.json').read_text()) for rank in range(2)]
            counts = [len(value['executed']) for value in workers]
            expected_counts = [3, 2] if not seeded else [1, 2]
            assert counts == expected_counts, (counts, expected_counts)
            assert summary['completed'] == 5 and summary['coverage'] == 1
            assert summary['technical_error'] == 0 and not summary['duplicate_completed']
            assert not set(workers[0]['executed']) & set(workers[1]['executed'])
            report['scenarios'].append({'name': name, 'exitcode': proc.returncode,
                        'executed_per_rank': counts, 'completed_unique': summary['completed'],
                        'record_errors': summary['record_problems'], 'workers': workers})
    report['passed'] = True
    report['elapsed_seconds'] = time.perf_counter() - started
    atomic_json(ROOT / 'docs/eval_harness_test.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        controller()
