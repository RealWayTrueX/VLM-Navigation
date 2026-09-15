#!/usr/bin/env python3
"""Persistent staged R2R benchmark supervisor (Python standard library only).

After manually validating one and 20, source scripts/activate.sh and run:
  python scripts/run_benchmark_pipeline.py start --pipeline-id baseline_v1 \
    --stages 200 full --completed-stage one=MANUAL_ONE_RUN \
    --completed-stage 20=MANUAL_20_RUN --video-stages one,20
  python scripts/run_benchmark_pipeline.py status --pipeline-id baseline_v1
  python scripts/run_benchmark_pipeline.py stop --pipeline-id baseline_v1
  python scripts/run_benchmark_pipeline.py resume --pipeline-id baseline_v1

Stages pass only with exact fixed-manifest coverage, valid records, a successful
legacy summary, and exit code zero. No navigation-success threshold is imposed.
State/logs/archives live under $VLN_RUNTIME_ROOT/outputs/pipelines/PIPELINE_ID.
Status reads files only. This script never downloads data or imports Torch/Habitat.
"""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import statistics
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import threading
import uuid

CODE_ROOT = Path(__file__).resolve().parents[1]
STAGES = ('one', '20', '200', 'full')
COUNTS = {'one': 1, '20': 20, '200': 200, 'full': 1839}
MANIFEST_NAMES = {'one': '1.json', '20': '20.json', '200': '200.json', 'full': 'full.json'}
_SUPPORT_SPEC = importlib.util.spec_from_file_location(
    '_pipeline_eval_support', CODE_ROOT / 'integrations/streamvln/scripts/eval_support.py')
SUPPORT = importlib.util.module_from_spec(_SUPPORT_SPEC)
_SUPPORT_SPEC.loader.exec_module(SUPPORT)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def atomic_json(path, value):
    SUPPORT.atomic_json(path, value)


def append_event(path, value):
    SUPPORT.append_jsonl(path, value)


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', value):
        raise ValueError('IDs must use letters, digits, underscore, dot, or dash, starting with a letter/digit')
    return value


def process_identity(pid):
    try:
        raw = Path('/proc', str(pid), 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        if fields[0] == 'Z':
            return None
        return {'pid': int(pid), 'pgid': int(fields[2]), 'start_ticks': fields[19],
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, IndexError, ValueError):
        return None


def same_process(identity):
    return bool(identity and process_identity(identity.get('pid')) == identity)


def owned_group_members(identity, token):
    """Recognize surviving children even if their original group leader died."""
    if not identity:
        return []
    marker = ('VLN_BENCHMARK_PIPELINE_TOKEN=' + token).encode()
    members = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        item = process_identity(int(path.name))
        if not item or item['boot_id'] != identity['boot_id'] or item['pgid'] != identity['pgid']:
            continue
        try:
            if marker in (path / 'environ').read_bytes().split(b'\0'):
                members.append(item['pid'])
        except OSError:
            pass
    return members


def exit_code(path):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def fixed_manifest(runtime_root, stage):
    path = Path(runtime_root) / 'configs/manifests' / MANIFEST_NAMES[stage]
    manifest, keys = SUPPORT.load_manifest(path)
    if len(keys) != COUNTS[stage]:
        raise ValueError(f'Stage {stage} requires {COUNTS[stage]} episodes, got {len(keys)}')
    return path, manifest, keys


class ProgressReader:
    """Incremental per-rank counts. Completed trajectories are not kept in RAM."""
    def __init__(self, run_dir, expected_keys):
        self.run_dir = Path(run_dir)
        self.expected_keys = set(expected_keys)
        self.signature = None
        self.files = {}

    def poll(self, final=False):
        metadata = read_json(self.run_dir / 'run_metadata.json')
        signature = metadata.get('config_fingerprint') if metadata else None
        if signature != self.signature:
            self.files = {}
            self.signature = signature
        if signature:
            paths = sorted(self.run_dir.glob('rank_*.jsonl'))
            self.files = {name: value for name, value in self.files.items() if name in {p.name for p in paths}}
            for path in paths:
                stat = path.stat()
                state = self.files.get(path.name)
                if state is None or state['inode'] != stat.st_ino or stat.st_size < state['offset']:
                    state = {'inode': stat.st_ino, 'offset': 0, 'rows': {}, 'problems': 0}
                    self.files[path.name] = state
                with path.open('rb') as stream:
                    stream.seek(state['offset'])
                    while True:
                        line = stream.readline()
                        if not line:
                            break
                        if not line.endswith(b'\n') and not final:
                            break  # Writer may still be appending this record.
                        state['offset'] = stream.tell()
                        try:
                            row = json.loads(line)
                            if not isinstance(row, dict) or row.get('config_fingerprint') != signature:
                                raise ValueError('fingerprint or record type mismatch')
                            key = row['episode_key']
                            if key not in self.expected_keys or key != SUPPORT.episode_key(
                                    row, row.get('dataset', SUPPORT.DATASET), row.get('split', 'val_unseen')):
                                raise ValueError('unexpected episode identity')
                            status = row['status']
                            if status not in ('started', 'completed', 'technical_error'):
                                raise ValueError('invalid episode status')
                            if status == 'completed' and not SUPPORT.valid_completed(row, signature):
                                raise ValueError('invalid completion')
                            if status == 'technical_error' and not row.get('error_type'):
                                raise ValueError('error type is missing')
                            state['rows'].setdefault(key, set()).add(status)
                        except (ValueError, TypeError, KeyError, AttributeError):
                            state['problems'] += 1
        merged = {}
        for state in self.files.values():
            for key, statuses in state['rows'].items():
                merged.setdefault(key, set()).update(statuses)
        completed = sum('completed' in statuses for statuses in merged.values())
        errors = sum('completed' not in statuses and 'technical_error' in statuses for statuses in merged.values())
        return {'expected': len(self.expected_keys), 'attempted': len(merged), 'completed': completed,
                'technical_error': errors, 'incomplete': len(merged) - completed - errors,
                'missing': len(self.expected_keys) - len(merged),
                'coverage': completed / len(self.expected_keys),
                'record_problems': sum(value['problems'] for value in self.files.values()),
                'config_fingerprint': signature}


def inspect_run(runtime_root, stage, run_id):
    """Read-only acceptance audit; zero SR still passes full technical coverage."""
    path, manifest, keys = fixed_manifest(runtime_root, stage)
    run = Path(runtime_root) / 'outputs' / safe_id(run_id)
    problems = []
    try:
        progress = ProgressReader(run, keys).poll(final=True)
        metadata = read_json(run / 'run_metadata.json')
        summary = read_json(run / 'summary.json')
        snapshot = read_json(run / 'manifest.json')
        if metadata is None:
            problems.append('missing run_metadata.json')
        elif metadata.get('identity', {}).get('manifest_sha256') != SUPPORT.sha256_file(path):
            problems.append('run metadata does not identify the fixed stage manifest')
        if snapshot != manifest:
            problems.append('run manifest differs from the fixed stage manifest')
        if exit_code(run / 'exitcode') != 0:
            problems.append('run exitcode is absent or nonzero')
        if exit_code(run / 'launcher_exitcode') != 0:
            problems.append('launcher exitcode is absent or nonzero')
        if summary is None:
            problems.append('missing summary.json')
        else:
            if not summary.get('ready_for_full_claim'):
                problems.append('legacy require-complete gate did not pass')
            if summary.get('config_fingerprint') != progress['config_fingerprint']:
                problems.append('summary fingerprint differs from run metadata')
            if summary.get('expected') != len(keys) or summary.get('completed') != len(keys):
                problems.append('summary does not cover the required stage size')
            if summary.get('record_problems') or summary.get('conflicting_completed'):
                problems.append('summary reports invalid/conflicting records')
        if progress['completed'] != len(keys) or progress['record_problems']:
            problems.append('raw per-rank records do not provide complete valid coverage')
        passed = not problems
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        progress = {'expected': len(keys), 'completed': None}
        summary = None
        problems.append(f'{type(exc).__name__}: {exc}')
        passed = False
    return {'stage': stage, 'run_id': run_id, 'passed': passed, 'problems': problems,
            'progress': progress, 'metrics': summary.get('metrics') if summary else None}


def stage_command(plan, stage, resume):
    command = list(plan['launcher_prefix']) + ['--stage', stage, '--run-id', plan['run_ids'][stage],
        '--gpus', plan['single_gpu'] if stage in ('one', '20') else plan['dual_gpus'],
        '--sim-gpu-ids', plan['single_sim_gpu'] if stage in ('one', '20') else plan['dual_sim_gpus'],
        '--seed', str(plan['seed']), '--foreground']
    if stage in plan['video_stages']:
        command.append('--save-video')
    if resume:
        command.append('--resume')
    return command


def plan_fingerprint(plan):
    return SUPPORT.fingerprint({key: value for key, value in plan.items() if key != 'plan_sha256'})


def validate_plan(plan):
    if 'plan_sha256' in plan and plan['plan_sha256'] != plan_fingerprint(plan):
        raise ValueError('Saved pipeline plan changed; use a new pipeline ID for different settings')
    stages = plan['stages']
    indices = [STAGES.index(stage) for stage in stages]
    if not indices or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError('Stages must be a nonempty contiguous sequence in one,20,200,full order')
    required = STAGES[:indices[0]]
    for stage in required:
        if stage not in plan['completed_stages']:
            raise ValueError(f'Provide --completed-stage {stage}=RUN_ID before starting at {stages[0]}')
    for stage in set(required) | set(stages):
        path, _, _ = fixed_manifest(plan['runtime_root'], stage)
        if SUPPORT.sha256_file(path) != plan['manifest_sha256'][stage]:
            raise ValueError(f'Fixed manifest changed since the plan was saved: {stage}')
    for stage in required:
        audit = inspect_run(plan['runtime_root'], stage, plan['completed_stages'][stage])
        if not audit['passed']:
            raise ValueError(f'Prerequisite {stage} did not pass: ' + '; '.join(audit['problems']))


def archive_stage(run_dir, attempt_dir):
    patterns = ['run_metadata.json', 'manifest.json', 'summary.json', 'preflight.json',
                'rank_assignments.json', 'rank_*_runtime.json', 'rank_*_execution.json',
                'rank_*_error.json', 'exitcode', 'launcher_exitcode', 'launcher_ready.json',
                'process_group', 'supervisor.pid']
    copied = []
    archive = attempt_dir / 'runtime_snapshot'
    archive.mkdir(exist_ok=True)
    for pattern in patterns:
        for source in sorted(run_dir.glob(pattern)):
            if source.is_file():
                target = archive / source.name
                shutil.copy2(source, target)
                copied.append({'file': source.name, 'sha256': SUPPORT.sha256_file(target)})
    atomic_json(attempt_dir / 'archive.json', {'files': copied, 'raw_records_remain_in': str(run_dir)})


def estimate_full(runtime_root, pilot_run_id, wall_seconds=None):
    """Explicit linear projection from completed pilot timings, not a guarantee."""
    report = {'status': 'unavailable', 'pilot_run_id': pilot_run_id,
              'full_expected': COUNTS['full'], 'created_at': now(),
              'scope': 'Approximate projection; workload variation, cold caches and failures can change runtime',
              'video_bytes': 'not estimated; video/visualization throughput must be reported separately'}
    try:
        return _estimate_full_data(runtime_root, pilot_run_id, wall_seconds, report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        report['reason'] = f'Pilot timing/resource data could not be projected: {type(exc).__name__}: {exc}'
        return report


def _estimate_full_data(runtime_root, pilot_run_id, wall_seconds, report):
    run = Path(runtime_root) / 'outputs' / pilot_run_id
    metadata = read_json(run / 'run_metadata.json')
    _, _, keys = fixed_manifest(runtime_root, '200')
    if not metadata:
        report['reason'] = 'Pilot metadata is missing'
        return report
    rows, problems = SUPPORT.read_records(run, metadata['config_fingerprint'], keys)
    completed = {}
    for row in rows:
        if SUPPORT.valid_completed(row, metadata['config_fingerprint']):
            completed.setdefault(row['episode_key'], row)
    timings = [row.get('elapsed_seconds') for row in completed.values()]
    if problems or len(completed) != COUNTS['200'] or any(
            not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in timings):
        report['reason'] = 'Complete valid pilot records with finite positive elapsed_seconds are required'
        return report
    grouped = {}
    for row in completed.values():
        if type(row.get('rank')) is not int:
            report['reason'] = 'Pilot rank identities are unavailable'
            return report
        grouped.setdefault(row['rank'], []).append(row)
    world_size = metadata.get('identity', {}).get('parameters', {}).get('world_size', len(grouped))
    if sorted(grouped) != list(range(world_size)):
        report['reason'] = 'Pilot timings do not cover each configured rank'
        return report
    rank_details = {}
    for rank, records in sorted(grouped.items()):
        mean = statistics.mean(row['elapsed_seconds'] for row in records)
        full_count = len(range(rank, COUNTS['full'], world_size))
        rank_details[str(rank)] = {'pilot_completed': len(records), 'mean_episode_seconds': mean,
            'full_assigned': full_count, 'projected_episode_seconds': mean * full_count,
            'observed_peak_gpu_allocated_bytes': max((row.get('peak_gpu_allocated_bytes', 0) for row in records)),
            'observed_peak_gpu_reserved_bytes': max((row.get('peak_gpu_reserved_bytes', 0) for row in records))}
    longest_pilot_rank = max(sum(row['elapsed_seconds'] for row in group) for group in grouped.values())
    overhead = max(0.0, wall_seconds - longest_pilot_rank) if wall_seconds is not None else None
    estimated = max(item['projected_episode_seconds'] for item in rank_details.values()) + (overhead or 0)
    log_bytes = sum(path.stat().st_size for pattern in ('rank_*.jsonl', 'trace_rank_*.jsonl') for path in run.glob(pattern))
    report.update(status='estimated', pilot_completed=len(completed), world_size=world_size,
        pilot_wall_seconds_current_attempt=wall_seconds, estimated_fixed_overhead_seconds=overhead,
        overhead_scope='Current attempt only; after recovery this can underestimate startup/retry overhead',
        estimated_full_wall_seconds=estimated, estimated_full_wall_hours=estimated / 3600,
        median_episode_seconds=statistics.median(timings), per_rank=rank_details,
        pilot_raw_log_bytes=log_bytes, estimated_full_raw_log_bytes=int(log_bytes * COUNTS['full'] / len(completed)))
    return report


class PipelineInterrupted(Exception):
    def __init__(self, signum):
        self.signum = signum


def _signal_interrupt(signum, frame):
    raise PipelineInterrupted(signum)


def _signal_owned_group(identity, token, signum):
    if identity and owned_group_members(identity, token):
        try:
            os.killpg(identity['pgid'], signum)
            return True
        except ProcessLookupError:
            pass
    return False


def _terminate_child(child, identity, token, grace=20):
    _signal_owned_group(identity, token, signal.SIGTERM)
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        _signal_owned_group(identity, token, signal.SIGKILL)
        child.wait(timeout=10)
    # A wrapper may exit before one of its descendants. Clean up only this
    # pipeline's token-marked process group, never a GPU-wide process list.
    _signal_owned_group(identity, token, signal.SIGKILL)


def run_controller(plan, directory):
    directory = Path(directory)
    identity = process_identity(os.getpid())
    atomic_json(directory / 'supervisor.json', identity)
    state = read_json(directory / 'state.json', {})
    state.update(status='running', updated_at=now(), stages=state.get('stages', {}), supervisor=identity)
    state.pop('error', None)
    state.pop('finished_at', None)
    state.pop('exitcode', None)
    if (directory / 'exitcode').exists():
        (directory / 'exitcode').replace(directory / ('exitcode.previous.' + str(time.time_ns())))
    child = child_identity = attempt_dir = current_stage = None
    code = 1
    previous_handlers = {signum: signal.signal(signum, _signal_interrupt) for signum in (signal.SIGINT, signal.SIGTERM)}
    atomic_json(directory / 'state.json', state)
    try:
        validate_plan(plan)
        for stage in plan['stages']:
            current_stage = stage
            run_id = plan['run_ids'][stage]
            run_dir = Path(plan['runtime_root']) / 'outputs' / run_id
            prior = inspect_run(plan['runtime_root'], stage, run_id)
            if prior['passed']:
                prior_wall = state['stages'].get(stage, {}).get('wall_seconds')
                state['stages'][stage] = dict(prior, status='completed', recovered_from_artifacts=True,
                                              wall_seconds=prior_wall)
                state.update(current_stage=stage, updated_at=now())
                if stage == '200' and 'full' in plan['stages']:
                    atomic_json(directory / 'full_estimate.json', estimate_full(plan['runtime_root'], run_id, prior_wall))
                atomic_json(directory / 'state.json', state)
                continue
            _, _, keys = fixed_manifest(plan['runtime_root'], stage)
            attempt_dir = directory / 'attempts' / stage / (str(time.time_ns()) + '-' + str(os.getpid()))
            attempt_dir.mkdir(parents=True)
            resume_stage = (run_dir / 'run_metadata.json').is_file()
            command = stage_command(plan, stage, resume_stage)
            atomic_json(attempt_dir / 'command.json', {'argv': command, 'resuming_run': resume_stage,
                'pipeline_source_sha256': SUPPORT.sha256_file(__file__), 'started_at': now()})
            reader = ProgressReader(run_dir, keys)
            environment = dict(os.environ, VLN_RUNTIME_ROOT=plan['runtime_root'],
                               VLN_BENCHMARK_PIPELINE_TOKEN=plan['token'], PYTHONUNBUFFERED='1')
            stage_started = time.perf_counter()
            with (attempt_dir / 'stdout_stderr.log').open('ab') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=environment, start_new_session=True)
                child_identity = process_identity(child.pid)
                state['stages'][stage] = {'status': 'running', 'run_id': run_id,
                    'attempt_dir': str(attempt_dir), 'started_at': now(), 'child': child_identity}
                state.update(current_stage=stage, child=child_identity, updated_at=now())
                atomic_json(directory / 'state.json', state)
                while True:
                    progress = reader.poll()
                    state['stages'][stage]['progress'] = progress
                    state['updated_at'] = now()
                    atomic_json(directory / 'state.json', state)
                    append_event(attempt_dir / 'progress.jsonl', dict(progress, timestamp=state['updated_at']))
                    try:
                        child_code = child.wait(timeout=plan['poll_seconds'])
                        break
                    except subprocess.TimeoutExpired:
                        pass
            stage_wall = time.perf_counter() - stage_started
            progress = reader.poll(final=True)
            atomic_json(attempt_dir / 'exit.json', {'exitcode': child_code, 'ended_at': now(),
                        'wall_seconds': stage_wall, 'progress': progress})
            archive_stage(run_dir, attempt_dir)
            audit = inspect_run(plan['runtime_root'], stage, run_id)
            if owned_group_members(child_identity, plan['token']):
                _terminate_child(child, child_identity, plan['token'])
                audit['passed'] = False
                audit['problems'].append('Owned stage descendants survived the launcher exit')
            stage_passed = child_code == 0 and audit['passed']
            state['stages'][stage].update(audit, status='completed' if stage_passed else 'failed',
                                         exitcode=child_code, ended_at=now(), wall_seconds=stage_wall)
            state.pop('child', None)
            child = child_identity = None
            atomic_json(directory / 'state.json', state)
            if stage_passed and stage == '200' and 'full' in plan['stages']:
                atomic_json(directory / 'full_estimate.json', estimate_full(plan['runtime_root'], run_id, stage_wall))
            if not stage_passed:
                code = child_code if child_code > 0 else 3
                state.update(status='failed', error=f'Stage {stage} failed; later stages were not started')
                break
        else:
            code = 0
            state['status'] = 'completed'
    except PipelineInterrupted as exc:
        code = 128 + exc.signum
        state.update(status='interrupted', error=f'Received signal {exc.signum}; rerun with resume')
        if child is not None:
            # Do not let a repeated interrupt bypass owned-child cleanup.
            for signum in previous_handlers:
                signal.signal(signum, signal.SIG_IGN)
            _terminate_child(child, child_identity, plan['token'])
            if attempt_dir is not None:
                atomic_json(attempt_dir / 'exit.json', {'exitcode': child.returncode,
                            'pipeline_signal': exc.signum, 'ended_at': now()})
                archive_stage(Path(plan['runtime_root']) / 'outputs' / plan['run_ids'][current_stage], attempt_dir)
            state['stages'][current_stage].update(status='interrupted', ended_at=now())
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        if child is not None:
            _terminate_child(child, child_identity, plan['token'])
        code = 2
    finally:
        state.update(updated_at=now(), finished_at=now(), exitcode=code)
        state.pop('child', None)
        atomic_json(directory / 'state.json', state)
        (directory / 'exitcode').write_text(str(code) + '\n')
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    return code


def pipeline_lock(directory):
    path = Path(directory) / '.pipeline.lock'
    stream = path.open('a+')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise ValueError('Pipeline already has an active supervisor')
    return stream


def launch_pipeline(plan, directory, resume=False, foreground=False):
    directory = Path(directory)
    if not resume:
        plan = dict(plan, plan_sha256=plan_fingerprint(plan))
        validate_plan(plan)
        directory.mkdir(parents=True, exist_ok=False)
    elif not directory.is_dir():
        raise ValueError('Cannot resume a nonexistent pipeline')
    else:
        saved = read_json(directory / 'plan.json')
        if saved is None or plan_fingerprint(saved) != plan_fingerprint(plan):
            raise ValueError('Resume requires the unchanged saved plan')
        plan = saved
    lock = pipeline_lock(directory)
    try:
        old_state = read_json(directory / 'state.json', {})
        for detail in old_state.get('stages', {}).values():
            if owned_group_members(detail.get('child'), plan['token']):
                raise ValueError('A previous stage process is still alive; stop this pipeline before resuming')
        validate_plan(plan)
        if not resume:
            atomic_json(directory / 'plan.json', plan)
        if foreground:
            return run_controller(plan, directory)
        with (directory / 'supervisor.log').open('ab') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '_worker',
                        '--pipeline-dir', str(directory), '--lock-fd', str(lock.fileno())],
                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        start_new_session=True, pass_fds=(lock.fileno(),))
        identity = process_identity(child.pid)
        # Popen(start_new_session=True) completes setsid before returning. Also
        # wait for this worker's persisted state, so a returned PID alone is
        # never mistaken for successful supervisor startup.
        deadline = time.monotonic() + 30
        try:
            while True:
                ready = read_json(directory / 'state.json', {})
                if identity and ready.get('supervisor') == identity:
                    if child.poll() not in (None, 0):
                        raise RuntimeError('Pipeline worker failed during startup; inspect supervisor.log')
                    break
                if child.poll() is not None:
                    raise RuntimeError('Pipeline worker exited before startup acknowledgement; inspect supervisor.log')
                if time.monotonic() >= deadline:
                    raise RuntimeError('Pipeline startup acknowledgement timed out; inspect supervisor.log')
                time.sleep(0.05)
        except Exception as exc:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
            atomic_json(directory / 'startup_error.json', {'error': str(exc),
                        'exitcode': child.returncode, 'timestamp': now()})
            raise
        # Reap the detached child when this launcher is embedded in a long-lived
        # process (e.g. tests); a CLI launcher may exit while the worker persists.
        threading.Thread(target=child.wait, name='pipeline-supervisor-reaper', daemon=True).start()
        atomic_json(directory / 'supervisor.json', identity)
        return {'status': 'started', 'pipeline_id': plan['pipeline_id'],
                'supervisor': identity, 'state_dir': str(directory),
                'note': 'Background launch is not evaluation completion'}
    finally:
        lock.close()


def status_pipeline(directory, refresh=False):
    directory = Path(directory)
    plan = read_json(directory / 'plan.json')
    if plan is None:
        raise ValueError('Pipeline plan does not exist')
    state = read_json(directory / 'state.json', {'status': 'starting'})
    alive = same_process(read_json(directory / 'supervisor.json')) and state.get('status') in ('starting', 'running')
    result = {'pipeline_id': plan['pipeline_id'], 'supervisor_alive': alive,
              'state': state, 'pipeline_exitcode': exit_code(directory / 'exitcode')}
    if state.get('status') == 'running' and not alive:
        result['notice'] = 'Supervisor is no longer alive; do not infer completion from its last snapshot'
    if refresh:
        result['run_audits'] = [inspect_run(plan['runtime_root'], stage, plan['run_ids'][stage]) for stage in plan['stages']]
    return result


def stop_pipeline(directory):
    directory = Path(directory)
    plan = read_json(directory / 'plan.json')
    if plan is None:
        raise ValueError('Pipeline plan does not exist')
    identity = read_json(directory / 'supervisor.json')
    state = read_json(directory / 'state.json', {})
    if same_process(identity) and state.get('status') in ('starting', 'running'):
        os.kill(identity['pid'], signal.SIGTERM)
        return {'status': 'stop_requested', 'pipeline_id': plan['pipeline_id'],
                'note': 'Use status to verify process termination before resuming'}
    stopped = []
    for detail in state.get('stages', {}).values():
        child = detail.get('child')
        if _signal_owned_group(child, plan['token'], signal.SIGTERM):
            stopped.append(child['pgid'])
    return {'status': 'orphan_stop_requested' if stopped else 'not_running', 'process_groups': stopped}


def make_plan(args):
    root = str(Path(args.runtime_root).resolve())
    safe_id(args.pipeline_id)
    stages = args.stages
    completed = {}
    for value in args.completed_stage:
        stage, separator, run_id = value.partition('=')
        if not separator or stage not in STAGES or stage in completed:
            raise ValueError('--completed-stage must be a unique STAGE=RUN_ID entry')
        completed[stage] = safe_id(run_id)
    video_stages = [stage for stage in args.video_stages.split(',') if stage]
    if any(stage not in STAGES for stage in video_stages):
        raise ValueError('--video-stages must list one,20,200,full separated by commas')
    manifest_hashes = {stage: SUPPORT.sha256_file(fixed_manifest(root, stage)[0])
                       for stage in set(stages) | set(completed)}
    # Check the activation result before exec: a local paths file must not
    # silently redirect an explicit runtime root to another asset directory.
    shell = ('source "$1/scripts/activate.sh"; '
             '[[ "$(cd -- "$VLN_RUNTIME_ROOT" && pwd -P)" == "$2" ]] || '
             '{ echo "Activated runtime differs from pipeline runtime" >&2; exit 2; }; '
             'exec bash "$1/scripts/run_legacy.sh" "${@:3}"')
    return {'schema_version': 1, 'pipeline_id': args.pipeline_id, 'runtime_root': root,
            'created_at': now(), 'stages': stages, 'completed_stages': completed,
            'run_ids': {stage: safe_id(args.pipeline_id + '_' + stage) for stage in stages},
            'manifest_sha256': manifest_hashes, 'single_gpu': args.single_gpu,
            'dual_gpus': args.dual_gpus, 'single_sim_gpu': args.single_sim_gpu,
            'dual_sim_gpus': args.dual_sim_gpus, 'video_stages': video_stages,
            'seed': args.seed, 'poll_seconds': args.poll_seconds, 'token': uuid.uuid4().hex,
            'launcher_prefix': ['bash', '-c', shell, 'pipeline-stage', str(CODE_ROOT), root]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('start', help='Start a persistent pipeline; does not imply completion')
    resume = sub.add_parser('resume', help='Resume the unchanged saved plan and unfinished stage run')
    status = sub.add_parser('status', help='Read saved status; no downloads/model imports')
    stop = sub.add_parser('stop', help='Signal only this supervisor and its identified stage group')
    worker = sub.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('--pipeline-dir', required=True)
    worker.add_argument('--lock-fd', required=True, type=int)
    for command in (start, resume, status, stop):
        command.add_argument('--runtime-root', default=os.environ.get('VLN_RUNTIME_ROOT'))
        command.add_argument('--pipeline-id', required=True)
    for command in (start, resume):
        command.add_argument('--foreground', action='store_true')
    start.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES))
    start.add_argument('--completed-stage', action='append', default=[])
    start.add_argument('--video-stages', default='one,20')
    start.add_argument('--single-gpu', choices=('0', '1'), default='1')
    start.add_argument('--dual-gpus', choices=('0,1', '1,0'), default='0,1')
    start.add_argument('--single-sim-gpu', choices=('0', '1'), default='0')
    start.add_argument('--dual-sim-gpus', choices=('0,1', '1,0'), default='0,1')
    start.add_argument('--seed', type=int, default=20260915)
    start.add_argument('--poll-seconds', type=float, default=15)
    status.add_argument('--refresh', action='store_true', help='Also audit current raw records read-only')
    args = parser.parse_args(argv)
    try:
        if args.command == '_worker':
            # Inherit the same locked open file description from the launcher.
            fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run_controller(read_json(Path(args.pipeline_dir) / 'plan.json'), Path(args.pipeline_dir))
        if not args.runtime_root:
            raise ValueError('Set VLN_RUNTIME_ROOT or pass --runtime-root')
        directory = Path(args.runtime_root).resolve() / 'outputs/pipelines' / safe_id(args.pipeline_id)
        if args.command == 'start':
            if not 0 < args.poll_seconds <= 60:
                raise ValueError('--poll-seconds must be greater than zero and at most 60')
            result = launch_pipeline(make_plan(args), directory, foreground=args.foreground)
        elif args.command == 'resume':
            plan = read_json(directory / 'plan.json')
            if plan is None:
                raise ValueError('Pipeline plan does not exist')
            result = launch_pipeline(plan, directory, resume=True, foreground=args.foreground)
        elif args.command == 'status':
            result = status_pipeline(directory, args.refresh)
        else:
            result = stop_pipeline(directory)
        if isinstance(result, int):
            return result
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
