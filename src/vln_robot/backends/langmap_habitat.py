"""LangMap backend using a separate Python/Habitat runtime.

Core Python stays 3.9+; the pinned Habitat-Sim 0.1.7 worker can use Python 3.8.
Only standard-library modules are imported here. Policies receive raw RGB PNG
paths, never goal positions, reference distances or backend metric responses.
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

from ..contracts import Action, Observation, Transition


class LangMapHabitatBackend:
    synthetic = False

    def __init__(self, *, python_path, observations_dir, scenes_root,
                 scene_dataset_config_path=None, max_steps=500, gpu_device_id=0,
                 worker_env=None, timeout_seconds=120):
        self.python_path = Path(python_path).expanduser().resolve()
        if not self.python_path.is_file():
            raise FileNotFoundError('Native Python interpreter not found: ' + str(self.python_path))
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError('max_steps must be a positive integer')
        if type(gpu_device_id) is not int or gpu_device_id < 0:
            raise ValueError('gpu_device_id must be a nonnegative integer')
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError('timeout_seconds must be positive')
        if worker_env is not None and (not isinstance(worker_env, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in worker_env.items())):
            raise ValueError('worker_env must map environment variable names to strings')
        if worker_env and {'CUDA_VISIBLE_DEVICES', 'SLURM_JOB_ID', 'SLURM_JOB_GPUS'} & set(worker_env):
            raise ValueError('worker_env must preserve the scheduler GPU allocation')
        self.observations_dir = Path(observations_dir).expanduser().resolve()
        self.scenes_root = Path(scenes_root).expanduser().resolve()
        self.scene_dataset_config_path = (str(Path(scene_dataset_config_path).expanduser().resolve())
                                          if scene_dataset_config_path else None)
        self.max_steps, self.gpu_device_id = max_steps, gpu_device_id
        self.worker_env, self.timeout = dict(worker_env or {}), float(timeout_seconds)
        self._worker_path = Path(__file__).with_name('_langmap_worker.py')
        self._process = self._log = self._reader = None
        self._responses = queue.Queue()
        self._request_id, self._step = 0, 0
        self._failed = self._closed = self._done = False
        self.asset_provenance = {'status': 'worker_not_started',
                                 'worker_source_sha256': hashlib.sha256(self._worker_path.read_bytes()).hexdigest()}

    def _start(self):
        if self._closed:
            raise RuntimeError('Backend is closed')
        if self._process is not None:
            return
        self.observations_dir.mkdir(parents=True, exist_ok=False)
        self._log = (self.observations_dir / 'runtime.log').open('w', encoding='utf-8')
        environment = os.environ.copy()
        environment.update(self.worker_env)
        environment.pop('PYTHONHOME', None)
        environment.pop('PYTHONPATH', None)
        environment['PYTHONNOUSERSITE'] = '1'
        try:
            self._process = subprocess.Popen(
                [str(self.python_path), '-u', str(self._worker_path)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                text=True, encoding='utf-8', bufsize=1, env=environment)
        except BaseException:
            self._log.close()
            raise
        def read_lines():
            try:
                for line in self._process.stdout:
                    self._responses.put(line)
            finally:
                self._responses.put(None)
        self._reader = threading.Thread(target=read_lines, daemon=True)
        self._reader.start()
        self._rpc('configure', options={
            'observations_dir': str(self.observations_dir), 'scenes_root': str(self.scenes_root),
            'scene_dataset_config_path': self.scene_dataset_config_path,
            'max_steps': self.max_steps, 'gpu_device_id': self.gpu_device_id})

    def _rpc(self, operation, **payload):
        if self._failed:
            raise RuntimeError('Native worker failed; see runtime.log')
        self._request_id += 1
        request = dict(payload, id=self._request_id, operation=operation)
        try:
            self._process.stdin.write(json.dumps(request, allow_nan=False) + '\n')
            self._process.stdin.flush()
            line = self._responses.get(timeout=self.timeout)
            if line is None:
                raise RuntimeError('Native worker exited; see runtime.log')
            response = json.loads(line)
            if response.get('id') != self._request_id:
                raise RuntimeError('Native worker response ID mismatch')
            if not response.get('ok'):
                raise RuntimeError('Native worker: ' + str(response.get('error')))
            return response['result']
        except (OSError, ValueError, queue.Empty, RuntimeError) as error:
            self._failed = True
            if self._process and self._process.poll() is None:
                self._process.kill()
            if isinstance(error, queue.Empty):
                raise RuntimeError('Native worker timed out; see runtime.log') from error
            raise

    def _observation(self, result, expected_step):
        observation = result['observation']
        if observation.get('step') != expected_step:
            raise ValueError('Native worker observation step mismatch')
        sensors = observation.get('sensors', {})
        if set(sensors) != {'rgb_path'}:
            raise ValueError('Native worker must expose only rgb_path to policies')
        path = Path(sensors['rgb_path']).resolve()
        if not path.is_relative_to(self.observations_dir) or not path.is_file():
            raise ValueError('Native frame is missing or outside observations_dir')
        return Observation({'rgb_path': str(path)}, step=expected_step)

    def reset(self, episode, seed):
        self._start()
        self._step, self._done = 0, False
        result = self._rpc('reset', episode=asdict(episode), seed=seed)
        self.asset_provenance.update(result.get('asset_provenance', {}))
        return self._observation(result, 0)

    def step(self, action):
        if self._closed or self._done or self._process is None:
            raise RuntimeError('reset() is required before stepping')
        action = Action(action)
        result = self._rpc('step', action=action.value)
        self._step += 1
        self._done = bool(result['terminated'] or result['truncated'])
        return Transition(self._observation(result, self._step),
                          terminated=result['terminated'], truncated=result['truncated'],
                          info=result.get('info', {}))

    def end_episode(self, reason):
        self._done = True
        if self._process is not None and not self._failed:
            self._rpc('end_episode', reason=reason)

    def metrics(self):
        return self._rpc('metrics')

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._process is not None and self._process.poll() is None:
                if not self._failed:
                    try:
                        self._rpc('close')
                    except (OSError, ValueError, RuntimeError):
                        pass
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=5)
        finally:
            if self._process is not None:
                self._process.stdin.close()
            if self._reader is not None:
                self._reader.join(timeout=2)
            if self._process is not None:
                self._process.stdout.close()
            if self._log is not None:
                self._log.close()
