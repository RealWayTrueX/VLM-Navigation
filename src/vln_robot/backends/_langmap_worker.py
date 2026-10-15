#!/usr/bin/env python3
"""Standalone Python 3.8+ native LangMap runtime; no core-package imports.

The newline JSON control channel uses a duplicated stdout descriptor; native
renderer logs go to stderr. This file also exposes dependency-free scoring
helpers for CPU tests. Native imports occur only when resetting a real scene.
"""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import traceback
import zlib

PROTOCOL = 'langmap-single-goal-final-position-v1'
UPSTREAM_COMMIT = '3f2cd6e37a7f06818f515b480b0e81293a8269af'
STRETCH = dict(agent_radius=0.17, agent_height=1.41, agent_max_climb=0.10,
               cell_height=0.05, agent_max_slope=45.0)


def inside(path, root):
    try:
        path.resolve().relative_to(root)
    except ValueError:
        raise ValueError('Path escapes configured root: ' + str(path))
    return path


def file_identity(path):
    path = path.resolve(strict=True)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if (before.st_size, before.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
        raise RuntimeError('Asset changed during hashing')
    return {'path': str(path), 'bytes': before.st_size, 'sha256': digest.hexdigest()}


def nearest_goal_distance(pathfinder, position, goals, query_factory):
    """Match the pinned evaluator's minimum of individual geodesic queries.

    Do not use the annotation's min_dist as an SPL denominator. The official
    evaluator recomputes distances on the active Stretch mesh for each run.
    """
    distances = []
    for goal in goals:
        query = query_factory()
        query.requested_start = position
        # Habitat-Lab 0.1.7 uses MultiGoalShortestPath even for one target.
        query.requested_ends = [goal['position']]
        if pathfinder.find_path(query):
            value = float(query.geodesic_distance)
            if math.isfinite(value) and value >= 0:
                distances.append(value)
    return min(distances) if distances else None


def final_position_metrics(initial_distance, final_distance, path_length, reason):
    if not math.isfinite(path_length) or path_length < 0:
        raise ValueError('Path length must be finite and nonnegative')
    initial_distance = initial_distance if initial_distance is not None and math.isfinite(initial_distance) and initial_distance >= 0 else None
    final_distance = final_distance if final_distance is not None and math.isfinite(final_distance) and final_distance >= 0 else None
    success = bool(final_distance is not None and math.isfinite(final_distance) and 0 <= final_distance < 0.25)
    spl = 0.0
    if success and initial_distance is not None and math.isfinite(initial_distance) and initial_distance >= 0:
        denominator = max(path_length, initial_distance)
        spl = initial_distance / denominator if denominator else 1.0
    return {'success': float(success), 'spl': spl,
            'success_with_policy_stop': float(success and reason == 'stop'),
            'initial_geodesic_distance_m': initial_distance,
            'final_geodesic_distance_m': final_distance, 'path_length_m': path_length,
            'termination_reason': reason, 'scoring_protocol': PROTOCOL,
            'upstream_commit': UPSTREAM_COMMIT, 'benchmark': False,
            'scope': 'LangMap-style final-position metrics; official protocol equivalence pending'}


def write_png(path, image):
    height, width = image.shape[:2]
    raw = image[:, :, :3].tobytes()
    pixels = b''.join(b'\0' + raw[row*width*3:(row+1)*width*3] for row in range(height))
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff)
    with path.open('xb') as stream:
        stream.write(b'\x89PNG\r\n\x1a\n')
        stream.write(chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)))
        stream.write(chunk(b'IDAT', zlib.compress(pixels)))
        stream.write(chunk(b'IEND', b''))


class Runtime:
    def __init__(self):
        self.sim = None
        self.episode = None
        self.options = None
        self.episode_index = 0

    def configure(self, options):
        if self.options is not None:
            raise RuntimeError('Worker is already configured')
        self.options = options
        self.frames_root = Path(options['observations_dir']).resolve(strict=True)
        self.scenes_root = Path(options['scenes_root']).resolve()
        return {'protocol': PROTOCOL}

    def reset(self, episode, seed):
        self.close()
        self.episode = None
        import habitat_sim
        import numpy as np
        from habitat_sim.utils.common import quat_from_coeffs
        self.hs, self.np = habitat_sim, np
        scene = inside(Path(episode['scene_id']).resolve(), self.scenes_root)
        navmesh = scene.with_suffix('.navmesh')
        assets = {'geometry': file_identity(scene), 'original_navmesh': file_identity(navmesh)}
        with scene.open('rb') as stream:
            header = stream.read(12)
        if len(header) != 12 or struct.unpack('<4sII', header) != (b'glTF', 2, scene.stat().st_size):
            raise ValueError('Invalid GLB container')
        reference = episode['reference']
        goals = reference.get('goals')
        if not isinstance(goals, list) or not goals:
            raise ValueError('LangMap episode needs evaluation goals')
        for goal in goals:
            if len(goal['position']) != 3 or not all(math.isfinite(float(x)) for x in goal['position']):
                raise ValueError('Invalid finite goal position')
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id, cfg.gpu_device_id, cfg.enable_physics = str(scene), self.options['gpu_device_id'], False
        dataset_config = self.options['scene_dataset_config_path']
        if dataset_config:
            cfg.scene_dataset_config_file = dataset_config
            assets['scene_dataset_config'] = file_identity(Path(dataset_config))
        sensor = habitat_sim.SensorSpec()
        sensor.uuid, sensor.sensor_type = 'rgb', habitat_sim.SensorType.COLOR
        sensor.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        sensor.resolution, sensor.position, sensor.gpu2gpu_transfer = [480, 640], [0.0, 1.25, 0.0], False
        sensor.parameters['hfov'] = '120'
        if float(sensor.parameters['hfov']) != 120:
            raise ValueError('Native HFOV did not persist')
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.height, agent_cfg.radius = 1.41, 0.17
        agent_cfg.sensor_specifications = [sensor]
        agent_cfg.action_space = {name: habitat_sim.agent.ActionSpec(name, habitat_sim.agent.ActuationSpec(amount=amount))
                                  for name, amount in [('move_forward', 0.25), ('turn_left', 30), ('turn_right', 30)]}
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent_cfg]))
        self.sim.seed(int(seed))
        settings = habitat_sim.NavMeshSettings()
        settings.set_defaults()
        for name, value in STRETCH.items():
            setattr(settings, name, value)
        if not self.sim.recompute_navmesh(self.sim.pathfinder, settings, include_static_objects=True) or not self.sim.pathfinder.is_loaded:
            raise RuntimeError('Stretch navmesh rebuild failed')
        if not self.sim.pathfinder.is_navigable(episode['start_position'], 0.5):
            raise ValueError('Raw task start is not navigable; no snapping is applied')
        state = habitat_sim.AgentState()
        state.position = np.asarray(episode['start_position'], dtype=np.float32)
        state.rotation = quat_from_coeffs(np.asarray(episode['start_rotation'], dtype=np.float64))
        self.agent = self.sim.get_agent(0)
        self.agent.set_state(state)
        actual = self.agent.get_state()
        if float(np.max(np.abs(actual.position - state.position))) > 0.0001:
            raise RuntimeError('Raw start position changed')
        actual_rotation = [*map(float, actual.rotation.imag), float(actual.rotation.real)]
        requested_rotation = episode['start_rotation']
        dot = abs(sum(a*b for a, b in zip(actual_rotation, requested_rotation)))
        norm = math.sqrt(sum(a*a for a in actual_rotation) * sum(a*a for a in requested_rotation))
        if not norm or math.degrees(2 * math.acos(min(1.0, dot/norm))) > 0.01:
            raise RuntimeError('Raw start rotation changed')
        self.previous_position = actual.position.astype(np.float64).copy()
        self.goals, self.step_count, self.path_length = goals, 0, 0.0
        self.initial_distance = self._distance()
        grouped = habitat_sim.MultiGoalShortestPath()
        grouped.requested_start = self.agent.get_state().position
        grouped.requested_ends = np.asarray([goal['position'] for goal in goals], dtype=np.float32)
        group_found = self.sim.pathfinder.find_path(grouped)
        group_distance = float(grouped.geodesic_distance)
        self.initial_grouped_distance = group_distance if group_found and math.isfinite(group_distance) else None
        self.reason, self.done = None, False
        self.episode_index += 1
        self.frame_dir = self.frames_root / ('episode-{:06d}'.format(self.episode_index))
        self.frame_dir.mkdir(exist_ok=False)
        self.episode = episode
        gl = ctypes.CDLL('libOpenGL.so.0')
        gl.glGetString.argtypes, gl.glGetString.restype = [ctypes.c_uint], ctypes.c_char_p
        renderer = {key: (gl.glGetString(code) or b'').decode() for key, code in (
            ('vendor', 0x1F00), ('renderer', 0x1F01), ('version', 0x1F02))}
        if 'NVIDIA' not in renderer['vendor'].upper():
            raise RuntimeError('Expected NVIDIA hardware rendering')
        self.asset_provenance = dict(assets, status='recorded', renderer=renderer,
                                    native_python=sys.version, stretch_navmesh_settings=STRETCH,
                                    navmesh_rebuilt_in_memory=True,
                                    goal_distance_method='minimum of per-goal one-endpoint MultiGoalShortestPath queries (Habitat-Lab 0.1.7)')
        # get_bounds() in the old binding produced invalid telemetry on HPC;
        # it is neither needed for simulation nor substituted with fake bounds.
        return dict(self._observation(), asset_provenance=self.asset_provenance)

    def _distance(self):
        return nearest_goal_distance(self.sim.pathfinder, self.agent.get_state().position,
                                     self.goals, self.hs.MultiGoalShortestPath)

    def _observation(self):
        image = self.sim.get_sensor_observations()['rgb']
        if image.shape[:2] != (480, 640) or str(image.dtype) != 'uint8':
            raise RuntimeError('Unexpected RGB sensor shape/type')
        frame = self.frame_dir / ('frame-{:06d}.png'.format(self.step_count))
        write_png(frame, image)
        return {'observation': {'step': self.step_count, 'sensors': {'rgb_path': str(frame)}}}

    def step(self, action):
        if self.episode is None or self.done:
            raise RuntimeError('Active reset required')
        names = {'forward': 'move_forward', 'left': 'turn_left', 'right': 'turn_right'}
        if action != 'stop':
            self.sim.step(names[action])
        self.step_count += 1
        position = self.agent.get_state().position.astype(self.np.float64)
        self.path_length += float(self.np.linalg.norm(position - self.previous_position))
        self.previous_position = position.copy()
        terminated = action == 'stop'
        truncated = not terminated and self.step_count >= self.options['max_steps']
        if terminated or truncated:
            self.done = True
            self.reason = 'stop' if terminated else 'max_episode_steps'
        return dict(self._observation(), terminated=terminated, truncated=truncated,
                    info={'position': position.tolist(), 'termination_reason': self.reason})

    def end_episode(self, reason):
        if self.episode is not None:
            self.reason, self.done = reason, True
        return {}

    def metrics(self):
        if self.episode is None:
            raise RuntimeError('Episode has not been reset')
        if file_identity(Path(self.asset_provenance['original_navmesh']['path']))['sha256'] != self.asset_provenance['original_navmesh']['sha256']:
            raise RuntimeError('Original navmesh changed on disk')
        result = final_position_metrics(self.initial_distance, self._distance(), self.path_length, self.reason)
        result.update(steps=self.step_count, navmesh_file_unchanged=True,
                      initial_grouped_goal_distance_for_audit_m=self.initial_grouped_distance)
        return result

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None
        self.episode = None
        return {}


def main():
    # Keep a dedicated protocol stream before redirecting C/C++ stdout logs.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    runtime = Runtime()
    try:
        for line in sys.stdin:
            request = json.loads(line)
            operation = request['operation']
            try:
                if operation not in ('configure', 'reset', 'step', 'end_episode', 'metrics', 'close'):
                    raise ValueError('Unknown worker operation')
                arguments = {k: v for k, v in request.items() if k not in ('id', 'operation')}
                result = getattr(runtime, operation)(**arguments)
                response = {'id': request['id'], 'ok': True, 'result': result}
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                response = {'id': request['id'], 'ok': False,
                            'error': type(error).__name__ + ': ' + str(error)}
            protocol.write(json.dumps(response, allow_nan=False) + '\n')
            protocol.flush()
            if operation == 'close':
                break
    finally:
        runtime.close()
        protocol.close()


if __name__ == '__main__':
    main()
