"""Optional Habitat-Sim RGB-D backend for unscored navigation diagnostics.

Importing this module does not import Habitat, NumPy, or a model. The optional
runtime dependencies are imported only when the backend is constructed.
Episodic GPS/compass follow Habitat-Lab 0.2.4's conventions. Reference goals are
never added to observations, and this backend does not calculate benchmark SR.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

from vln_robot.contracts import Action, Observation, Transition
from vln_robot.provenance import file_identity


def _distributed_navmesh_simulator(habitat_sim, config):
    """Reject Simulator's automatic fallback before it rebuilds a navmesh."""
    class GuardedSimulator(habitat_sim.Simulator):
        def recompute_navmesh(self, *_args, **_kwargs):
            raise RuntimeError('Distributed navmesh is missing, invalid, or incompatible; automatic recomputation is disabled')

    return GuardedSimulator(config)


def _renderer_identity():
    """Inspect the current context, without guessing from installed libraries."""
    gl = ctypes.CDLL(ctypes.util.find_library('GL'))
    gl.glGetString.argtypes = [ctypes.c_uint]
    gl.glGetString.restype = ctypes.c_char_p
    identity = {name: (gl.glGetString(value) or b'').decode() for name, value in (
        ('vendor', 0x1F00), ('renderer', 0x1F01), ('version', 0x1F02))}
    egl = ctypes.CDLL(ctypes.util.find_library('EGL'))
    egl.eglGetCurrentDisplay.restype = ctypes.c_void_p
    egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_int]
    egl.eglQueryString.restype = ctypes.c_char_p
    display = egl.eglGetCurrentDisplay()
    identity['egl_current'] = bool(display)
    identity['egl_vendor'] = (egl.eglQueryString(display, 0x3053) or b'').decode()
    identity['egl_version'] = (egl.eglQueryString(display, 0x3054) or b'').decode()
    return identity


def _physical_graphics_devices():
    try:
        xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True, timeout=15)
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    found = []
    for gpu in ET.fromstring(xml).findall('gpu'):
        for proc in gpu.findall('./processes/process_info'):
            if proc.findtext('pid') == str(os.getpid()) and proc.findtext('type') in {'G', 'C+G'}:
                found.append({'physical_gpu': int(gpu.findtext('minor_number')),
                              'uuid': gpu.findtext('uuid'), 'type': proc.findtext('type'),
                              'memory': proc.findtext('used_memory')})
    return found


class HabitatBackend:
    """Actual RGB-D rendering and discrete actions; no benchmark goal scoring.

    Scene geometry and its distributed .navmesh must already exist. ``gpu_device_id``
    is the CUDA-visible simulator ordinal; ``expected_physical_gpu`` optionally
    checks the physical NVIDIA card by querying the running graphics process.
    """

    def __init__(self, *, width=640, height=480, hfov=79, camera_height=1.25,
                 forward_step=0.25, turn_angle=15, depth_min_m=0.0,
                 depth_max_m=10.0, gpu_device_id=0, max_steps=500,
                 scenes_root=None, require_nvidia=True, expected_physical_gpu=None):
        try:
            import habitat_sim
            import numpy as np
            import quaternion
        except ImportError as exc:
            raise ImportError('HabitatBackend requires the optional Habitat-Sim runtime; use the documented separate environment.') from exc
        if width <= 0 or height <= 0 or not 0 < hfov < 180 or max_steps <= 0:
            raise ValueError('Invalid camera dimensions, field of view, or step limit')
        if forward_step <= 0 or turn_angle <= 0 or depth_max_m <= depth_min_m:
            raise ValueError('Invalid action magnitude or depth range')
        self._hs, self._np, self._quat = habitat_sim, np, quaternion
        self.width, self.height, self.hfov = int(width), int(height), float(hfov)
        self.camera_height = float(camera_height)
        self.forward_step, self.turn_angle = float(forward_step), float(turn_angle)
        self.depth_min_m, self.depth_max_m = float(depth_min_m), float(depth_max_m)
        self.gpu_device_id, self.max_steps = int(gpu_device_id), int(max_steps)
        self.scenes_root = Path(scenes_root).expanduser().resolve() if scenes_root else None
        self.require_nvidia, self.expected_physical_gpu = require_nvidia, expected_physical_gpu
        focal = self.width / (2 * np.tan(np.deg2rad(self.hfov / 2)))
        self._intrinsic = np.array([[focal, 0, (self.width - 1) / 2, 0],
                                    [0, focal, (self.height - 1) / 2, 0],
                                    [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        self._sim = None
        self._telemetry = {}
        self.asset_provenance = {'status': 'scene_not_loaded'}

    def reset(self, episode, seed):
        self.close()
        self._telemetry = {}
        self.asset_provenance = {'status': 'scene_not_loaded'}
        self._done = True
        hs, np = self._hs, self._np
        scene_text = os.path.expandvars(episode.scene_id)
        if '$' in scene_text:
            raise ValueError('An environment variable in scene_id is unresolved')
        scene = Path(scene_text).expanduser()
        if not scene.is_absolute():
            if self.scenes_root is None:
                raise ValueError('Relative scene_id requires an explicit scenes_root')
            scene = (self.scenes_root / scene).resolve()
            if not scene.is_relative_to(self.scenes_root):
                raise ValueError('Relative scene_id escapes scenes_root')
        scene = scene.resolve()
        if not scene.is_file() or not scene.with_suffix('.navmesh').is_file():
            raise FileNotFoundError(f'Both scene geometry and the distributed navmesh are required: {scene}')
        self.asset_provenance = {
            'status': 'recorded', 'scope': 'scene geometry and distributed navmesh bytes before reset; external scene dependencies are not enumerated',
            'geometry': file_identity(scene),
            'navmesh': file_identity(scene.with_suffix('.navmesh'))}
        cfg = hs.SimulatorConfiguration()
        cfg.scene_id, cfg.gpu_device_id, cfg.enable_physics = str(scene), self.gpu_device_id, False
        agent_cfg = hs.agent.AgentConfiguration()
        sensors = []
        for name, kind in [('rgb', hs.SensorType.COLOR), ('depth', hs.SensorType.DEPTH)]:
            spec = hs.CameraSensorSpec()
            spec.uuid, spec.sensor_type = name, kind
            spec.resolution = [self.height, self.width]
            spec.hfov = self.hfov
            spec.position = [0, self.camera_height, 0]
            spec.sensor_subtype = hs.SensorSubType.PINHOLE
            sensors.append(spec)
        agent_cfg.sensor_specifications = sensors
        agent_cfg.action_space = {
            'move_forward': hs.agent.ActionSpec('move_forward', hs.agent.ActuationSpec(amount=self.forward_step)),
            'turn_left': hs.agent.ActionSpec('turn_left', hs.agent.ActuationSpec(amount=self.turn_angle)),
            'turn_right': hs.agent.ActionSpec('turn_right', hs.agent.ActuationSpec(amount=self.turn_angle)),
        }
        start = time.perf_counter()
        try:
            self._sim = _distributed_navmesh_simulator(hs, hs.Configuration(cfg, [agent_cfg]))
            if not self._sim.pathfinder.is_loaded:
                raise RuntimeError('Distributed navmesh failed to load; this backend never regenerates it')
            self._sim.seed(seed)
            self._sim.pathfinder.seed(seed)
            initial = hs.AgentState()
            initial.position = (np.asarray(episode.start_position, dtype=np.float32)
                                if episode.start_position is not None
                                else self._sim.pathfinder.get_random_navigable_point())
            rotation = episode.start_rotation if episode.start_rotation is not None else [0., 0., 0., 1.]
            if len(rotation) != 4 or not np.isclose(np.linalg.norm(rotation), 1.0, atol=1e-5):
                raise ValueError('start_rotation must be a unit quaternion in xyzw order')
            initial.rotation = self._quat.quaternion(rotation[3], *rotation[:3])
            self._agent = self._sim.initialize_agent(0, initial)
            actual = self._agent.get_state()
            self._initial_position = actual.position.copy()
            self._initial_rotation = actual.rotation.copy()
            self._previous_position = actual.position.copy()
            self._step, self._done = 0, False
            renderer = _renderer_identity()
            graphics = _physical_graphics_devices()
            if self.require_nvidia and (renderer['vendor'] != 'NVIDIA Corporation' or renderer['egl_vendor'] != 'NVIDIA'):
                raise RuntimeError(f'NVIDIA headless EGL was not confirmed: {renderer}')
            if self.expected_physical_gpu is not None and int(self.expected_physical_gpu) not in {g['physical_gpu'] for g in graphics}:
                raise RuntimeError(f'Expected physical graphics GPU {self.expected_physical_gpu}; observed {graphics}')
            self._telemetry = {'scoring': 'unscored', 'steps': 0, 'path_length_m': 0.0,
                               'collisions': 0, 'termination_reason': None,
                               'scene_load_seconds': time.perf_counter() - start,
                               'renderer': renderer, 'graphics_devices': graphics,
                               'navmesh_recomputed': False,
                               'in_memory_navmesh_recompute_guard': True}
            return self._observation(self._sim.get_sensor_observations())
        except Exception:
            self.close()
            raise

    def _rotate(self, rotation, vector):
        pure = self._quat.quaternion(0., 0., 0., 0.)
        pure.imag = vector
        return (rotation * pure * rotation.inverse()).imag

    def _observation(self, raw):
        np = self._np
        state = self._agent.get_state()
        position = self._rotate(self._initial_rotation.inverse(), state.position - self._initial_position)
        gps = np.array([-position[2], position[0]], dtype=np.float32)
        heading = self._rotate(state.rotation.inverse() * self._initial_rotation, np.array([0, 0, -1]))
        yaw = np.float32(np.arctan2(heading[0], -heading[2]))
        rgb = np.asarray(raw['rgb'])[..., :3].copy()
        depth = np.asarray(raw['depth'], dtype=np.float32).copy()
        if rgb.dtype != np.uint8 or not np.isfinite(depth).all():
            raise RuntimeError('Invalid RGB/depth sensor data')
        sensors = {'rgb': rgb, 'depth_m': depth, 'gps': gps, 'compass': yaw,
                   'height': float(state.position[1] - self._initial_position[1]),
                   'camera_height': self.camera_height, 'intrinsic': self._intrinsic.copy(),
                   'depth_min_m': self.depth_min_m, 'depth_max_m': self.depth_max_m,
                   'forward_step_m': self.forward_step, 'turn_angle_deg': self.turn_angle}
        return Observation(sensors=sensors, step=self._step)

    def step(self, action):
        if self._sim is None or self._done:
            raise RuntimeError('reset() is required before stepping an inactive episode')
        action = Action(action)
        terminated = action == Action.STOP
        names = {Action.FORWARD: 'move_forward', Action.LEFT: 'turn_left', Action.RIGHT: 'turn_right'}
        raw = self._sim.get_sensor_observations() if terminated else self._sim.step(names[action])
        self._step += 1
        state = self._agent.get_state()
        # Accumulate from double-precision positions, matching a reconstructed
        # trajectory's length rather than rounding each segment to float32.
        displacement = state.position.astype(self._np.float64) - self._previous_position.astype(self._np.float64)
        self._telemetry['path_length_m'] += float(self._np.linalg.norm(displacement))
        self._previous_position = state.position.copy()
        self._telemetry['collisions'] += int(bool(raw.get('collided', False)))
        self._telemetry['steps'] = self._step
        truncated = not terminated and self._step >= self.max_steps
        self._done = terminated or truncated
        reason = 'stop' if terminated else 'max_episode_steps' if truncated else None
        self._telemetry['termination_reason'] = reason
        info = {'position': state.position.tolist(),
                'rotation_xyzw': [*map(float, state.rotation.imag), float(state.rotation.real)],
                'collided': bool(raw.get('collided', False)), 'termination_reason': reason}
        return Transition(observation=self._observation(raw), terminated=terminated,
                          truncated=truncated, info=info)

    def metrics(self):
        return dict(self._telemetry)

    def end_episode(self, reason):
        """Observe runner termination, including its independent step limit."""
        self._done = True
        self._telemetry['runner_termination_reason'] = reason
        if self._telemetry.get('termination_reason') is None:
            self._telemetry['termination_reason'] = reason

    def close(self):
        if self._sim is not None:
            self._sim.close()
            self._sim = None
