#!/usr/bin/env python3
"""Run a real Habitat-Sim public-scene rendering/action installation test.

This uses scripted actions, not a StreamVLN policy, and computes no R2R metrics.
It loads the distributed navmesh without recomputation. Sensor observations are
kept separate from display labels. Memory use is bounded while streaming MP4.
"""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import habitat_sim
import numpy as np
import quaternion
from PIL import Image

from export_demo import StreamVideoWriter, label_frame, verify_video


ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def gl_identity():
    try:
        gl = ctypes.CDLL(ctypes.util.find_library('GL'))
        gl.glGetString.argtypes = [ctypes.c_uint]
        gl.glGetString.restype = ctypes.c_char_p
        identity = {key: (gl.glGetString(enum) or b'').decode() for key, enum in [
            ('vendor', 0x1F00), ('renderer', 0x1F01), ('version', 0x1F02),
        ]}
        egl = ctypes.CDLL(ctypes.util.find_library('EGL'))
        egl.eglGetCurrentDisplay.restype = ctypes.c_void_p
        egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_int]
        egl.eglQueryString.restype = ctypes.c_char_p
        display = egl.eglGetCurrentDisplay()
        identity['egl_display_current'] = bool(display)
        identity['egl_vendor'] = (egl.eglQueryString(display, 0x3053) or b'').decode()
        identity['egl_version'] = (egl.eglQueryString(display, 0x3054) or b'').decode()
        return identity
    except Exception as exc:
        return {'query_error': str(exc)}


def gpu_process_identity():
    xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True)
    root = ET.fromstring(xml)
    result = []
    for gpu in root.findall('gpu'):
        for process in gpu.findall('./processes/process_info'):
            if process.findtext('pid') == str(os.getpid()):
                result.append({
                    'physical_minor_number': gpu.findtext('minor_number'),
                    'gpu_uuid': gpu.findtext('uuid'),
                    'gpu_name': gpu.findtext('product_name'),
                    'pci_bus_id': gpu.findtext('./pci/pci_bus_id'),
                    'pid': os.getpid(), 'type': process.findtext('type'),
                    'used_memory': process.findtext('used_memory'),
                })
    return result


def pose(state):
    return {'position': np.asarray(state.position).tolist(),
            'rotation_xyzw': list(map(float, [*state.rotation.imag, state.rotation.real]))}


def save_observation(path, rgb, depth, normalized, state, initial, camera):
    """Store original sensors and explicit transforms; never store labeled RGB."""
    rotation = quaternion.as_rotation_matrix(state.rotation)
    initial_rotation = quaternion.as_rotation_matrix(initial.rotation)
    agent_pose = np.eye(4)
    agent_pose[:3, :3] = rotation
    agent_pose[:3, 3] = state.position
    relative = initial_rotation.T @ (state.position - initial.position)
    gps = np.array([-relative[2], relative[0]], dtype=np.float32)
    heading = rotation.T @ initial_rotation @ np.array([0., 0., -1.])
    yaw = np.float32(np.arctan2(heading[0], -heading[2]))
    # Habitat-Lab EpisodicGPSSensor / EpisodicCompassSensor and the official
    # StreamVLN xyz_yaw_to_tf_matrix / get_axis_align_matrix conventions.
    tf = np.array([[np.cos(yaw), -np.sin(yaw), 0., gps[0]],
                   [np.sin(yaw), np.cos(yaw), 0., -gps[1]],
                   [0., 0., 1., camera['position'][1] + state.position[1] - initial.position[1]],
                   [0., 0., 0., 1.]])
    axis_align = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                          [0., -1., 0., 0.], [0., 0., 0., 1.]])
    focal = camera['width'] / (2 * np.tan(np.deg2rad(camera['hfov'] / 2)))
    intrinsic = np.array([[focal, 0., (camera['width'] - 1) / 2, 0.],
                          [0., focal, (camera['height'] - 1) / 2, 0.],
                          [0., 0., 1., 0.], [0., 0., 0., 1.]])
    np.savez_compressed(path, rgb=rgb, depth_m=depth, depth_normalized=normalized[..., None],
                        agent_pose_world=agent_pose, agent_position=state.position,
                        agent_rotation_xyzw=np.array(pose(state)['rotation_xyzw']),
                        gps=gps, compass=np.array([yaw]), intrinsic=intrinsic,
                        streamvln_pose=tf @ axis_align,
                        source=np.array('Habitat public scene raw sensor observation; not R2R episode'))


def camera_config(path):
    if path.suffix == '.json':
        full_config = json.loads(path.read_text())
    else:
        import yaml
        full_config = yaml.safe_load(path.read_text())
    config = full_config['habitat']['simulator']
    sensors = config['agents']['main_agent']['sim_sensors']
    rgb, depth = sensors['rgb_sensor'], sensors['depth_sensor']
    # This inherited default was verified in the checked-out Habitat-Lab 0.2.4
    # SimulatorSensorConfig; keep the source and its hash in the run metadata.
    schema = ROOT / 'src/habitat-lab/habitat-lab/habitat/config/default_structured_configs.py'
    expected = 'position: List[float] = field(default_factory=lambda: [0.0, 1.25, 0.0])'
    if expected not in schema.read_text():
        raise RuntimeError('Habitat default camera position changed; review the inherited config')
    for name in ['width', 'height', 'hfov']:
        if rgb[name] != depth[name]:
            raise RuntimeError(f'RGB and depth {name} differ; review camera configuration')
    return {
        'width': rgb['width'], 'height': rgb['height'], 'hfov': rgb['hfov'],
        'position': rgb.get('position', [0.0, 1.25, 0.0]),
        'forward_step_m': config['forward_step_size'], 'turn_degrees': config['turn_angle'],
        'depth_min_m': depth['min_depth'], 'depth_max_m': depth['max_depth'],
        'config_source': str(path), 'config_sha256': sha256(path),
        'original_yaml_provenance': full_config.get('_original_yaml_provenance'),
        'inherited_sensor_schema': str(schema), 'schema_sha256': sha256(schema),
        'depth_observation': 'Raw Habitat-Sim depth in metres; normalized [0,1] depth additionally checked using Habitat-Lab clamp/scale semantics',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-device-id', type=int, default=0)
    parser.add_argument('--expected-physical-gpu', type=int)
    parser.add_argument('--seed', type=int, default=20260915)
    parser.add_argument('--fps', type=int, default=6)
    parser.add_argument('--steps', type=int, default=48)
    parser.add_argument('--config', type=Path, default=ROOT / 'src/StreamVLN/config/vln_r2r.yaml')
    parser.add_argument('--scene', type=Path, default=ROOT / 'data/public/habitat-test-scenes_v1.0/skokloster-castle.glb')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/demos/public_render_gpu1')
    args = parser.parse_args()
    if args.steps < 12:
        parser.error('--steps must be >=12 to exercise translation and rotation')
    if args.output_dir.exists() and (args.output_dir / 'summary.json').exists():
        parser.error('Choose a new output directory to preserve previous test evidence')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    navmesh = args.scene.with_suffix('.navmesh')
    if not args.scene.is_file() or not navmesh.is_file():
        raise FileNotFoundError('Both the official public GLB and its existing navmesh are required')
    camera = camera_config(args.config)
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = str(args.scene)
    cfg.gpu_device_id = args.gpu_device_id
    cfg.enable_physics = False
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    sensor_specs = []
    for uuid, sensor_type in [('rgb', habitat_sim.SensorType.COLOR), ('depth', habitat_sim.SensorType.DEPTH)]:
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = uuid
        spec.sensor_type = sensor_type
        spec.resolution = [camera['height'], camera['width']]
        spec.position = camera['position']
        spec.hfov = camera['hfov']
        spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        sensor_specs.append(spec)
    agent_cfg.sensor_specifications = sensor_specs
    agent_cfg.action_space = {
        'move_forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=camera['forward_step_m'])),
        'turn_left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=camera['turn_degrees'])),
        'turn_right': habitat_sim.agent.ActionSpec('turn_right', habitat_sim.agent.ActuationSpec(amount=camera['turn_degrees'])),
    }
    start = time.perf_counter()
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent_cfg]))
    scene_load_seconds = time.perf_counter() - start
    records, gpu_samples = [], []
    video = args.output_dir / 'public_scene_installation_test.mp4'
    try:
        if not sim.pathfinder.is_loaded:
            raise RuntimeError('Distributed navmesh failed to load; no recomputation is permitted in this test')
        sim.seed(args.seed)
        sim.pathfinder.seed(args.seed)
        initial = habitat_sim.AgentState()
        initial.position = sim.pathfinder.get_random_navigable_point()
        agent = sim.initialize_agent(0, initial)
        identity = gl_identity()
        if identity.get('vendor') != 'NVIDIA Corporation':
            raise RuntimeError(f'NVIDIA hardware OpenGL renderer was not confirmed: {identity}')
        pattern = ['move_forward'] * 6 + ['turn_left'] * 6 + ['move_forward'] * 8 + ['turn_right'] * 12 + ['move_forward'] * 10 + ['turn_left'] * 6
        actions = [pattern[index % len(pattern)] for index in range(args.steps)]
        previous_rgb = None
        run_start = time.perf_counter()
        with StreamVideoWriter(video, camera['width'], camera['height'], args.fps) as writer, (args.output_dir / 'actions.jsonl').open('w') as logfile:
            for step in range(args.steps + 1):
                action = 'START' if step == 0 else actions[step - 1]
                tick = time.perf_counter()
                obs = sim.get_sensor_observations() if step == 0 else sim.step(action)
                elapsed = time.perf_counter() - tick
                rgb = np.asarray(obs['rgb'])[..., :3]
                depth = np.asarray(obs['depth'])
                if rgb.shape != (camera['height'], camera['width'], 3) or not np.isfinite(depth).all():
                    raise RuntimeError('Invalid sensor output')
                clipped = np.clip(depth, camera['depth_min_m'], camera['depth_max_m'])
                normalized = (clipped - camera['depth_min_m']) / (camera['depth_max_m'] - camera['depth_min_m'])
                rec = {'step': step, 'action': action, 'pose': pose(agent.get_state()),
                       'sensor_step_seconds': elapsed, 'rgb_std': float(rgb.std()),
                       'rgb_change_mae': None if previous_rgb is None else float(np.abs(rgb.astype(np.float32) - previous_rgb).mean()),
                       'depth_min_m': float(depth.min()), 'depth_max_m': float(depth.max()),
                       'normalized_depth_min': float(normalized.min()), 'normalized_depth_max': float(normalized.max()),
                       'collided': bool(obs.get('collided', False))}
                records.append(rec)
                logfile.write(json.dumps(rec) + '\n')
                logfile.flush()
                displayed = label_frame(rgb, [
                    'PUBLIC SCENE INSTALLATION TEST',
                    'NOT R2R benchmark | scripted actions',
                    f'Step {step}/{args.steps}: {action} | display {args.fps} fps',
                ])
                writer.write(displayed)
                if step in {0, args.steps // 2, args.steps}:
                    gpu_samples.append({'step': step, 'processes': gpu_process_identity()})
                    Image.fromarray(rgb).save(args.output_dir / f'rgb_step_{step:03d}.png')
                    np.save(args.output_dir / f'depth_step_{step:03d}.npy', depth)
                    Image.fromarray((normalized * 255).astype(np.uint8)).save(args.output_dir / f'depth_step_{step:03d}.png')
                if step in {0, 1, args.steps // 2, args.steps}:
                    save_observation(args.output_dir / f'observation_step_{step:03d}.npz',
                                     rgb, depth, normalized, agent.get_state(), initial, camera)
                previous_rgb = rgb.astype(np.float32)
        execution_seconds = time.perf_counter() - run_start
        positions = np.asarray([r['pose']['position'] for r in records])
        displacement = float(np.linalg.norm(positions - positions[0], axis=1).max())
        travelled = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
        rotations = np.asarray([r['pose']['rotation_xyzw'] for r in records])
        checks = {
            'nvidia_opengl': identity.get('vendor') == 'NVIDIA Corporation',
            'headless_egl': identity.get('egl_display_current') is True and identity.get('egl_vendor') == 'NVIDIA',
            'translation_observed': displacement > 0.05,
            'rotation_observed': bool(np.any(np.abs(rotations - rotations[0]) > 0.01)),
            'rgb_nonuniform': all(r['rgb_std'] > 1 for r in records),
            'rgb_changed': any((r['rgb_change_mae'] or 0) > 1 for r in records),
            'depth_nonconstant': all(r['depth_max_m'] > r['depth_min_m'] for r in records),
        }
        observed_gpus = sorted({p['physical_minor_number'] for s in gpu_samples for p in s['processes'] if p['type'] in {'G', 'C+G'}})
        if args.expected_physical_gpu is not None:
            checks['expected_physical_gpu'] = str(args.expected_physical_gpu) in observed_gpus
        summary = {
            'status': 'passed' if all(checks.values()) else 'failed',
            'scope': 'Public scene installation test; scripted actions; no StreamVLN policy inference; no R2R metrics',
            'habitat_sim_version': habitat_sim.__version__, 'pid': os.getpid(),
            'numpy_version': np.__version__,
            'display': os.environ.get('DISPLAY'), 'wayland_display': os.environ.get('WAYLAND_DISPLAY'),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'habitat_gpu_device_id': args.gpu_device_id, 'expected_physical_gpu': args.expected_physical_gpu,
            'opengl': identity, 'gpu_process_samples': gpu_samples, 'observed_graphics_gpus': observed_gpus,
            'seed': args.seed, 'scene': str(args.scene), 'scene_sha256': sha256(args.scene),
            'navmesh': str(navmesh), 'navmesh_sha256': sha256(navmesh), 'navmesh_recomputed': False,
            'camera': camera, 'scene_load_seconds': scene_load_seconds,
            'execution_and_video_seconds': execution_seconds,
            'sensor_step_total_seconds': sum(r['sensor_step_seconds'] for r in records),
            'step_count': args.steps, 'frame_count': len(records), 'display_fps': args.fps,
            'trajectory_length_m': travelled, 'maximum_displacement_m': displacement,
            'collision_count': sum(r['collided'] for r in records), 'checks': checks,
            'video': str(video), 'video_verification': verify_video(video),
        }
        (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))
        if not all(checks.values()):
            raise RuntimeError(f'Render acceptance checks failed: {checks}')
    finally:
        sim.close()


if __name__ == '__main__':
    main()
