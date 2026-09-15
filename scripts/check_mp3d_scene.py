#!/usr/bin/env python3
"""Read-only acceptance of locally supplied MP3D scenes for an R2R manifest.

Run inside the optional Habitat environment. The script downloads nothing,
never regenerates or writes a navmesh, and never loads a navigation policy.
It checks and renders every selected start, saving a bounded number per scene.
All diagnostic artifacts are written below the explicitly selected runtime root.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import traceback


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def relative_scene(value):
    parts = Path(value).parts
    parts = parts[-3:]
    if len(parts) != 3 or parts[0] != 'mp3d' or parts[1] in {'.', '..'} or parts[2] != parts[1] + '.glb':
        raise ValueError('Expected scene layout mp3d/{scene}/{scene}.glb')
    return Path(*parts)


def identity(episode):
    return str(relative_scene(episode.scene_id)), str(episode.episode_id)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--config', type=Path, help='Default: runtime-root/configs/vln_r2r.yaml')
    parser.add_argument('--upstream-root', type=Path, help='Default: VLN_STREAMVLN_ROOT or runtime-root/src/StreamVLN')
    parser.add_argument('--output-dir', type=Path, help='New directory inside runtime-root; defaults to a timestamped outputs folder')
    parser.add_argument('--gpu-device-id', type=int, default=0)
    parser.add_argument('--expected-physical-gpu', type=int)
    parser.add_argument('--save-per-scene', type=int, default=1,
                        help='Save this many rendered starts per scene; all selected starts are checked')
    args = parser.parse_args()
    if args.save_per_scene < 1:
        parser.error('--save-per-scene must be positive')
    runtime = args.runtime_root.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    config_path = (args.config or runtime / 'configs/vln_r2r.yaml').expanduser().resolve()
    upstream = (args.upstream_root or Path(os.environ.get('VLN_STREAMVLN_ROOT', str(runtime / 'src/StreamVLN')))).expanduser().resolve()
    output = (args.output_dir or runtime / 'outputs' / ('mp3d_scene_check_' + time.strftime('%Y%m%dT%H%M%S'))).expanduser().resolve()
    if not output.is_relative_to(runtime):
        parser.error('--output-dir must resolve inside --runtime-root')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'started', 'scope': 'MP3D scene and R2R-start installation acceptance; no policy inference or benchmark run',
              'manifest': str(manifest_path), 'config': str(config_path),
              'gpu_device_id': args.gpu_device_id,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'navigability_max_y_delta_m': 0.5,
              'navmesh_recomputed': False, 'scenes': [], 'episodes': []}
    env = None
    started = time.perf_counter()
    try:
        report['manifest_sha256'] = sha256(manifest_path)
        report['config_sha256'] = sha256(config_path)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('dataset') != 'R2R_VLNCE_v1-3' or manifest.get('split') != 'val_unseen':
            raise ValueError('This acceptance entry point requires the locked R2R_VLNCE_v1-3 val_unseen manifest')
        requested = [(str(relative_scene(row['scene_id'])), str(row['episode_id'])) for row in manifest['episodes']]
        if len(set(requested)) != len(requested) or len(requested) != manifest['expected_episodes']:
            raise ValueError('Manifest has duplicate identities or an inconsistent expected count')
        scene_order = list(dict.fromkeys(scene for scene, _ in requested))
        check_order = [key for scene in scene_order for key in requested if key[0] == scene]
        report['diagnostic_order'] = 'Group by first-occurring scene, preserving manifest order within each scene; original manifest unchanged'
        report['expected_episodes'] = len(requested)
        scene_files = {}
        scene_root = (runtime / 'data/scene_datasets').resolve()
        for scene_id in dict.fromkeys(scene for scene, _ in requested):
            glb = (scene_root / scene_id).resolve()
            navmesh = glb.with_suffix('.navmesh')
            if not glb.is_relative_to(scene_root) or not navmesh.is_relative_to(scene_root):
                raise ValueError('Scene path escapes the runtime scene directory')
            if not glb.is_file() or not navmesh.is_file():
                raise FileNotFoundError(f'Existing GLB and original navmesh are required: {glb}')
            with glb.open('rb') as stream:
                header = stream.read(12)
            magic, version, declared_size = struct.unpack('<4sII', header)
            if magic != b'glTF' or version != 2 or declared_size != glb.stat().st_size:
                raise ValueError(f'Invalid or incomplete GLB container: {glb}')
            item = {'scene_id': scene_id, 'glb': str(glb), 'glb_bytes': glb.stat().st_size,
                    'glb_sha256': sha256(glb), 'navmesh': str(navmesh),
                    'navmesh_bytes': navmesh.stat().st_size, 'navmesh_sha256_before': sha256(navmesh),
                    'saved_starts': 0}
            report['scenes'].append(item)
            scene_files[scene_id] = item
        sys.path[:0] = [str(upstream), str(upstream / 'streamvln')]
        import habitat
        import habitat_sim
        import numpy as np
        from PIL import Image
        from habitat_baselines.config.default import get_config
        from habitat_extensions import measures  # Register the locked Oracle measures.
        from omegaconf import OmegaConf
        from vln_robot.backends.habitat import _renderer_identity, _physical_graphics_devices
        # Habitat-Sim can recompute an in-memory navmesh if agent dimensions
        # differ from the loaded mesh. Abort that path instead of accepting it.
        def reject_navmesh_recompute(*_args, **_kwargs):
            raise RuntimeError('Read-only acceptance forbids in-memory navmesh recomputation')
        habitat_sim.Simulator.recompute_navmesh = reject_navmesh_recompute
        report['in_memory_navmesh_recompute_guard'] = True
        cfg = get_config(str(config_path))
        with habitat.config.read_write(cfg):
            cfg.habitat.dataset.split = manifest['split']
            cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = args.gpu_device_id
        annotation = Path(str(cfg.habitat.dataset.data_path).format(split=manifest['split'])).resolve()
        annotation_hash = sha256(annotation)
        if annotation_hash != manifest['annotation_sha256']:
            raise ValueError('Annotation hash differs from the locked manifest')
        if Path(cfg.habitat.dataset.scenes_dir).resolve() != scene_root:
            raise ValueError('Configuration scene root differs from the explicit runtime root')
        report['annotation_sha256'] = annotation_hash
        dataset = habitat.make_dataset(cfg.habitat.dataset.type, config=cfg.habitat.dataset)
        by_key = {identity(ep): ep for ep in dataset.episodes}
        missing = [key for key in requested if key not in by_key]
        if missing:
            raise ValueError(f'Manifest identities absent from the loaded dataset: {missing}')
        dataset.episodes = [by_key[key] for key in check_order]
        sensor_cfg = cfg.habitat.simulator.agents.main_agent.sim_sensors
        report['protocol'] = {'max_episode_steps': cfg.habitat.environment.max_episode_steps,
                              'success_distance_m': cfg.habitat.task.measurements.success.success_distance,
                              'forward_step_m': cfg.habitat.simulator.forward_step_size,
                              'turn_angle_deg': cfg.habitat.simulator.turn_angle,
                              'rgb_sensor': OmegaConf.to_container(sensor_cfg.rgb_sensor, resolve=True),
                              'depth_sensor': OmegaConf.to_container(sensor_cfg.depth_sensor, resolve=True),
                              'lab_sensors': list(cfg.habitat.task.lab_sensors)}
        expected = (cfg.habitat.environment.max_episode_steps == 500 and
                    cfg.habitat.task.measurements.success.success_distance == 3.0 and
                    cfg.habitat.task.measurements.distance_to_goal.distance_to == 'POINT' and
                    cfg.habitat.simulator.forward_step_size == 0.25 and
                    cfg.habitat.simulator.turn_angle == 15 and
                    bool(sensor_cfg.depth_sensor.normalize_depth))
        for sensor in (sensor_cfg.rgb_sensor, sensor_cfg.depth_sensor):
            expected = expected and (sensor.width == 640 and sensor.height == 480 and
                                     sensor.hfov == 79 and list(sensor.position) == [0.0, 1.25, 0.0])
        if not expected:
            raise ValueError('Resolved task or sensor configuration differs from the locked formal R2R protocol')
        init_start = time.perf_counter()
        env = habitat.Env(config=cfg, dataset=dataset)
        report['env_initialize_seconds'] = time.perf_counter() - init_start
        for key in check_order:
            episode = by_key[key]
            scene_record = scene_files[key[0]]
            env.current_episode = episode
            reset_start = time.perf_counter()
            obs = env.reset()
            reset_seconds = time.perf_counter() - reset_start
            finder = env.sim.pathfinder
            if not finder.is_loaded:
                raise RuntimeError(f'Original navmesh did not load: {key[0]}')
            start = np.asarray(episode.start_position, dtype=np.float32)
            snapped = finder.snap_point(start)
            nav_ok = bool(finder.is_navigable(start, max_y_delta=0.5))
            row = {'scene_id': key[0], 'episode_id': key[1], 'reset_seconds': reset_seconds,
                   'start_is_navigable': nav_ok, 'start_position_unchanged': bool(np.array_equal(env.sim.get_agent_state().position, start)),
                   'original_start_position': start.tolist(),
                   'nearest_navmesh_position': snapped.tolist() if np.isfinite(snapped).all() else None,
                   'navmesh_offset_xyz_m': (snapped - start).tolist() if np.isfinite(snapped).all() else None,
                   'snap_distance_m': float(np.linalg.norm(snapped - start)) if np.isfinite(snapped).all() else None,
                   'sensor_shapes': {k: list(v.shape) for k, v in obs.items() if isinstance(v, np.ndarray)},
                   'observation_keys': sorted(obs),
                   'all_numeric_sensors_finite': all(bool(np.isfinite(v).all()) for v in obs.values() if isinstance(v, np.ndarray)),
                   'rgb_std': float(obs['rgb'].std()), 'depth_min': float(obs['depth'].min()),
                   'depth_max': float(obs['depth'].max())}
            scalar_metrics = {k: float(v) for k, v in env.get_metrics().items()
                              if isinstance(v, (int, float, np.number))}
            row['finite_initial_scoring_metrics'] = all(bool(np.isfinite(v)) for v in scalar_metrics.values())
            row['initial_scoring_metrics'] = {k: v if np.isfinite(v) else None for k, v in scalar_metrics.items()}
            if scene_record['saved_starts'] < args.save_per_scene:
                stem = key[0].split('/')[1] + '_' + key[1]
                Image.fromarray(obs['rgb']).save(output / (stem + '_rgb.png'))
                np.savez_compressed(output / (stem + '_observations.npz'),
                                    **{k: v for k, v in obs.items() if isinstance(v, np.ndarray)})
                row['saved_observation_prefix'] = stem
                scene_record['saved_starts'] += 1
            report['episodes'].append(row)
            row['passed'] = nav_ok and row['start_position_unchanged'] and row['all_numeric_sensors_finite'] and row['finite_initial_scoring_metrics']
            if len(report['episodes']) % 100 == 0 or len(report['episodes']) == len(requested):
                progress = {'checked_episodes': len(report['episodes']), 'expected_episodes': len(requested),
                            'failed_episodes': sum(not item['passed'] for item in report['episodes']),
                            'current_scene': key[0], 'elapsed_seconds': time.perf_counter() - started}
                dump(output / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
        report['renderer'] = _renderer_identity()
        report['physical_graphics_devices'] = _physical_graphics_devices()
        if report['renderer']['vendor'] != 'NVIDIA Corporation' or report['renderer']['egl_vendor'] != 'NVIDIA':
            raise RuntimeError('NVIDIA headless rendering was not confirmed')
        if args.expected_physical_gpu is not None and args.expected_physical_gpu not in {d['physical_gpu'] for d in report['physical_graphics_devices']}:
            raise RuntimeError('Physical rendering GPU differs from the requested acceptance device')
        for item in report['scenes']:
            item['navmesh_sha256_after'] = sha256(item['navmesh'])
            if item['navmesh_sha256_after'] != item['navmesh_sha256_before']:
                raise RuntimeError('Navmesh file changed during acceptance')
        report['checked_episode_count'] = len(report['episodes'])
        report['failed_episode_count'] = sum(not row['passed'] for row in report['episodes'])
        if report['failed_episode_count']:
            raise RuntimeError(f"{report['failed_episode_count']} starts failed navigation/sensor checks; see per-episode exact offsets")
        report['status'] = 'passed'
        report['elapsed_seconds'] = time.perf_counter() - started
        dump(output / 'report.json', report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc),
                      traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started)
        dump(output / 'report.json', report)
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
