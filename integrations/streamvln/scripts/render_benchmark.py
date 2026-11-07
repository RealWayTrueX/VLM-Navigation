"""Time Habitat-Sim rendering and environment steps on this GPU, without the policy model.

Diagnostic for a new machine (HPC-M0): for each phase it prints one JSON line with wall and
CPU seconds per call, for each sensor's draw and draw+readback, the full observation,
env.step and get_metrics; then again while a CUDA context holds model-sized memory, and
while CUDA matmuls run. It writes no run outputs and its timings are never scores.
"""
import argparse
import json
import resource
import sys
import threading
import time
from pathlib import Path

import habitat
from habitat_baselines.config.default import get_config as get_habitat_config

TURN_LEFT = 2


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def timed(label, fn, repeat, condition):
    fn()  # the first call compiles shaders and uploads textures
    wall, cpu = time.perf_counter(), cpu_seconds()
    for _ in range(repeat):
        fn()
    wall, cpu = time.perf_counter() - wall, cpu_seconds() - cpu
    print(json.dumps({'condition': condition, 'phase': label, 'repeat': repeat,
                      'wall_per_call': wall / repeat, 'cpu_per_call': cpu / repeat}), flush=True)


def time_scene(env, condition, repeat):
    sensors = env.sim._Simulator__sensors[0]  # habitat-sim keeps the agent's sensor suite private
    for name, sensor in sensors.items():
        timed(f'{name} draw', sensor.draw_observation, repeat, condition)
        timed(f'{name} draw+readback', lambda s=sensor: (s.draw_observation(), s.get_observation()),
              repeat, condition)
    timed('get_sensor_observations', env.sim.get_sensor_observations, repeat, condition)
    timed('env.step(turn left)', lambda: env.step(TURN_LEFT), repeat, condition)
    timed('env.get_metrics', env.get_metrics, repeat, condition)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--habitat-config', required=True)
    parser.add_argument('--streamvln-root', type=Path, default=Path('.'),
                        help='StreamVLN checkout whose measures the task config names')
    parser.add_argument('--scenes', type=int, default=2, help='Time the first episode of this many scenes')
    parser.add_argument('--repeat', type=int, default=10)
    parser.add_argument('--gpu', type=int, default=0,
                        help='Habitat EGL CUDA device; -1 lets EGL pick its first device (e.g. Mesa llvmpipe)')
    parser.add_argument('--cuda-gb', type=float, default=18,
                        help='CUDA memory held during the later passes (about one policy model); 0 skips them')
    parser.add_argument('--save-frames', type=Path,
                        help='Save the first RGB (PNG) and depth (NPY) observation of each scene here')
    args = parser.parse_args(argv)
    # The evaluator registers OracleSuccess and OracleNavigationError on import, from its own directory.
    sys.path.insert(0, str(args.streamvln_root.resolve() / 'streamvln'))
    from habitat_extensions import measures  # noqa: F401
    config = get_habitat_config(args.habitat_config)
    with habitat.config.read_write(config):
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = args.gpu
    dataset = habitat.make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
    firsts = {}
    for episode in dataset.episodes:
        firsts.setdefault(episode.scene_id, episode)
    dataset.episodes = list(firsts.values())[:args.scenes]
    env = habitat.Env(config=config, dataset=dataset)
    for episode in dataset.episodes:
        started = time.perf_counter()
        observations = env.reset()
        print(json.dumps({'phase': 'reset', 'scene': episode.scene_id, 'episode_id': episode.episode_id,
                          'wall': time.perf_counter() - started}), flush=True)
        if args.save_frames:
            import numpy as np
            from PIL import Image
            args.save_frames.mkdir(parents=True, exist_ok=True)
            stem = args.save_frames / f'{Path(episode.scene_id).stem}_{episode.episode_id}'
            Image.fromarray(observations['rgb']).save(f'{stem}_rgb.png')
            np.save(f'{stem}_depth.npy', observations['depth'])
        time_scene(env, 'no CUDA context', args.repeat)
    if args.cuda_gb:
        import torch
        device = torch.device('cuda', 0)
        held = torch.empty(int(args.cuda_gb * 2**30), dtype=torch.uint8, device=device)
        torch.cuda.synchronize(device)
        time_scene(env, f'CUDA context holding {args.cuda_gb:g} GB', args.repeat)
        stop = threading.Event()

        def busy():
            matrix = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
            while not stop.is_set():
                matrix @ matrix
                torch.cuda.synchronize(device)

        worker = threading.Thread(target=busy, daemon=True)
        worker.start()
        time_scene(env, 'while CUDA matmuls run', args.repeat)
        stop.set()
        worker.join()
        del held
    env.close()


if __name__ == '__main__':
    main()
