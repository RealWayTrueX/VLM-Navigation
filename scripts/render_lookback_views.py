#!/usr/bin/env python3
"""Render the views that look-back can choose from, for offline judge scoring (SV2 record, extension).

For every episode of a recorded gate-off run that ended with STOP, the candidates are the executed
stop (step T), the retreat target of R (the latest pose at least --distance metres of path before T)
and the keyframes (decision-call poses) within --window metres of path before T. Each view is
rendered at its recorded pose with the navigator's camera (640x480, HFOV 79, 1.25 m above the agent;
habitat-sim, CPU or GPU renderer). The index stores, for scoring only, the true geodesic distance to
the goal at every candidate; the judge never sees it.

Usage: render_lookback_views.py --run DIR --data-root DIR --output DIR [--shard I/N] [--gpu-device -1]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_benchmark import read_verified_run  # noqa: E402
import analyze_lookback as al  # noqa: E402


def decision_steps(run_dir):
    """{episode key: set of steps with a navigator decision call}, from the traces of any patch version."""
    found = {}
    for path in sorted(Path(run_dir).glob('trace_rank_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('status') == 'generation':
                    found.setdefault(row['episode_key'], set()).add(int(row['step']))
    return found


def candidates(row, distances, called, distance, window):
    """(stop step, retreat target, [(keyframe step, path back in m)]) of one episode, or None."""
    if row['termination_reason'] == 'max_episode_steps':
        return None
    stop = len(row['actions']) - 1
    positions = [state['position'] for state in row['trajectory'][:stop + 1]]
    back = al.lookback.path_back(positions)
    target = al.lookback.retreat_target(positions, distance)
    keyframes = [(k, back[k]) for k in sorted(called) if k < stop and back[k] <= window]
    steps = sorted({stop, *(k for k, _ in keyframes), *([] if target is None else [target])})
    plans = {s: 0 if s == stop else len(al.lookback.return_actions(row['actions'][:stop], positions, s)) for s in steps}
    return stop, target, keyframes, back, steps, plans


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--distance', type=float, default=1.0)
    parser.add_argument('--window', type=float, default=3.0)
    parser.add_argument('--shard', default='0/1', help='I/N: render scenes with index I modulo N')
    parser.add_argument('--gpu-device', type=int, default=-1, help='-1: CPU renderer')
    args = parser.parse_args(argv)
    shard, shards = (int(v) for v in args.shard.split('/'))

    _, rows, _ = read_verified_run(args.run)
    geometry = al.episode_geometry(rows, args.data_root)
    decisions = decision_steps(args.run)
    scenes = sorted({json.loads(r['episode_key'])[2] for r in rows})
    mine = {scene for index, scene in enumerate(scenes) if index % shards == shard}
    frames = args.output / 'frames'
    frames.mkdir(parents=True, exist_ok=True)

    import habitat_sim
    from PIL import Image
    index = []
    for scene in sorted(mine):
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id = str(args.data_root / 'scene_datasets' / scene)
        cfg.gpu_device_id = args.gpu_device
        cfg.enable_physics = False
        rgb = habitat_sim.CameraSensorSpec()
        rgb.uuid, rgb.sensor_type = 'rgb', habitat_sim.SensorType.COLOR
        rgb.resolution, rgb.hfov, rgb.position = [480, 640], 79, [0.0, 1.25, 0.0]
        agent_cfg = habitat_sim.agent.AgentConfiguration(sensor_specifications=[rgb])
        sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent_cfg]))
        agent = sim.initialize_agent(0)
        for row in rows:
            key = json.loads(row['episode_key'])
            if key[2] != scene:
                continue
            g = geometry[row['episode_key']]
            found = candidates(row, g['distances'], decisions.get(row['episode_key'], set()), args.distance, args.window)
            if found is None:
                continue
            stop, target, keyframes, back, steps, plans = found
            name = f'{Path(scene).stem}_{key[3]}'
            for step in steps:
                path = frames / f'{name}_step{step:03d}.png'
                if not path.exists():
                    pose = row['trajectory'][step]
                    state = habitat_sim.AgentState()
                    state.position = np.array(pose['position'], dtype=np.float32)
                    state.rotation = np.quaternion(*pose['rotation_wxyz'])
                    agent.set_state(state)
                    Image.fromarray(sim.get_sensor_observations()['rgb'][..., :3]).save(path)
            index.append({
                'episode_key': row['episode_key'], 'name': name, 'scene': al.scene_name(row['episode_key']),
                'instruction': row['episode_instruction'], 'stop': stop, 'retreat_target': target,
                'keyframes': [[k, b] for k, b in keyframes], 'path_back': {str(s): back[s] for s in steps},
                'goal_distance': {str(s): g['distances'][s] for s in steps},
                'return_actions': {str(s): plans[s] for s in steps},
                'path_length': back[0], 'shortest': g['shortest'],
                'success_baseline': float(row['metrics']['success']), 'spl_baseline': float(row['metrics']['spl'])})
        sim.close()
        print('rendered', scene, flush=True)
    if shard == 0:  # outcome of every episode, also those that never stopped, for the paired scoring
        outcomes = {r['episode_key']: {'success': float(r['metrics']['success']), 'spl': float(r['metrics']['spl'])}
                    for r in rows}
        (args.output / 'baseline_outcomes.json').write_text(json.dumps(outcomes) + '\n')
    out = args.output / f'index_{shard}of{shards}.json'
    out.write_text(json.dumps({'run': args.run.name, 'distance': args.distance, 'window': args.window,
                               'renderer': 'cpu' if args.gpu_device < 0 else f'gpu{args.gpu_device}',
                               'episodes': index}, indent=1) + '\n')
    print('episodes', len(index), '->', out)
    return 0


if __name__ == '__main__':
    import quaternion  # noqa: F401  (registers np.quaternion)
    sys.exit(main())
