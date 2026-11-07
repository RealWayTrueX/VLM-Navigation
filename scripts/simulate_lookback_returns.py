#!/usr/bin/env python3
"""Execute look-back returns in habitat-sim, for offline scoring (SV2 record, extension).

A return does not consult the navigator: the agent turns around in place and replays its own actions
in reverse order (lookback.return_actions). Its outcome therefore follows from the simulator alone.
For every candidate step of a render_lookback_views.py index, this script sets the agent to its
recorded stop pose, executes the return to that step with the evaluator's action space (forward
0.25 m, turns of 15 degrees, sliding along the navmesh) and records the landing pose, its distance
to the target pose and its geodesic distance to the goal. As a check of the action space, each
episode's recorded actions are first replayed from its start pose against the recorded trajectory.

Usage: simulate_lookback_returns.py --run DIR --data-root DIR --index-dir DIR [--shard I/N]
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_benchmark import read_verified_run  # noqa: E402
import analyze_lookback as al  # noqa: E402

NAMES = {al.lookback.FORWARD: 'move_forward', al.lookback.LEFT: 'turn_left', al.lookback.RIGHT: 'turn_right'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--index-dir', required=True, type=Path)
    parser.add_argument('--shard', default='0/1', help='I/N: scenes with index I modulo N')
    args = parser.parse_args(argv)
    shard, shards = (int(v) for v in args.shard.split('/'))
    import habitat_sim
    import quaternion  # noqa: F401  (registers np.quaternion)

    index = {e['episode_key']: e for part in sorted(args.index_dir.glob('index_*of*.json'))
             for e in json.loads(part.read_text())['episodes']}
    _, rows, _ = read_verified_run(args.run)
    rows = [r for r in rows if r['episode_key'] in index]
    split = json.loads(rows[0]['episode_key'])[1]
    with gzip.open(args.data_root / 'datasets' / 'r2r' / split / f'{split}.json.gz', 'rt') as stream:
        goals = {(e['scene_id'], str(e['episode_id'])): e['goals'][0]['position'] for e in json.load(stream)['episodes']}
    scenes = sorted({json.loads(r['episode_key'])[2] for r in rows})
    results = {}
    for number, scene in enumerate(scenes):
        if number % shards != shard:
            continue
        cfg = habitat_sim.SimulatorConfiguration()
        cfg.scene_id = str(args.data_root / 'scene_datasets' / scene)
        cfg.gpu_device_id = -1
        cfg.enable_physics = False
        cfg.allow_sliding = True
        if hasattr(cfg, 'create_renderer'):
            cfg.create_renderer = False
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = []
        agent_cfg.action_space = {
            'move_forward': habitat_sim.agent.ActionSpec('move_forward', habitat_sim.agent.ActuationSpec(amount=0.25)),
            'turn_left': habitat_sim.agent.ActionSpec('turn_left', habitat_sim.agent.ActuationSpec(amount=15.0)),
            'turn_right': habitat_sim.agent.ActionSpec('turn_right', habitat_sim.agent.ActuationSpec(amount=15.0)),
        }
        sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent_cfg]))
        agent = sim.initialize_agent(0)

        def place(pose):
            state = habitat_sim.AgentState()
            state.position = np.array(pose['position'], dtype=np.float32)
            state.rotation = np.quaternion(*pose['rotation_wxyz'])
            agent.set_state(state)

        def geodesic(point, goal):
            path = habitat_sim.ShortestPath()
            path.requested_start, path.requested_end = np.array(point, dtype=np.float32), np.array(goal, dtype=np.float32)
            return float(path.geodesic_distance) if sim.pathfinder.find_path(path) else math.inf

        for row in rows:
            key = json.loads(row['episode_key'])
            if key[2] != scene:
                continue
            entry, trajectory = index[row['episode_key']], row['trajectory']
            stop = entry['stop']
            goal = goals[(key[2], key[3])]
            place(trajectory[0])
            replay_error = 0.0
            for step, action in enumerate(row['actions'][:stop]):
                sim.step(NAMES[action])
                replay_error = max(replay_error, float(np.linalg.norm(
                    agent.get_state().position - np.array(trajectory[step + 1]['position']))))
            positions = [state['position'] for state in trajectory[:stop + 1]]
            returns = {}
            for target in sorted(int(s) for s in entry['path_back'] if int(s) != stop):
                plan = al.lookback.return_actions(row['actions'][:stop], positions, target)
                place(trajectory[stop])
                for action in plan:
                    sim.step(NAMES[action])
                landing = agent.get_state().position
                returns[str(target)] = {
                    'plan': len(plan), 'landing_error_m': float(np.linalg.norm(landing - np.array(positions[target]))),
                    'landing_goal_distance': geodesic(landing, goal)}
            results[row['episode_key']] = {'replay_max_error_m': replay_error, 'returns': returns}
        sim.close()
        print('simulated', scene, flush=True)
    out = args.index_dir / f'returns_{shard}of{shards}.json'
    out.write_text(json.dumps(results) + '\n')
    errors = [r['replay_max_error_m'] for r in results.values()]
    landing = [v['landing_error_m'] for r in results.values() for v in r['returns'].values()]
    print(f'episodes {len(results)}; replay max error {max(errors, default=0):.4f} m; returns {len(landing)}, '
          f'within 0.25 m {sum(x < 0.25 for x in landing)}, max landing error {max(landing, default=0):.3f} m -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
