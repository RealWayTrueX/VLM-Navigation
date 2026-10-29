"""Look-back stopping analysis (SV2 record) on fabricated runs; not navigation results."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
import analyze_lookback as al  # noqa: E402
from eval_support import append_jsonl, atomic_json, episode_key, fingerprint, sha256_file, stable_seed  # noqa: E402
from test_memory_probe_analysis import EPISODES  # noqa: E402

LOOK = {'protocol': 'streamvln-lookback-v1', 'mode': 'retreat', 'distance': 0.75}


def straight(steps):
    """Poses before and after each of `steps` forward actions along z, 0.25 m each."""
    return [{'position': [0.0, 0.0, 0.25 * i]} for i in range(steps + 1)]


def stopped(steps):
    """`steps` forward actions, then STOP, which leaves the agent where it is."""
    return straight(steps) + [straight(steps)[-1]]


def row_for(actions, trajectory, success, distance, termination='stop', lookback=None):
    return {'actions': actions, 'trajectory': trajectory, 'termination_reason': termination,
            'metrics': {'success': success, 'spl': 0.9 * success, 'oracle_success': 1, 'distance_to_goal': distance},
            'lookback': lookback}


def make_run(root, name, episodes, look=None):
    run = Path(root) / name
    run.mkdir()
    atomic_json(run / 'manifest.json', {'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen', 'episodes': EPISODES})
    parameters = {'num_frames': 32, 'num_history': 8, 'num_future_steps': 4, 'model_max_length': 4096,
                  'seed': 20260915, 'memory_mode': 'uniform', 'prompt_arm': 'none'}
    if look:
        parameters['lookback'] = look
    identity = {'manifest_sha256': sha256_file(run / 'manifest.json'), 'annotation_sha256': 'annotation',
                'config_sha256': 'config', 'model': [], 'model_integrity': None, 'parameters': parameters}
    signature = fingerprint(identity)
    atomic_json(run / 'run_metadata.json', {'run_id': name, 'config_fingerprint': signature, 'identity': identity})
    for index, fields in enumerate(episodes):
        ep = EPISODES[index]
        key = episode_key(ep)
        row = dict(ep, episode_key=key, instruction_id=None, dataset='R2R_VLNCE_v1-3', split='val_unseen',
                   run_id=name, config_fingerprint=signature, status='completed', steps=len(fields['actions']),
                   seed=stable_seed(20260915, key), episode_instruction='private instruction text',
                   elapsed_seconds=10.0, inference_seconds=2.0, inference_calls=3, peak_gpu_allocated_bytes=100,
                   **fields)
        append_jsonl(run / f'rank_{index % 2}.jsonl', row)
    (run / 'exitcode').write_text('0\n')
    (run / 'launcher_exitcode').write_text('0\n')
    return run


def baseline_episodes():
    """0: overshoots, stops at 3.5 m after passing 2 m; 1: stops at 1 m; 2: stops short at 3.5 m; 3: never stops."""
    return [row_for([1] * 6 + [0], stopped(6), 0, 3.5),
            row_for([1] * 6 + [0], stopped(6), 1, 1.0),
            row_for([1] * 6 + [0], stopped(6), 0, 3.5),
            row_for([1] * 500, straight(500), 0, 9.0, termination='max_episode_steps')]


GEOMETRY = {  # distance to the goal at each pose of each baseline episode
    0: [5.0, 4.0, 3.0, 2.0, 2.5, 3.0, 3.5, 3.5],   # inside at pose 3, then out again
    1: [5.0, 4.5, 4.0, 3.5, 2.8, 2.0, 1.0, 1.0],
    2: [6.5, 6.0, 5.5, 5.0, 4.5, 4.0, 3.5, 3.5],
    3: [9.0] * 501}


class Scoring(unittest.TestCase):
    def test_retreat_lands_on_the_latest_pose_far_enough_back(self):
        row = baseline_episodes()[0]
        success, spl, changed = al.score_retreat(row, GEOMETRY[0], 5.0, 0.75)
        # stop at pose 6 (path 1.5 m); 0.75 m back is pose 3 at 2.0 m: success, path 1.5 + 0.75
        self.assertEqual((success, changed), (True, True))
        self.assertAlmostEqual(spl, 5.0 / 5.0)  # shortest 5.0 m is longer than the 2.25 m walked
        self.assertIsNone(al.score_retreat(row, GEOMETRY[0], 5.0, 2.0))  # path too short
        self.assertIsNone(al.score_retreat(baseline_episodes()[3], GEOMETRY[3], 9.0, 0.5))  # never stopped

    def test_early_stop_truncates_at_the_first_confident_decision(self):
        row = baseline_episodes()[0]
        self.assertEqual(al.score_early(row, GEOMETRY[0], {0: 0.01, 4: 0.3}, 5.0, 0.2)[:2], (True, 1.0))
        self.assertIsNone(al.score_early(row, GEOMETRY[0], {0: 0.01, 4: 0.1}, 5.0, 0.2))
        self.assertIsNone(al.score_early(row, GEOMETRY[0], {6: 0.9}, 5.0, 0.2))  # the stop decision itself

    def test_offline_candidates_against_the_gate_off_run(self):
        with tempfile.TemporaryDirectory() as root:
            baseline = make_run(root, 'baseline', baseline_episodes())
            keys = [episode_key(ep) for ep in EPISODES]
            geometry = {key: {'distances': GEOMETRY[i], 'shortest': GEOMETRY[i][0]} for i, key in enumerate(keys)}
            append_jsonl(baseline / 'trace_rank_0.jsonl', {'status': 'generation', 'episode_key': keys[0], 'step': 4,
                                                           'decision_logprobs': {'action_at_first_action': {'STOP': -1.0}}})
            report = al.offline(baseline, None, resamples=50, geometry=geometry)
        self.assertEqual(report['final_distance_check_max_error_m'], 0.0)
        by = {(c['family'], c['parameter']): c for c in report['candidates']}
        # 0.75 m: episode 0 gained, episode 1 lost (pose 3 is 3.5 m away), episode 2 still fails
        self.assertEqual(by[('retreat', 0.75)]['flips'], {'gained': 1, 'lost': 1})
        self.assertEqual(by[('retreat', 0.5)]['flips'], {'gained': 1, 'lost': 0})  # pose 4 at 2.5 m and 2.8 m
        self.assertEqual(by[('early', 0.3)]['flips'], {'gained': 1, 'lost': 0})  # P(STOP) 0.37 at step 4
        self.assertEqual(by[('early', 0.3)]['changed'], 1)
        self.assertEqual(len(report['candidates']), len(al.DISTANCES) + len(al.THRESHOLDS))


class Online(unittest.TestCase):
    def test_online_run_pairs_with_the_baseline_and_reports_landing(self):
        episodes = baseline_episodes()
        back = [1] * 6 + [2] * 12 + [1] * 3 + [0]
        event = {'step': 6, 'trigger': 'stop', 'target_step': 3, 'return_actions': 15, 'landing_error_m': 0.1,
                 'goal_distance_at_landing_m': 2.1}
        returned = straight(6) + [{'position': [0.0, 0.0, 1.5]}] * 12 + \
            [{'position': [0.0, 0.0, z]} for z in (1.25, 1.0, 0.75, 0.75)]
        online = [row_for(back, returned, 1, 2.1, lookback={'mode': 'retreat', 'event': event})] + episodes[1:]
        with tempfile.TemporaryDirectory() as root:
            baseline = make_run(root, 'baseline', episodes)
            run = make_run(root, 'retreat', online, LOOK)
            report = al.online(baseline, run, resamples=50)
            changed = [dict(online[0], actions=[2] + back[1:])] + episodes[1:]
            broken = al.online(baseline, make_run(root, 'broken', changed, LOOK), resamples=10)
            with self.assertRaisesRegex(ValueError, 'look-back'):
                al.online(baseline, baseline, resamples=10)
        summary = report['summary']
        self.assertEqual((summary['flips'], summary['determinism']['prefix_mismatches']),
                         ({'gained': 1, 'lost': 0}, 0))
        self.assertEqual((summary['events']['returns'], summary['events']['landing_within_0_25_m']), (1, 1.0))
        self.assertEqual(broken['summary']['determinism']['prefix_mismatches'], 1)


class Selection(unittest.TestCase):
    def test_family_winners_and_primary(self):
        def candidate(family, parameter, delta):
            return {'family': family, 'parameter': parameter, 'delta_sr': {'delta': delta}}
        offline = {'candidates': [candidate('retreat', 0.5, 0.01), candidate('retreat', 1.0, 0.03),
                                  candidate('retreat', 1.5, 0.03), candidate('early', 0.1, 0.03),
                                  candidate('early', 0.2, 0.03)]}
        judge = [{'run': 'l1', 'lookback': {'mode': 'judge', 'window': 1.0}, 'summary': {'delta_sr': {'delta': 0.02}}}]
        result = al.select(offline, judge)
        self.assertEqual(result['winners']['retreat']['parameter'], 1.0)  # tie: smaller distance
        self.assertEqual(result['winners']['early']['parameter'], 0.2)  # tie: larger threshold
        self.assertEqual(result['primary']['family'], 'early')  # tie between families: early first
        self.assertEqual(result['winners']['judge']['run'], 'l1')


if __name__ == '__main__':
    with mock.patch.dict('os.environ'):
        unittest.main()
