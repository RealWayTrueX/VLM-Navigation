"""Pairing of probe-gate, collision-recovery and mirror-ensemble runs with the baseline (SV2 record, extensions 4,
5 and 7)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import analyze_probe_gate  # noqa: E402

SCENE = 'mp3d/aaa/aaa.glb'


def key(episode):
    return json.dumps(['R2R_VLNCE_v1-3', 'val_unseen', SCENE, episode, None], separators=(',', ':'))


def row(episode, actions, success, termination='stop', gate=None, recovery=None, ensemble=None):
    return {'status': 'completed', 'episode_key': key(episode), 'actions': actions, 'termination_reason': termination,
            'metrics': {'success': float(success), 'spl': 0.5 * success}, 'stop_gate': gate, 'recovery': recovery,
            'ensemble': ensemble}


def write_run(folder, rows):
    folder.mkdir()
    (folder / 'rank_0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


class ProbeGateAnalysis(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        write_run(self.root / 'base', [
            row('1', [1, 1, 0], 1), row('2', [1, 2, 1, 0], 0), row('3', [1] * 6, 0, termination='max_episode_steps'),
            row('4', [3, 0], 1)])
        rejected = {'events': [{'decision': 'reject', 'step': 3, 'goal_distance_m': 5.0},
                               {'decision': 'accept', 'step': 9, 'reason': 'rejection_cap'}]}
        escaped = {'events': [{'decision': 'escape', 'step': 4}, {'decision': 'escape', 'step': 8}]}
        write_run(self.root / 'run', [
            row('2', [1, 2, 1, 2, 1, 1, 1, 1, 1, 0], 1, gate=rejected),
            row('3', [1, 1, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 0], 1, recovery=escaped)])

    def tearDown(self):
        self.dir.cleanup()

    def analyze(self, *extra):
        output = self.root / f'report{len(list(self.root.glob("report*")))}.json'
        with contextlib.redirect_stdout(io.StringIO()):
            analyze_probe_gate.main(['--baseline-run', str(self.root / 'base'), '--run', str(self.root / 'run'),
                                     '--output', str(output), *extra])
        return json.loads(output.read_text())

    def test_pairs_runs_with_the_baseline_and_counts_interventions(self):
        report = self.analyze()
        self.assertEqual((report['episodes'], report['episodes_in_runs'], report['prefix_mismatches']), (4, 2, 0))
        self.assertEqual((report['gained'], report['lost']), (2, 0))
        self.assertAlmostEqual(report['delta_sr']['delta'], 0.5)
        gate, recovery = report['gate'], report['recovery']
        self.assertEqual((gate['rejections'], gate['rejected_wrong'], gate['rejected_wrong_then_success']), (1, 1, 1))
        self.assertEqual(recovery, {'episodes': 1, 'escapes': 2, 'gained': 1, 'lost': 0, 'baseline_step_limit': 1,
                                    'baseline_step_limit_now_stopped': 1})

    def test_actions_before_the_first_intervention_must_match(self):
        (self.root / 'run' / 'rank_0.jsonl').write_text(json.dumps(row('1', [2, 1, 0], 1)) + '\n')
        self.assertEqual(self.analyze()['prefix_mismatches'], 1)

    def test_an_executed_mirrored_reply_is_an_intervention(self):
        mirrored = {'mode': 'mirror', 'calls': 3, 'differing_replies': 2, 'differing_first_actions': 2,
                    'mirrored_chosen': 1, 'events': [{'step': 0, 'decision': 'usual'}, {'step': 4, 'decision': 'mirrored'}]}
        (self.root / 'run' / 'rank_0.jsonl').write_text(json.dumps(row('1', [1, 1, 1, 1, 2, 0], 0, ensemble=mirrored)) + '\n')
        report = self.analyze()
        self.assertEqual((report['prefix_mismatches'], report['lost']), (1, 1))  # differs from the baseline at step 2
        self.assertEqual(report['ensemble'], {'calls': 3, 'differing_first_actions': 2, 'mirrored_chosen': 1,
                                              'episodes_with_mirrored': 1})
        self.assertEqual(analyze_probe_gate.first_intervention(row('1', [1], 0, ensemble=mirrored)), 4)

    def test_within_restricts_the_episodes(self):
        manifest = self.root / 'third.json'
        manifest.write_text(json.dumps({'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
                                        'episodes': [{'scene_id': SCENE, 'episode_id': '3'},
                                                     {'scene_id': SCENE, 'episode_id': '4'}]}))
        report = self.analyze('--within', str(manifest))
        self.assertEqual((report['episodes'], report['episodes_in_runs'], report['gained']), (2, 1, 1))
        self.assertEqual(report['gate']['rejections'], 0)

    def test_errors_of_the_given_prefix_can_count_as_failures(self):
        error = {'status': 'technical_error', 'episode_key': key('1'), 'error_message': 'memory_session_misaligned: x'}
        other = {'status': 'technical_error', 'episode_key': key('4'), 'error_message': 'CUDA error'}
        with (self.root / 'run' / 'rank_0.jsonl').open('a') as f:
            f.write(json.dumps(error) + '\n' + json.dumps(other) + '\n')
        report = self.analyze()
        self.assertEqual((report['counted_as_failure'], report['lost']), ([], 0))  # both keep the baseline's outcome
        report = self.analyze('--count-as-failure', 'memory_session_misaligned')
        self.assertEqual((report['counted_as_failure'], report['episodes_in_runs'], report['lost']), ([key('1')], 2, 1))
        self.assertAlmostEqual(report['delta_sr']['delta'], 0.25)


if __name__ == '__main__':
    unittest.main()
