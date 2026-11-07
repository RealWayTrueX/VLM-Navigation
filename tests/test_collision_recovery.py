"""Collision recovery (SV2 record, extension 5): escape after forward moves that do not move the agent."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import collision_recovery as cr  # noqa: E402

STAY, AHEAD = (0.0, 0.0, 0.0), (0.0, 0.0, -0.25)
PREFERS_RIGHT = {'STOP': -9.0, '↑': -0.1, '←': -4.0, '→': -3.0}


class CollisionRecovery(unittest.TestCase):
    def blocked(self, recovery, count, turn_between=False):
        for _ in range(count):
            recovery.moved(cr.FORWARD, STAY, STAY)
            if turn_between:
                recovery.moved(cr.LEFT, STAY, STAY)

    def test_off_never_changes_a_chunk(self):
        recovery = cr.CollisionRecovery()
        self.blocked(recovery, 10)
        self.assertEqual(recovery.review(40, [1, 1, 1, 1], PREFERS_RIGHT), ([1, 1, 1, 1], None))
        self.assertIsNone(recovery.config())
        self.assertIsNone(recovery.end_episode())

    def test_escapes_after_k_blocked_moves_with_turns_between(self):
        recovery = cr.CollisionRecovery('escape', 4)
        self.blocked(recovery, 3, turn_between=True)
        self.assertIsNone(recovery.review(12, [1, 1, 1, 1], PREFERS_RIGHT)[1])
        self.blocked(recovery, 1)
        actions, event = recovery.review(16, [2, 1, 3, 1], PREFERS_RIGHT)
        self.assertEqual(actions, [cr.RIGHT, cr.RIGHT, cr.FORWARD, cr.FORWARD])
        self.assertEqual((event['decision'], event['side'], event['blocked_run'], event['replaced']),
                         ('escape', 'right', 4, [2, 1, 3, 1]))

    def test_a_forward_that_moves_ends_the_run_and_the_side(self):
        recovery = cr.CollisionRecovery('escape', 4)
        self.blocked(recovery, 4)
        recovery.review(16, [1], PREFERS_RIGHT)
        recovery.moved(cr.FORWARD, STAY, AHEAD)
        self.assertEqual((recovery.run, recovery.side), (0, None))
        self.assertIsNone(recovery.review(20, [1, 1, 1, 1], PREFERS_RIGHT)[1])

    def test_repeated_escapes_keep_the_side(self):
        recovery = cr.CollisionRecovery('escape', 4)
        self.blocked(recovery, 4)
        recovery.review(16, [1, 1, 1, 1], PREFERS_RIGHT)
        self.blocked(recovery, 2)  # the escape's own forward moves were blocked as well
        actions, event = recovery.review(20, [1, 1, 1, 1], {'←': -0.5, '→': -6.0})
        self.assertEqual((actions[0], event['side']), (cr.RIGHT, 'right'))
        self.assertEqual(recovery.end_episode()['escapes'], 2)

    def test_leaves_stops_and_turning_chunks_to_the_navigator(self):
        recovery = cr.CollisionRecovery('escape', 4)
        self.blocked(recovery, 6)
        self.assertIsNone(recovery.review(24, [0], PREFERS_RIGHT)[1])
        self.assertIsNone(recovery.review(24, [2, 2, 2, 2], PREFERS_RIGHT)[1])
        self.assertIsNone(recovery.review(24, [], PREFERS_RIGHT)[1])

    def test_ties_and_missing_probabilities_turn_left(self):
        recovery = cr.CollisionRecovery('escape', 1)
        self.blocked(recovery, 1)
        self.assertEqual(recovery.review(4, [1, 1, 1, 1], None)[0][0], cr.LEFT)

    def test_blocked_run_of_a_record(self):
        positions = [STAY, STAY, STAY, AHEAD, AHEAD, AHEAD]
        self.assertEqual(cr.blocked_run([1, 1, 1, 1, 2], positions), 1)
        self.assertEqual(cr.blocked_run([1, 2, 1, 1, 1], [STAY] * 3 + [AHEAD] * 3), 2)  # the third move moved
        self.assertEqual(cr.blocked_run([1, 2, 1], [STAY] * 4), 2)

    def test_settings(self):
        self.assertEqual(cr.settings('escape', 4), {'protocol': cr.PROTOCOL, 'mode': 'escape', 'blocked': 4,
                                                    'turns': 2, 'moves': 2})
        with self.assertRaises(ValueError):
            cr.settings('wiggle')
        with self.assertRaises(ValueError):
            cr.settings('escape', 0)


class RunIdentity(unittest.TestCase):
    """The recovery settings are part of the immutable run fingerprint."""
    def test_recovery_changes_the_fingerprint(self):
        import contextlib
        import io
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import eval_support

        def command_output(command, **kwargs):
            if command[:2] == ['git', 'ls-files']:
                return 'eval.py\n'
            if command[:2] == ['git', 'rev-parse']:
                return 'test-commit\n'
            return 'test-package==1.0\n'

        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            for folder in ('src/StreamVLN', 'configs', 'weights/model', 'data/datasets/r2r/val_unseen'):
                (fixture / folder).mkdir(parents=True)
            (fixture / 'src/StreamVLN/eval.py').write_text('source')
            (fixture / 'configs/vln_r2r.yaml').write_text('config')
            (fixture / 'weights/model/config.json').write_text('{}')
            (fixture / 'data/datasets/r2r/val_unseen/val_unseen.json.gz').write_bytes(b'annotation')
            manifest = fixture / 'manifest.json'
            manifest.write_text(json.dumps({'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
                                            'episodes': [{'scene_id': 'mp3d/a/a.glb', 'episode_id': '1'}]}))
            metadata = {}
            with patch('eval_support.subprocess.check_output', side_effect=command_output), \
                    contextlib.redirect_stdout(io.StringIO()):
                for mode in ('none', 'escape'):
                    args = SimpleNamespace(project_root=str(fixture), run_dir=str(fixture / f'run_{mode}'),
                                           manifest=str(manifest), model=str(fixture / 'weights/model'),
                                           config=str(fixture / 'configs/vln_r2r.yaml'), seed=20260915,
                                           save_video=False, gpus='0', sim_gpu_ids='0', resume=False,
                                           recovery=mode, recovery_blocked=4)
                    self.assertEqual(eval_support.prepare_run(args), 0)
                    metadata[mode] = json.loads((fixture / f'run_{mode}/run_metadata.json').read_text())
            self.assertNotIn('recovery', metadata['none']['identity']['parameters'])
            self.assertEqual(metadata['escape']['identity']['parameters']['recovery'], cr.settings('escape', 4))
            self.assertIn('collision_recovery_sha256', metadata['escape']['identity'])
            self.assertNotEqual(metadata['none']['config_fingerprint'], metadata['escape']['config_fingerprint'])


if __name__ == '__main__':
    unittest.main()
