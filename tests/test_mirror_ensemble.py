"""Mirror ensemble of the frozen navigator (SV2 record, extension 7)."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import mirror_ensemble as me  # noqa: E402


def logprobs(**probabilities):
    """First-action log-probabilities keyed like the evaluator's record; unnamed actions share what is left."""
    named = {'STOP': probabilities.get('stop'), '↑': probabilities.get('forward'),
             '←': probabilities.get('left'), '→': probabilities.get('right')}
    unnamed = [symbol for symbol, p in named.items() if p is None]
    rest = max(1 - sum(p for p in named.values() if p is not None), 1e-9) / max(len(unnamed), 1)
    return {symbol: math.log(rest if p is None else p) for symbol, p in named.items()}


class MirrorInstruction(unittest.TestCase):
    def test_swaps_directions_and_keeps_case(self):
        self.assertEqual(me.mirror_instruction('Turn left, then RIGHT. Left of the sofa is the door on your right.'),
                         'Turn right, then LEFT. Right of the sofa is the door on your left.')

    def test_keeps_adverbial_right_and_the_verb_left(self):
        text = 'Walk to the right of the bed and stop right there. Wait right by the door you just left.'
        self.assertEqual(me.mirror_instruction(text),
                         'Walk to the left of the bed and stop right there. Wait right by the door you just left.')

    def test_keeps_words_that_only_contain_left_or_right(self):
        self.assertEqual(me.mirror_instruction('the rightmost door, brightly lit'), 'the rightmost door, brightly lit')

    def test_mirroring_twice_restores_the_directions(self):
        text = 'Exit left, turn right at the hall and take a slight left.'
        self.assertEqual(me.mirror_instruction(me.mirror_instruction(text)), text)


class Choose(unittest.TestCase):
    def test_agreeing_first_actions_keep_the_usual_reply(self):
        self.assertEqual(me.choose([1, 1, 2], [1, 3, 3], logprobs(forward=0.6), logprobs(forward=0.9)),
                         ('usual', None))

    def test_the_more_probable_first_action_wins(self):
        usual, mirrored = logprobs(left=0.5, forward=0.4), logprobs(forward=0.8, left=0.1)
        chosen, scores = me.choose([me.LEFT], [me.FORWARD], usual, mirrored)
        self.assertEqual(chosen, 'mirrored')
        self.assertAlmostEqual(scores['↑'], 0.6)
        self.assertAlmostEqual(scores['←'], 0.3)

    def test_a_tie_keeps_the_usual_reply(self):
        chosen, _ = me.choose([me.STOP], [me.FORWARD], logprobs(stop=0.6, forward=0.4), logprobs(stop=0.4, forward=0.6))
        self.assertEqual(chosen, 'usual')

    def test_a_reply_without_actions_loses(self):
        self.assertEqual(me.choose([], [me.LEFT], None, None), ('mirrored', None))
        self.assertEqual(me.choose([me.LEFT], [], None, None), ('usual', None))
        self.assertEqual(me.choose([], [], None, None), ('usual', None))

    def test_mirrored_logprobs_are_keyed_by_the_real_turn(self):
        mapped = me.mirror_logprobs({'STOP': -3.0, '↑': -1.0, '←': -0.5, '→': -2.0})
        self.assertEqual(mapped, {'STOP': -3.0, '↑': -1.0, '→': -0.5, '←': -2.0})
        self.assertIsNone(me.mirror_logprobs(None))


class Review(unittest.TestCase):
    def test_counts_and_events(self):
        ensemble = me.MirrorEnsemble('mirror')
        self.assertEqual(ensemble.review(0, [1, 1, 1, 1], [1, 1, 1, 1], None, None), ([1, 1, 1, 1], None))
        executed, event = ensemble.review(4, [2, 1, 1, 1], [1, 1, 1, 1], logprobs(left=0.4, forward=0.35),
                                          logprobs(forward=0.9, left=0.05))
        self.assertEqual(executed, [1, 1, 1, 1])
        self.assertEqual(event['decision'], 'mirrored')
        executed, event = ensemble.review(8, [1, 1, 2, 2], [1, 1, 1, 1], logprobs(forward=0.9), logprobs(forward=0.9))
        self.assertEqual((executed, event['decision'], event['scores']), ([1, 1, 2, 2], 'usual', None))
        summary = ensemble.end_episode()
        self.assertEqual((summary['calls'], summary['differing_replies'], summary['differing_first_actions'],
                          summary['mirrored_chosen']), (3, 2, 1, 1))

    def test_off_has_no_settings_and_no_record(self):
        self.assertFalse(me.MirrorEnsemble().active)
        self.assertIsNone(me.MirrorEnsemble().end_episode())
        self.assertIsNone(me.settings('none'))
        with self.assertRaises(ValueError):
            me.settings('flip')

    def test_the_ensemble_changes_the_fingerprint(self):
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
                for mode in ('none', 'mirror'):
                    args = SimpleNamespace(project_root=str(fixture), run_dir=str(fixture / f'run_{mode}'),
                                           manifest=str(manifest), model=str(fixture / 'weights/model'),
                                           config=str(fixture / 'configs/vln_r2r.yaml'), seed=20260915,
                                           save_video=False, gpus='0', sim_gpu_ids='0', resume=False, ensemble=mode)
                    self.assertEqual(eval_support.prepare_run(args), 0)
                    metadata[mode] = json.loads((fixture / f'run_{mode}/run_metadata.json').read_text())
            self.assertNotIn('ensemble', metadata['none']['identity']['parameters'])
            self.assertEqual(metadata['mirror']['identity']['parameters']['ensemble'], me.settings('mirror'))
            self.assertIn('mirror_ensemble_sha256', metadata['mirror']['identity'])
            self.assertNotEqual(metadata['none']['config_fingerprint'], metadata['mirror']['config_fingerprint'])


if __name__ == '__main__':
    unittest.main()
