"""Warm-up before the navigator's first decision (SV2 record, extension 6)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import warmup  # noqa: E402


class Warmup(unittest.TestCase):
    def test_spin_turns_once_around_and_ends_at_the_start_heading(self):
        actions = warmup.Warmup('spin').actions()
        self.assertEqual(len(actions), 32)  # one 32-step session: the navigator is first asked at step 32
        net = sum(15 if a == warmup.LEFT else -15 for a in actions)
        self.assertEqual(net, 360)
        headings = [sum(15 if a == warmup.LEFT else -15 for a in actions[:step]) % 360 for step in range(0, 32, 4)]
        self.assertEqual(headings, [0, 60, 120, 180, 240, 300, 0, 60])  # the frames of the first memory

    def test_off_has_no_actions_and_no_settings(self):
        self.assertEqual(warmup.Warmup().actions(), [])
        self.assertIsNone(warmup.Warmup().config())

    def test_settings(self):
        self.assertEqual(warmup.settings('spin')['mode'], 'spin')
        with self.assertRaises(ValueError):
            warmup.settings('dance')

    def test_warmup_changes_the_fingerprint(self):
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
                for mode in ('none', 'spin'):
                    args = SimpleNamespace(project_root=str(fixture), run_dir=str(fixture / f'run_{mode}'),
                                           manifest=str(manifest), model=str(fixture / 'weights/model'),
                                           config=str(fixture / 'configs/vln_r2r.yaml'), seed=20260915,
                                           save_video=False, gpus='0', sim_gpu_ids='0', resume=False, warmup=mode)
                    self.assertEqual(eval_support.prepare_run(args), 0)
                    metadata[mode] = json.loads((fixture / f'run_{mode}/run_metadata.json').read_text())
            self.assertNotIn('warmup', metadata['none']['identity']['parameters'])
            self.assertEqual(metadata['spin']['identity']['parameters']['warmup'], warmup.settings('spin'))
            self.assertIn('warmup_sha256', metadata['spin']['identity'])
            self.assertNotEqual(metadata['none']['config_fingerprint'], metadata['spin']['config_fingerprint'])


if __name__ == '__main__':
    unittest.main()
