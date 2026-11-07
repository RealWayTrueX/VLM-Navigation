"""One probe fitted on houses that are never tested, written for every test house (export_probe_gate.py --single-for)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
HAS_DEPS = all(importlib.util.find_spec(m) for m in ('numpy', 'sklearn'))
if HAS_DEPS:  # NumPy and scikit-learn are not in the CI's --no-deps install
    import export_probe_gate as epg  # noqa: E402


@unittest.skipUnless(HAS_DEPS, 'needs NumPy and scikit-learn')
class SingleProbeTest(unittest.TestCase):
    def geometry(self, tmp):
        import numpy as np
        rng = np.random.default_rng(0)
        rows = []
        for n in range(60):                             # 360 calls: PCA keeps 256 components
            house = 'mp3d/{0}/{0}.glb'.format(('seen1', 'seen2', 'seen3')[n % 3])
            near = rng.random(6) < 0.4
            h = rng.normal(size=(6, 300)).astype(np.float32)
            h[:, 0] += 3.0 * near                       # feature 0 carries "within 3 m"
            np.savez(f'{tmp}/{n}.npz', layer28=h.astype(np.float16))
            rows.append({'house': house, 'hidden_file': f'{tmp}/{n}.npz', 'steps': [0, 4, 8, 12, 16, 20],
                         'distance': [2.0 if v else 6.0 for v in near], 'stopped': True, 'stop': 20,
                         'success_baseline': float(near[-1])})
        Path(f'{tmp}/geometry.json').write_text(json.dumps({'rows': rows}))
        return f'{tmp}/geometry.json'

    def test_one_map_and_threshold_for_every_listed_house(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            geometry = self.geometry(tmp)
            self.assertEqual(epg.main(['--geometry', geometry, '--output', f'{tmp}/probe.npz',
                                       '--single-for', 'mp3d/unseenB/unseenB.glb,mp3d/unseenA/unseenA.glb']), 0)
            with np.load(f'{tmp}/probe.npz') as data:
                self.assertEqual(list(data['houses']), ['mp3d/unseenA/unseenA.glb', 'mp3d/unseenB/unseenB.glb'])
                self.assertTrue(np.array_equal(data['w'][0], data['w'][1]))
                self.assertEqual(float(data['tau'][0]), float(data['tau'][1]))
                self.assertEqual(int(data['layer']), 28)
            report = json.loads(Path(f'{tmp}/probe.json').read_text())
            self.assertEqual(report['fitted_on_houses'], ['mp3d/seen{0}/seen{0}.glb'.format(i) for i in (1, 2, 3)])
            self.assertLess(report['fold_check_max_error'], 1e-4)

    def test_targets_must_be_written_as_scene_ids_like_the_stop_gate_reads_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            geometry = self.geometry(tmp)
            with self.assertRaises(SystemExit):
                epg.main(['--geometry', geometry, '--output', f'{tmp}/probe.npz', '--single-for', 'unseenA'])

    def test_a_fitted_house_cannot_be_a_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            geometry = self.geometry(tmp)
            with self.assertRaises(SystemExit):
                epg.main(['--geometry', geometry, '--output', f'{tmp}/probe.npz', '--single-for', 'mp3d/seen1/seen1.glb'])


if __name__ == '__main__':
    unittest.main()
