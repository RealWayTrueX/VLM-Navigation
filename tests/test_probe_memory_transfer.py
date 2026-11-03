"""The hidden-state probe across memory conditions (probe_memory_transfer.py)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:  # the script imports NumPy, which the CI's --no-deps install leaves out
    import probe_memory_transfer as pmt  # noqa: E402


@unittest.skipUnless(HAS_NUMPY, 'needs NumPy')
class TransferTest(unittest.TestCase):
    def test_auroc_handles_ties_and_one_class(self):
        self.assertEqual(pmt.auroc([0.1, 0.9], [False, True]), 1.0)
        self.assertEqual(pmt.auroc([0.5, 0.5], [False, True]), 0.5)
        self.assertIsNone(pmt.auroc([0.2, 0.3], [True, True]))

    def test_probe_scores_each_house_with_its_own_probe(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            # Feature 0 says "near the goal" in house a; house b's probe reads feature 1 instead.
            np.savez(f'{tmp}/probe.npz', houses=np.array(['a', 'b']), w=np.array([[4.0, 0.0], [0.0, 4.0]], np.float32),
                     b=np.array([-2.0, -2.0]), tau=np.array([0.5, 0.5]), layer=np.array(28))
            rows = []
            for n, (house, near) in enumerate((('a', [0, 1, 1]), ('b', [0, 0, 1]))):
                h = np.array([[v, 0.0] if house == 'a' else [0.0, v] for v in near], np.float16)
                np.savez(f'{tmp}/{n}.npz', layer28=h)
                rows.append({'house': house, 'hidden_file': f'{tmp}/{n}.npz', 'steps': [0, 4, 8],
                             'distance': [5.0 if v == 0 else 2.0 for v in near], 'stopped': house == 'a', 'stop': 9,
                             'success_baseline': 1.0})
            Path(f'{tmp}/geometry.json').write_text(json.dumps({'rows': rows}))
            self.assertEqual(pmt.main(['--probe', f'{tmp}/probe.npz', '--condition', f'removed={tmp}/geometry.json',
                                       '--output', f'{tmp}/out.json']), 0)
            result = json.loads(Path(f'{tmp}/out.json').read_text())['conditions']['removed']
        self.assertEqual(result['auroc_within_3m'], 1.0)
        self.assertEqual(result['calls_within_3m'], 3)
        self.assertEqual(result['limit_episodes_that_were_within_3m'], 1)
        self.assertEqual(result['share_of_those_calls_scored_above_half'], 1.0)
        self.assertEqual(result['stops'], 1)


if __name__ == '__main__':
    unittest.main()
