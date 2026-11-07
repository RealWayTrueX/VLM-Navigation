import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:  # the script imports NumPy, which the CI's --no-deps install leaves out
    import probe_lookback as pl  # noqa: E402


def episode(stopped=True):
    # decision calls at steps 0, 4, 8, 12; the agent stops at step 12, 5 m from the goal; step 4 was inside
    return {'steps': [0, 4, 8, 12], 'stop': 12, 'stopped': stopped, 'distance': [8.0, 2.0, 3.5, 5.0],
            'path_to_step': [0.0, 1.0, 2.0, 3.0], 'path_length': 3.0, 'shortest': 7.0,
            'success_baseline': 0.0, 'spl_baseline': 0.0,
            'keyframes': [{'step': 8, 'back': 1.0, 'inside': False}, {'step': 4, 'back': 2.0, 'inside': True}]}


@unittest.skipUnless(HAS_NUMPY, 'needs NumPy')
class OutcomeTest(unittest.TestCase):
    def test_early_stop_at_the_first_confident_call(self):
        success, spl, moved = pl.outcome(episode(), [0.1, 0.8, 0.9, 0.2], 'E', (0.7,))
        self.assertEqual((success, moved), (1.0, True))
        self.assertAlmostEqual(spl, 1.0)  # path 1 m, shortest 7 m: capped at 1

    def test_early_stop_never_acts_at_or_after_the_stop(self):
        self.assertEqual(pl.outcome(episode(), [0.1, 0.2, 0.3, 0.95], 'E', (0.7,)), (0.0, 0.0, False))

    def test_lookback_needs_the_margin_over_the_stop(self):
        probs = [0.1, 0.6, 0.3, 0.4]  # keyframe 4 beats the stop's 0.4 by 0.2
        self.assertEqual(pl.outcome(episode(), probs, 'L', (0.1,))[0], 1.0)
        self.assertEqual(pl.outcome(episode(), probs, 'L', (0.3,)), (0.0, 0.0, False))

    def test_lookback_needs_a_stop(self):
        self.assertFalse(pl.outcome(episode(stopped=False), [0.1, 0.9, 0.3, 0.1], 'L', (0.0,))[2])

    def test_preference_order_starts_with_the_smallest_intervention(self):
        first = pl.policies()[0]
        self.assertEqual(first, ('E', (max(pl.THETAS),)))


if __name__ == '__main__':
    unittest.main()
