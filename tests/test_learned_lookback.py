import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:  # the script imports NumPy, which the CI's --no-deps install leaves out
    import learned_lookback as ll  # noqa: E402


class FixedModel:
    """Stands in for the classifier: returns the given probability for each candidate row in order."""

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, x):
        assert len(x) == len(self.probabilities)
        return [[1 - p, p] for p in self.probabilities]


def candidate(step, inside, is_stop=False):
    row = {f: 0.0 for f in ll.FEATURES}
    row.update(step=step, inside=inside, is_stop=float(is_stop), back_m=0.0 if is_stop else 1.0)
    return row


def episode(key, cands):
    return {'key': key, 'house': 'h', 'cands': cands}


@unittest.skipUnless(HAS_NUMPY, 'needs NumPy')
class PolicyTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np

    def test_moves_only_when_the_margin_is_exceeded(self):
        eps = [episode('a', [candidate(10, False), candidate(20, True, is_stop=True)])]
        model = FixedModel([0.7, 0.5])
        model.predict_proba = lambda x, p=[0.7, 0.5]: self.np.array([[1 - v, v] for v in p])
        self.assertEqual(ll.choose(model, eps, 0.1)['a']['step'], 10)
        self.assertEqual(ll.choose(model, eps, 0.3)['a']['step'], 20)

    def test_gain_counts_successes_against_staying(self):
        eps = [episode('a', [candidate(10, True), candidate(20, False, is_stop=True)]),
               episode('b', [candidate(5, False), candidate(9, True, is_stop=True)])]
        chosen = {'a': eps[0]['cands'][0], 'b': eps[1]['cands'][0]}
        self.assertEqual(ll.gain(eps, chosen), 0)  # one gained, one lost
        chosen = {'a': eps[0]['cands'][0], 'b': eps[1]['cands'][1]}
        self.assertEqual(ll.gain(eps, chosen), 1)

    def test_an_episode_with_only_the_stop_stays(self):
        eps = [episode('a', [candidate(20, True, is_stop=True)])]
        model = FixedModel([0.2])
        model.predict_proba = lambda x: self.np.array([[0.8, 0.2]])
        self.assertTrue(ll.choose(model, eps, 0.0)['a']['is_stop'])


if __name__ == '__main__':
    unittest.main()
