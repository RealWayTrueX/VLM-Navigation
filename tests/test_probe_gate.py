"""Stop gate in mode 'probe' (SV2 record, extension 4): a linear probe on the hidden state judges stops."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import stop_gate  # noqa: E402

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
HOUSE_A = 'mp3d/aaa/aaa.glb'
HOUSE_B = 'mp3d/bbb/bbb.glb'


def key(house, episode='1'):
    return json.dumps(['R2R_VLNCE_v1-3', 'val_unseen', house, episode, None])


@unittest.skipUnless(HAS_NUMPY, 'needs NumPy')
class ProbeGate(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / 'probe.npz'
        w = np.zeros((2, 4), dtype=np.float32)
        w[0, 0], w[1, 1] = 1.0, 1.0  # house A reads dimension 0, house B dimension 1
        np.savez(self.path, houses=np.array([HOUSE_A, HOUSE_B]), w=w, b=np.array([0.0, 0.0]),
                 tau=np.array([0.4, 0.6]), layer=np.array(28))
        self.gate = stop_gate.StopGate('probe', None, suppress_steps=16, max_rejections=1,
                                       probe_path=str(self.path), probe_high=0.9)

    def tearDown(self):
        self.dir.cleanup()

    def hidden(self, value, dim=0):
        h = self.np.zeros(4, dtype=self.np.float32)
        h[dim] = value
        return h

    def test_needs_no_client_and_records_the_probe(self):
        config = self.gate.config()
        self.assertEqual((config['mode'], config['probe_layer'], config['probe_high']), ('probe', 28, 0.9))
        self.assertEqual(len(config['probe_sha256']), 64)
        with self.assertRaises(ValueError):
            stop_gate.StopGate('probe', None)

    def test_rejects_a_low_score_and_masks_stop(self):
        self.gate.begin_episode(key(HOUSE_A), 'go')
        self.gate.observe(8, self.hidden(-2.0))  # sigmoid(-2) = 0.12 < tau 0.4
        action, event = self.gate.review_stop(8, None, {1: -0.1, 2: -2.0, 3: -3.0}, 5.0)
        self.assertEqual((action, event['decision'], event['reason']), (1, 'reject', 'probe'))
        self.assertTrue(self.gate.stop_masked(9) and self.gate.stop_masked(24) and not self.gate.stop_masked(25))

    def test_accepts_a_high_score(self):
        self.gate.begin_episode(key(HOUSE_A), 'go')
        self.gate.observe(8, self.hidden(1.0))  # 0.73 > 0.4
        self.assertEqual(self.gate.review_stop(8, None, {}, 1.0)[0], stop_gate.STOP)

    def test_each_house_uses_its_own_probe_and_threshold(self):
        self.gate.begin_episode(key(HOUSE_B), 'go')
        self.gate.observe(4, self.hidden(1.0, dim=0))  # house B ignores dimension 0: score 0.5 < tau 0.6
        self.assertEqual(self.gate.review_stop(4, None, {1: 0.0}, 4.0)[1]['decision'], 'reject')

    def test_stops_on_a_high_score_only_while_masked(self):
        self.gate.begin_episode(key(HOUSE_A), 'go')
        self.gate.observe(4, self.hidden(3.0))
        self.assertIsNone(self.gate.probe_stop(4))  # no rejection yet: the navigator decides
        self.gate.observe(8, self.hidden(-2.0))
        self.gate.review_stop(8, None, {1: 0.0}, 5.0)
        self.gate.observe(12, self.hidden(1.0))  # 0.73 < 0.9
        self.assertIsNone(self.gate.probe_stop(12))
        self.gate.observe(16, self.hidden(3.0))  # 0.95 > 0.9
        self.assertEqual(self.gate.probe_stop(16)['decision'], 'probe_stop')

    def test_one_rejection_per_episode_and_a_summary_without_service(self):
        self.gate.begin_episode(key(HOUSE_A), 'go')
        self.gate.observe(8, self.hidden(-2.0))
        self.gate.review_stop(8, None, {1: 0.0}, 5.0)
        self.gate.observe(40, self.hidden(-2.0))
        self.assertEqual(self.gate.review_stop(40, None, {1: 0.0}, 5.0)[1]['reason'], 'rejection_cap')
        summary = self.gate.end_episode()
        self.assertEqual((summary['rejected'], summary['accepted']), (1, 1))

    def test_a_call_without_hidden_state_never_rejects(self):
        self.gate.begin_episode(key(HOUSE_A), 'go')
        self.gate.observe(8, None)
        self.assertEqual(self.gate.review_stop(8, None, {}, 5.0)[0], stop_gate.STOP)


if __name__ == '__main__':
    unittest.main()
