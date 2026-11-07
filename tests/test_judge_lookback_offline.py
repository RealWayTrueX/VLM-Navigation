import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import judge_lookback_offline as jlo  # noqa: E402


def entry(stop=40, target=36, keyframes=((0, 9.0), (8, 7.0), (16, 5.0), (24, 3.0), (28, 2.0), (32, 1.6), (36, 1.0))):
    back = {str(k): b for k, b in keyframes}
    back[str(stop)] = 0.0
    back[str(target)] = 1.0
    return {'stop': stop, 'retreat_target': target, 'path_back': back,
            'keyframes': [[k, b] for k, b in keyframes if b <= 3.0]}


class ViewsTest(unittest.TestCase):
    def test_retreat_judge_adds_keyframes_beyond_the_target(self):
        order, default = jlo.views(entry(), 'rj:3')
        # 32 is only 0.6 m beyond the target (too close); 28 (2.0 m) and 24 (3.0 m) are 0.75 m apart or more
        self.assertEqual(order, [24, 28, 36, 40])
        self.assertEqual(default, 36)

    def test_retreat_judge_window_limits_the_keyframes(self):
        order, default = jlo.views(entry(), 'rj:2')
        self.assertEqual(order, [28, 36, 40])
        self.assertEqual(default, 36)

    def test_retreat_judge_without_target_asks_nothing(self):
        self.assertIsNone(jlo.views(entry(target=None), 'rj:3'))

    def test_lookback_judge_spaces_keyframes_and_stays_by_default(self):
        order, default = jlo.views(entry(), 'lj:2')
        # 36 (1.0 m) is kept, 32 (1.6 m) is only 0.6 m further, 28 (2.0 m) is 1.0 m further
        self.assertEqual(order, [28, 36, 40])
        self.assertEqual(default, 40)

    def test_lookback_judge_needs_a_keyframe_half_a_metre_back(self):
        near = entry(keyframes=((38, 0.3),))
        self.assertIsNone(jlo.views(near, 'lj:2'))


if __name__ == '__main__':
    unittest.main()
