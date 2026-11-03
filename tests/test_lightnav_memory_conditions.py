"""Memory conditions of the second navigator (CVPR memory study): which content fills each memory position."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/lightnav'))
import memory_conditions as mc  # noqa: E402

TIERS = [{'name': 'current'}, {'name': 'fast'}, {'name': 'anchor'}]
# Step 11 of an episode, oldest segment first, as lightnav.slowfast.slowfast_segments lays it out.
LAYOUT = [{'frame_ids': [0, 1], 'tier': 2, 'pool_spatial': 4, 'pool_mode': 'avg'},
          {'frame_ids': [6, 7, 8, 9], 'tier': 1, 'pool_spatial': 2, 'pool_mode': 'avg'},
          {'frame_ids': [10, 11], 'tier': 0, 'pool_spatial': 1, 'pool_mode': 'avg'}]


def sources(mode, **kw):
    return [src for _, src in mc.plan(LAYOUT, TIERS, mode, 11, **kw)]


class PlanTest(unittest.TestCase):
    def test_standard_and_nocache_keep_every_frame(self):
        for mode in ('standard', 'nocache'):
            self.assertEqual(sources(mode), [[0, 1], [6, 7, 8, 9], [10, 11]])

    def test_removed_keeps_only_the_current_observation(self):
        kept = mc.plan(LAYOUT, TIERS, 'removed', 11)
        self.assertEqual([seg['tier'] for seg, _ in kept], [0])
        self.assertEqual(kept[0][1], [10, 11])

    def test_current_and_black_fill_the_memory_only(self):
        self.assertEqual(sources('current'), [[11, 11], [11, 11, 11, 11], [10, 11]])
        self.assertEqual(sources('black'), [[mc.BLACK] * 2, [mc.BLACK] * 4, [10, 11]])

    def test_reverse_turns_the_memory_around(self):
        self.assertEqual(sources('reverse'), [[9, 8], [7, 6, 1, 0], [10, 11]])

    def test_shuffle_moves_whole_pairs_and_is_seeded(self):
        first = sources('shuffle', instruction='go to the kitchen', seed=0)
        self.assertEqual(first, sources('shuffle', instruction='go to the kitchen', seed=0))
        memory = first[0] + first[1]
        pairs = sorted(tuple(memory[k:k + 2]) for k in range(0, len(memory), 2))
        self.assertEqual(pairs, [(0, 1), (6, 7), (8, 9)])
        self.assertEqual(first[2], [10, 11])
        orders = {tuple(sources('shuffle', instruction='go to the kitchen', seed=s)[0]) for s in range(20)}
        self.assertGreater(len(orders), 1)

    def test_layout_and_frame_indices_are_unchanged(self):
        for mode in ('current', 'black', 'reverse', 'shuffle'):
            kept = mc.plan(LAYOUT, TIERS, mode, 11)
            self.assertEqual([seg['frame_ids'] for seg, _ in kept], [s['frame_ids'] for s in LAYOUT])

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            mc.plan(LAYOUT, TIERS, 'oracle', 11)


if __name__ == '__main__':
    unittest.main()
