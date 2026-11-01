"""Manifest subsets for re-running only the episodes an intervention can change (SV2 record)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import subset_manifest  # noqa: E402

SCENE = 'mp3d/aaa/aaa.glb'


def key(episode):
    return json.dumps(['R2R_VLNCE_v1-3', 'val_unseen', SCENE, episode, None], separators=(',', ':'))


def states(*xs):
    return [{'position': [x, 0.0, 0.0]} for x in xs]


class SubsetManifest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.manifest = root / 'm.json'
        self.manifest.write_text(json.dumps({
            'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen', 'seed': 1, 'selection': 'all',
            'expected_episodes': 4, 'scene_counts': {SCENE: 4},
            'episodes': [{'scene_id': SCENE, 'episode_id': str(i)} for i in range(1, 5)]}))
        self.scores = root / 'scores.json'
        self.scores.write_text(json.dumps({'rows': [
            {'episode_key': key('1'), 'probe': 0.1, 'tau': 0.2},
            {'episode_key': key('2'), 'probe': 0.3, 'tau': 0.2}]}))
        self.run = root / 'run'
        self.run.mkdir()
        rows = [  # episode 3: four forward moves without moving, with a turn between; episode 4: three
            {'status': 'completed', 'episode_key': key('3'), 'actions': [1, 1, 2, 1, 1, 0], 'trajectory': states(0, 0, 0, 0, 0, 0, 0)},
            {'status': 'completed', 'episode_key': key('4'), 'actions': [1, 1, 1, 1, 0], 'trajectory': states(0, 0.25, 0.25, 0.25, 0.25, 0.25)}]
        (self.run / 'rank_0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.out = root / 'out.json'

    def tearDown(self):
        self.dir.cleanup()

    def subset(self, *extra):
        self.assertEqual(subset_manifest.main(['--manifest', str(self.manifest), '--output', str(self.out), *extra]), 0)
        return json.loads(self.out.read_text())

    def test_keeps_rejected_stops_only(self):
        m = self.subset('--rejected-by', str(self.scores))
        self.assertEqual([e['episode_id'] for e in m['episodes']], ['1'])
        self.assertEqual((m['expected_episodes'], m['scene_counts']), (1, {SCENE: 1}))

    def test_union_with_stuck_episodes(self):
        m = self.subset('--rejected-by', str(self.scores), '--stuck-in', str(self.run))
        self.assertEqual([e['episode_id'] for e in m['episodes']], ['1', '3'])
        self.assertIn('blocked forward moves', m['selection'])

    def test_threshold_of_the_stuck_trigger(self):
        self.assertEqual([e['episode_id'] for e in self.subset('--stuck-in', str(self.run), '--stuck-k', '3')['episodes']], ['3', '4'])

    def test_parts_split_the_manifest_in_order(self):
        parts = []
        for index in (1, 2, 3):
            self.out.unlink(missing_ok=True)
            m = self.subset('--part', f'{index}/3')
            parts.append([e['episode_id'] for e in m['episodes']])
            self.assertTrue(m['selection'].endswith(f'part {index} of 3'))
            self.assertEqual(m['expected_episodes'], len(parts[-1]))
        self.assertEqual(parts, [['1'], ['2', '3'], ['4']])

    def test_part_of_a_selection(self):
        m = self.subset('--rejected-by', str(self.scores), '--stuck-in', str(self.run), '--part', '2/2')
        self.assertEqual([e['episode_id'] for e in m['episodes']], ['3'])
        self.assertIn('blocked forward moves', m['selection'])

    def test_unfinished_episodes_of_interrupted_runs(self):
        other = self.run.parent / 'other'
        other.mkdir()
        (other / 'rank_0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in [
            {'status': 'started', 'episode_key': key('1')},
            {'status': 'technical_error', 'episode_key': key('1'), 'error_message': 'memory_session_misaligned: x'},
            {'status': 'technical_error', 'episode_key': key('2'), 'error_message': 'CUDA error'}]))
        m = self.subset('--unfinished-in', str(self.run), '--unfinished-in', str(other))
        self.assertEqual([e['episode_id'] for e in m['episodes']], ['1', '2'])
        self.out.unlink()
        m = self.subset('--unfinished-in', str(self.run), '--unfinished-in', str(other),
                        '--except-error', 'memory_session_misaligned')
        self.assertEqual([e['episode_id'] for e in m['episodes']], ['2'])
        self.assertIn('nor ended there by memory_session_misaligned', m['selection'])

    def test_refuses_an_invalid_part(self):
        for part in ('0/3', '4/3', 'a/3'):
            with self.assertRaises(SystemExit):
                subset_manifest.main(['--manifest', str(self.manifest), '--output', str(self.out), '--part', part])

    def test_refuses_to_overwrite(self):
        self.out.write_text('{}')
        with self.assertRaises(SystemExit):
            subset_manifest.main(['--manifest', str(self.manifest), '--output', str(self.out), '--rejected-by', str(self.scores)])


if __name__ == '__main__':
    unittest.main()
