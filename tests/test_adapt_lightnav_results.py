import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import adapt_lightnav_results as adapt  # noqa: E402


def row(episode='10', house='abc', success=1.0, steps=40):
    return {'habitat_episode_id': episode, 'scene_id': f'/data/scene_datasets/mp3d/{house}/{house}.glb', 'success': success,
            'oracle_success': True, 'spl': 0.5, 'final_distance': 2.0, 'steps': steps}


class Adapt(unittest.TestCase):
    def test_the_key_matches_the_project_records(self):
        self.assertEqual(adapt.episode_key(row()), '["R2R_VLNCE_v1-3","val_unseen","mp3d/abc/abc.glb","10",null]')

    def test_a_forced_stop_counts_as_success_only_when_not_strict(self):
        self.assertEqual(adapt.adapt(row(steps=500))['metrics']['success'], 1.0)
        strict = adapt.adapt(row(steps=500), strict=True)['metrics']
        self.assertEqual((strict['success'], strict['spl']), (0.0, 0.0))
        self.assertEqual(adapt.adapt(row(steps=499), strict=True)['metrics']['success'], 1.0)

    def test_shards_merge_and_a_repeated_episode_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for name, rows in (('shard_0', [row('1')]), ('shard_1', [row('2', success=0.0)])):
                (Path(d) / name).mkdir()
                (Path(d) / name / 'results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            out = Path(d) / 'out'
            adapt.main(['--results', d, '--output', str(out)])
            lines = [json.loads(x) for x in (out / 'rank_0.jsonl').read_text().splitlines()]
            self.assertEqual([x['metrics']['success'] for x in lines], [1.0, 0.0])
            (Path(d) / 'shard_1' / 'results.jsonl').write_text(json.dumps(row('1')) + '\n')
            with self.assertRaises(SystemExit):
                adapt.main(['--results', d, '--output', str(out)])


if __name__ == '__main__':
    unittest.main()
