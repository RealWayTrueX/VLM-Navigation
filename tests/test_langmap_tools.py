"""Public-example preparation and distance-audit checks with synthetic data."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import runpy
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PREPARE = runpy.run_path(str(ROOT / 'scripts/prepare_langmap_example.py'))
AUDIT = runpy.run_path(str(ROOT / 'scripts/audit_langmap_distances.py'))


class LangMapToolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()

    def test_download_checks_hash_and_preserves_conflicting_existing_file(self):
        target = self.base / 'asset.tar'
        expected = hashlib.sha256(b'expected archive').hexdigest()
        with patch('urllib.request.urlopen', return_value=io.BytesIO(b'LFS pointer instead of archive')):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                PREPARE['fetch']('https://example.org/asset', target, expected, self.base)
        self.assertFalse(target.exists())
        target.write_bytes(b'preserve me')
        with patch('urllib.request.urlopen') as network:
            with self.assertRaisesRegex(ValueError, 'preserved'):
                PREPARE['fetch']('https://example.org/asset', target, expected, self.base)
            network.assert_not_called()
        self.assertEqual(target.read_bytes(), b'preserve me')

    def test_selected_extraction_is_idempotent_and_does_not_extract_other_members(self):
        archive = self.base / 'example.tar'
        with tarfile.open(archive, 'w') as package:
            for name, data in [('scene/scene.glb', b'synthetic geometry'), ('other/ignored.glb', b'ignore')]:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                package.addfile(item, io.BytesIO(data))
        destination = self.base / 'scenes'
        first = PREPARE['extract_selected'](archive, ['scene/scene.glb'], destination, self.base)
        second = PREPARE['extract_selected'](archive, ['scene/scene.glb'], destination, self.base)
        self.assertEqual(first, second)
        self.assertFalse((destination / 'other').exists())
        self.assertFalse((destination / 'scene/scene.glb.incomplete').exists())
        with self.assertRaisesRegex(ValueError, 'escapes'):
            PREPARE['inside'](self.base / '../outside', self.base)

    def test_distance_audit_preserves_errors_and_distinguishes_all_three_values(self):
        annotation = self.base / '00999-Synthetic.json.gz'
        source = {'episodes_by_' + level + '_level': [] for level in ('instance', 'region', 'room', 'object')}
        source['episodes_by_instance_level'] = [{'episode_id': 0, 'min_dist': [{'geodesic_distance': 8.0}]}]
        with gzip.open(annotation, 'wt', encoding='utf-8') as stream:
            json.dump(source, stream)
        episodes = self.base / 'episodes.jsonl'
        rows = [{'episode_id': '00999-Synthetic_instance_0', 'status': 'completed',
                 'metrics': {'initial_geodesic_distance_m': 5.0, 'initial_grouped_goal_distance_for_audit_m': 6.0}},
                {'episode_id': 'failed', 'status': 'technical_error'}]
        episodes.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        report = AUDIT['audit'](annotation, episodes)
        self.assertEqual(report['completed'], 1)
        self.assertEqual(len(report['errors']), 1)
        self.assertEqual(report['comparisons'][0]['per_goal_minus_grouped_m'], -1.0)
        self.assertEqual(report['comparisons'][0]['per_goal_minus_annotation_m'], -3.0)
        episodes.write_text(json.dumps(rows[0]) + '\n' + json.dumps(rows[0]) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            AUDIT['audit'](annotation, episodes)


if __name__ == '__main__':
    unittest.main()
