"""Synthetic R2R path contracts; no simulator or real benchmark data."""
from contextlib import contextmanager
import copy
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vln_robot.cli import load_config
from vln_robot.datasets.r2r import R2RDataset


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class R2RPathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.other = self.base / 'other'
        self.other.mkdir()
        self.scene_root = self.base / 'scenes'
        self.scene_root.mkdir()
        self.document = {'episodes': [{
            'episode_id': 17, 'scene_id': 'mp3d/synthetic/synthetic.glb',
            'instruction': {'instruction_text': 'Follow a synthetic instruction.'},
            'instruction_id': 23,
            'start_position': [1.0, 2.0, 3.0],
            'start_rotation': [0.0, 1.0, 0.0, 0.0],
            'goals': [{'position': [4.0, 5.0, 6.0], 'radius': 3.0}],
            'reference_path': [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            'shortest_paths': [[{'position': [1.0, 2.0, 3.0], 'action': 1}]],
            'trajectory_id': 42}]}

    def write_annotation(self, scene=None, compressed=False):
        document = copy.deepcopy(self.document)
        if scene is not None:
            document['episodes'][0]['scene_id'] = scene
        path = self.base / ('annotation.json.gz' if compressed else 'annotation.json')
        if compressed:
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                json.dump(document, stream)
        else:
            path.write_text(json.dumps(document), encoding='utf-8')
        return path

    def test_relative_scene_requires_explicit_root(self):
        path = self.write_annotation()
        for root in (None, ''):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, 'requires explicit scenes_root'):
                R2RDataset(str(path), scenes_root=root).load()

    def test_absolute_scene_without_root_preserves_pose_and_reference(self):
        absolute = self.other / 'scene.glb'
        for compressed in (False, True):
            with self.subTest(compressed=compressed):
                path = self.write_annotation(str(absolute), compressed=compressed)
                before = path.read_bytes()
                episode = R2RDataset(str(path)).load()[0]
                original = self.document['episodes'][0]
                self.assertEqual(episode.scene_id, str(absolute))
                self.assertEqual(episode.start_position, original['start_position'])
                self.assertEqual(episode.start_rotation, original['start_rotation'])
                self.assertEqual(episode.reference, {key: original[key] for key in
                    ('goals', 'reference_path', 'shortest_paths', 'trajectory_id')})
                self.assertEqual(episode.instruction, original['instruction']['instruction_text'])
                self.assertEqual(episode.metadata['instruction_id'], original['instruction_id'])
                self.assertEqual(path.read_bytes(), before)

    def test_relative_scene_prefixes_resolve_under_root(self):
        expected = str(self.scene_root / 'mp3d/synthetic/synthetic.glb')
        for scene in ('mp3d/synthetic/synthetic.glb',
                      'data/scene_datasets/mp3d/synthetic/synthetic.glb'):
            with self.subTest(scene=scene):
                path = self.write_annotation(scene)
                self.assertEqual(R2RDataset(str(path), str(self.scene_root)).load()[0].scene_id, expected)

    def test_config_paths_are_independent_of_callers_working_directory(self):
        self.write_annotation()
        config = self.base / 'config.json'
        config.write_text(json.dumps({'dataset': {'type': 'r2r', 'options': {
            'path': 'annotation.json', 'scenes_root': 'scenes'}}}), encoding='utf-8')
        observed = []
        for directory in (self.base, self.other):
            with working_directory(directory):
                options = load_config(config)['dataset']['options']
                dataset = R2RDataset(**options)
                self.assertTrue(dataset.scenes_root.is_absolute())
                observed.append(dataset.load()[0].scene_id)
        expected = str(self.scene_root / 'mp3d/synthetic/synthetic.glb')
        self.assertEqual(observed, [expected, expected])

    def test_constructor_paths_stay_fixed_after_cwd_changes(self):
        self.write_annotation()
        with working_directory(self.base):
            dataset = R2RDataset('annotation.json', 'scenes')
        with working_directory(self.other):
            episode = dataset.load()[0]
        self.assertEqual(episode.scene_id, str(self.scene_root / 'mp3d/synthetic/synthetic.glb'))

    def test_parent_traversal_outside_root_is_rejected(self):
        for scene in ('../outside.glb', 'mp3d/../../outside.glb',
                      'data/scene_datasets/../outside.glb'):
            with self.subTest(scene=scene):
                path = self.write_annotation(scene)
                with self.assertRaisesRegex(ValueError, 'escapes scenes_root'):
                    R2RDataset(str(path), str(self.scene_root)).load()

    def test_relative_scene_symlink_cannot_escape_root(self):
        (self.scene_root / 'outside').symlink_to(self.other, target_is_directory=True)
        path = self.write_annotation('outside/scene.glb')
        with self.assertRaisesRegex(ValueError, 'escapes scenes_root'):
            R2RDataset(str(path), str(self.scene_root)).load()


if __name__ == '__main__':
    unittest.main()
