"""Synthetic LangMap reader and CLI checks; no copyrighted task payloads."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vln_robot.cli import load_config
from vln_robot.contracts import Task
from vln_robot.datasets.langmap import LangMapDataset
from vln_robot.registry import create_component


class LangMapTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.annotations = self.base / 'annotations'
        self.annotations.mkdir()
        self.scenes = self.base / 'hm3d/val'
        self.scene = '00999-SyntheticScene'
        self.document = {
            'goals': [
                {'object_id': 'chair_1', 'object_category': 'chair', 'position': [8, 0, 8],
                 'annot_unique_concise_description': 'red chair',
                 'annot_unique_detailed_description': 'red wooden chair beside the lamp',
                 'view_points': [{'agent_state': {'position': [7, 0, 8]}}]},
                {'object_id': 'chair_2', 'object_category': 'chair', 'position': [9, 0, 8], 'view_points': []}],
            'region_annotation': {'region_1': {'region_category': 'Bedroom',
                'concise_description': 'a blue rug', 'detailed_description': 'a blue rug beside a wardrobe'}},
            'episode_by_sequence': [{'subtasks': ['not-loaded']}],
        }
        for level in ('instance', 'region', 'room', 'object'):
            self.document['episodes_by_' + level + '_level'] = [{
                'episode_id': 0, 'start_position': [1, 0, 2], 'start_rotation': [0, 0, 0, 1],
                'target_object_ids': ['chair_1', 'chair_2'], 'object_category': 'chair',
                'instance_id': 'chair_1', 'room_name': 'Bedroom', 'region_id': 'region_1'}]
        self.write()

    def write(self):
        path = self.annotations / (self.scene + '.json.gz')
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            json.dump(self.document, stream)
        return path

    def dataset(self, **kwargs):
        return LangMapDataset(str(self.annotations), str(self.scenes), **kwargs)

    def test_four_levels_viewpoints_and_evaluation_only_answers(self):
        path = self.annotations / (self.scene + '.json.gz')
        before = path.read_bytes()
        dataset = self.dataset()
        episodes = dataset.load()
        self.assertEqual([ep.instruction for ep in episodes], [
            'Find the red chair', 'Find the chair in the bedroom that has a blue rug',
            'Find the chair in the Bedroom', 'Find the chair.'])
        self.assertEqual(episodes[0].reference['goals'], [
            {'position': [7, 0, 8], 'radius': 1.0}, {'position': [9, 0, 8], 'radius': 1.0}])
        self.assertEqual(episodes[0].start_rotation, [0, 0, 0, 1])
        self.assertEqual(episodes[0].scene_id, str(self.scenes / self.scene / 'SyntheticScene.basis.glb'))
        self.assertEqual(set(vars(Task(episodes[0].episode_id, episodes[0].instruction))), {'episode_id', 'instruction'})
        self.assertEqual(dataset.load_report['sequence_episodes_not_loaded'], 1)
        self.assertEqual(path.read_bytes(), before)

    def test_level_selection_never_silently_switches_description_length(self):
        concise = self.dataset(navigation_types=['instance', 'region']).load()
        detailed = self.dataset(navigation_types=['instance', 'region'], description='detailed').load()
        self.assertEqual(concise[0].instruction, 'Find the red chair')
        self.assertEqual(detailed[0].instruction, 'Find the red wooden chair beside the lamp')
        self.assertEqual(detailed[1].instruction, 'Find the chair in the bedroom that has a blue rug beside a wardrobe')

    def test_upstream_exclusion_and_invalid_pose_are_accounted_for(self):
        old = self.annotations / (self.scene + '.json.gz')
        old.unlink()
        self.scene = '00894-HY1NcmCgn3n'
        self.document['episodes_by_instance_level'][0]['episode_id'] = 7
        self.document['episodes_by_room_level'][0]['start_rotation'] = [0, 0, 0, 0]
        self.write()
        dataset = self.dataset()
        self.assertEqual(len(dataset.load()), 2)
        self.assertEqual(dataset.load_report['excluded_tasks'], ['00894-HY1NcmCgn3n_instance_7'])
        self.assertEqual(dataset.load_report['skipped_tasks'][0]['reason'], 'invalid_rotation_norm')

    def test_missing_target_annotation_is_an_error(self):
        self.document['episodes_by_instance_level'][0]['target_object_ids'] = ['missing']
        self.write()
        with self.assertRaisesRegex(ValueError, 'instance_0'):
            self.dataset().load()

    def test_duplicate_source_rows_and_invalid_goals_are_rejected(self):
        rows = self.document['episodes_by_instance_level']
        rows.append(dict(rows[0]))
        self.write()
        with self.assertRaisesRegex(ValueError, 'Duplicate source episode_id'):
            self.dataset().load()
        rows.pop()
        self.document['goals'][0]['view_points'][0]['agent_state']['position'] = [0, 0, float('nan')]
        self.write()
        with self.assertRaisesRegex(ValueError, 'Invalid finite goal position'):
            self.dataset().load()

    def test_explicit_selection_rejects_missing_or_duplicate_ids(self):
        selected = self.scene + '_instance_0'
        self.assertEqual([ep.episode_id for ep in self.dataset(episode_ids=[selected]).load()], [selected])
        for kwargs in ({'scenes': ['missing']}, {'episode_ids': ['missing']},
                       {'navigation_types': ['instance', 'instance']}, {'navigation_types': ['sequence']}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.dataset(**kwargs).load()

    def test_scene_symlink_cannot_escape_root(self):
        self.scenes.mkdir(parents=True)
        outside = self.base / 'outside'
        outside.mkdir()
        try:
            (self.scenes / self.scene).symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest('Directory symlinks unavailable')
        with self.assertRaisesRegex(ValueError, 'escapes scenes_root'):
            self.dataset().load()

    def test_registry_and_config_resolve_relative_paths(self):
        config = self.base / 'config.json'
        config.write_text(json.dumps({'dataset': {'type': 'langmap', 'options': {
            'path': 'annotations', 'scenes_root': 'hm3d/val'}}}), encoding='utf-8')
        dataset = create_component('dataset', load_config(config)['dataset'])
        self.assertEqual(len(dataset.load()), 4)

    def test_preflight_reports_missing_assets_and_preserves_existing_report(self):
        report = self.base / 'report.json'
        cmd = [sys.executable, str(ROOT / 'scripts/check_langmap.py'),
               '--annotations-dir', str(self.annotations), '--scenes-root', str(self.scenes),
               '--output', str(report)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(report.read_text(encoding='utf-8'))
        self.assertEqual(data['asset_status'], 'missing')
        self.assertEqual(data['runtime_validation'], 'not_run')
        self.assertIsNone(data['navigation_metrics'])
        self.assertFalse(data['annotation_release']['selected_files_match_pinned_release'])
        before = report.read_bytes()
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
        self.assertEqual(report.read_bytes(), before)
        required = subprocess.run(cmd[:-2] + ['--require-assets'], capture_output=True)
        self.assertEqual(required.returncode, 2)


if __name__ == '__main__':
    unittest.main()
