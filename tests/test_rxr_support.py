"""RxR-CE val-unseen in English, converted for StreamVLN's R2R reader (RxR record)."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'
sys.path.insert(0, str(SCRIPTS))
import prepare_rxr  # noqa: E402

R2R_CONFIG = """habitat:
  dataset:
    type: R2RVLN-v1
    split: val_unseen
    scenes_dir: /data/scene_datasets/
    data_path: data/datasets/r2r/{split}/{split}.json.gz
"""


def source_episode(episode_id, language, scene='2azQ1b91cZZ'):
    return {'episode_id': episode_id, 'trajectory_id': '7', 'scene_id': f'mp3d/{scene}/{scene}.glb',
            'info': {'role': 'guide'}, 'reference_path': [[0, 0, 0], [1, 0, 0]], 'start_position': [0, 0, 0],
            'start_rotation': [0, 0, 0, 1], 'goals': [{'position': [1, 0, 0], 'radius': 3.0}],
            'instruction': {'instruction_id': '9', 'instruction_text': f'walk {episode_id}', 'language': language,
                            'annotator_id': 'a', 'edit_distance': 0.1, 'timed_instruction': []}}


class Convert(unittest.TestCase):
    def test_keeps_english_episodes_with_habitat_fields_only(self):
        rows = prepare_rxr.convert([source_episode('1', 'en-US'), source_episode('2', 'hi-IN'),
                                    source_episode('3', 'en-IN'), source_episode('4', 'te-IN')])
        self.assertEqual([row['episode_id'] for row in rows], ['1', '3'])
        self.assertEqual(set(rows[0]), set(prepare_rxr.EPISODE_FIELDS) | {'instruction'})
        self.assertEqual(rows[0]['instruction'], {'instruction_text': 'walk 1'})
        self.assertEqual(rows[0]['goals'], [{'position': [1, 0, 0], 'radius': 3.0}])

    def test_duplicate_english_ids_refused(self):
        with self.assertRaises(ValueError):
            prepare_rxr.convert([source_episode('1', 'en-US'), source_episode('1', 'en-IN')])

    def test_config_changes_only_the_data_path(self):
        config = prepare_rxr.rxr_config(R2R_CONFIG)
        self.assertEqual(config, R2R_CONFIG.replace('datasets/r2r/', 'datasets/rxr_en/'))
        absolute = R2R_CONFIG.replace('data_path: data/', 'data_path: /runtime/data/')
        self.assertEqual(prepare_rxr.rxr_config(absolute), absolute.replace('datasets/r2r/', 'datasets/rxr_en/'))
        with self.assertRaises(ValueError):
            prepare_rxr.rxr_config(R2R_CONFIG.replace('data_path', 'path'))


class WriteAndLoad(unittest.TestCase):
    def test_outputs_load_in_eval_support_and_are_written_once(self):
        import eval_support
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / 'RxR_VLNCE_v0'
            (source / 'val_unseen').mkdir(parents=True)
            with gzip.open(source / 'val_unseen/val_unseen_guide.json.gz', 'wt') as stream:
                json.dump({'episodes': [source_episode('1', 'en-US'), source_episode('2', 'te-IN'),
                                        source_episode('5', 'en-IN', 'zsNo4HB9uLZ')]}, stream)
            root = tmp / 'runtime'
            (root / 'configs').mkdir(parents=True)
            (root / 'configs/vln_r2r.yaml').write_text(R2R_CONFIG)
            command = [sys.executable, str(SCRIPTS / 'prepare_rxr.py'), '--source', str(source), '--root', str(root)]
            first = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(first.stdout)['episodes'], 2)
            annotation = eval_support.annotation_path(root, 'val_unseen', eval_support.RXR_DATASET)
            self.assertEqual(annotation, root / 'data/datasets/rxr_en/val_unseen/val_unseen.json.gz')
            data = json.load(gzip.open(annotation, 'rt'))
            self.assertEqual(data['instruction_vocab'], {'word_list': []})
            manifest, keys = eval_support.load_manifest(root / 'configs/manifests/rxr_en_full.json')
            self.assertEqual(manifest['annotation_sha256'], hashlib.sha256(annotation.read_bytes()).hexdigest())
            self.assertEqual(json.loads(keys[0])[:4], ['RxR_VLNCE_v0_en', 'val_unseen', 'mp3d/2azQ1b91cZZ/2azQ1b91cZZ.glb', '1'])
            available = {eval_support.episode_key(row, manifest['dataset'], 'val_unseen') for row in data['episodes']}
            self.assertEqual(set(keys), available)
            us, _ = eval_support.load_manifest(root / 'configs/manifests/rxr_en-US.json')
            india, _ = eval_support.load_manifest(root / 'configs/manifests/rxr_en-IN.json')
            self.assertEqual([e['episode_id'] for e in us['episodes']], ['1'])
            self.assertEqual([e['episode_id'] for e in india['episodes']], ['5'])
            self.assertEqual(us['annotation_sha256'], manifest['annotation_sha256'])
            self.assertIn('en-US', us['selection'])  # subset_manifest.py extends this field
            subprocess.run(command, check=True, capture_output=True, text=True)  # identical outputs: accepted
            (root / 'configs/vln_r2r.yaml').write_text(R2R_CONFIG.replace('/data/', '/other/'))
            self.assertNotEqual(subprocess.run(command, capture_output=True, text=True).returncode, 0)

    def test_rxr_only_on_val_unseen_and_r2r_unchanged(self):
        import eval_support
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.json'
            path.write_text(json.dumps({'dataset': 'RxR_VLNCE_v0_en', 'split': 'val_seen',
                                        'episodes': [{'scene_id': 'mp3d/a/a.glb', 'episode_id': '1'}]}))
            with self.assertRaises(ValueError):
                eval_support.load_manifest(path)
        self.assertEqual(eval_support.annotation_path('/r', 'val_unseen'),
                         Path('/r/data/datasets/r2r/val_unseen/val_unseen.json.gz'))


if __name__ == '__main__':
    unittest.main()
