"""Core and synthetic integration checks. No torch, Habitat, or real R2R assets."""
import copy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vln_robot.contracts import Action, Episode, Observation, Task, Transition
from vln_robot.backends.grid import GridBackend
from vln_robot.cli import load_config
from vln_robot.datasets.json_dataset import JsonDataset
from vln_robot.datasets.r2r import R2RDataset
from vln_robot.registry import create_component, list_components
from vln_robot.runner import run_config, stable_episode_seed, validate_config


class GuardPolicy:
    """An actual classpath plugin that rejects policy-visible answer fields."""
    observed_tasks = []

    def __init__(self, marker='expected'):
        self.marker = marker

    def reset(self, task, seed):
        assert isinstance(task, Task)
        assert set(vars(task)) == {'episode_id', 'instruction'}
        assert 'private-answer' not in repr(task)
        type(self).observed_tasks.append(task.episode_id)

    def act(self, observation):
        assert isinstance(observation, Observation)
        assert 'private-answer' not in repr(observation)
        assert not {'reference', 'metadata', 'goal_position', 'goals'} & set(observation.sensors)
        return Action.STOP

    def close(self):
        pass


class FailingPolicy(GuardPolicy):
    def act(self, observation):
        raise RuntimeError('intentional policy failure')


class TruncatingGrid(GridBackend):
    def step(self, action):
        value = super().step(action)
        value.truncated = True
        value.info['private_answer'] = 'private-answer'
        return value


class ContinuingPrivateInfoGrid(GridBackend):
    def step(self, action):
        value = super().step(action)
        value.info['reference'] = {'goal': 'private-answer'}
        return value


class TwoStepGuardPolicy(GuardPolicy):
    def reset(self, task, seed):
        super().reset(task, seed)
        self.calls = 0

    def act(self, observation):
        super().act(observation)
        self.calls += 1
        return Action.FORWARD if self.calls == 1 else Action.STOP


class CoreTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.path = self.base / 'episodes.json'
        self.document = {'schema_version': 1, 'episodes': [{
            'episode_id': 'one', 'scene_id': 'synthetic-room',
            'instruction': 'Move forward, then stop.', 'start_position': [1, 1],
            'reference': {'goal_position': [2, 1], 'secret': 'private-answer'},
            'metadata': {'secret': 'private-answer'}}]}
        self.path.write_text(json.dumps(self.document))
        self.config = {'dataset': {'type': 'json', 'options': {'path': str(self.path)}},
                       'backend': {'type': 'grid', 'options': {}},
                       'policy': {'type': 'scripted', 'options': {'actions': ['forward', 'stop']}},
                       'run': {'max_steps': 8, 'seed': 123}}

    def tearDown(self):
        self.temporary.cleanup()

    def records(self, directory):
        return [json.loads(line) for line in (directory / 'episodes.jsonl').read_text().splitlines()]

    def test_actions_change_observations_and_collisions_are_real(self):
        backend = GridBackend()
        episode = JsonDataset(str(self.path)).load()[0]
        start = backend.reset(episode, 1)
        moved = backend.step(Action.FORWARD)
        self.assertEqual(start.sensors['position'], [1, 1])
        self.assertEqual(moved.observation.sensors['position'], [2, 1])
        turned = backend.step(Action.LEFT)
        self.assertEqual(turned.observation.sensors['heading'], 'north')
        blocked = backend.step(Action.FORWARD)
        self.assertEqual(blocked.observation.sensors['position'], [2, 1])
        self.assertEqual(backend.metrics()['collisions'], 1)
        stopped = backend.step(Action.STOP)
        self.assertTrue(stopped.terminated)
        self.assertTrue(backend.metrics()['success'])
        self.assertNotIn('goal_position', stopped.observation.sensors)
        backend.close()

    def test_json_runner_stop_logs_sources_and_refuses_existing_output(self):
        output = self.base / 'run'
        summary = run_config(self.config, output)
        record = self.records(output)[0]
        self.assertEqual(summary['completed'], 1)
        self.assertFalse(summary['benchmark'])
        self.assertTrue(summary['synthetic'])
        self.assertEqual(record['actions'], ['forward', 'stop'])
        self.assertTrue(record['metrics']['success'])
        self.assertTrue(record['terminated'])
        self.assertFalse(record['truncated'])
        self.assertEqual(record['termination_reason'], 'stop')
        self.assertEqual(len(summary['component_sources']['backend']['source_sha256']), 64)
        events = [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[0]['sensor_summary']['position'], [1, 1])
        self.assertEqual(events[1]['sensor_summary']['position'], [2, 1])
        original = (output / 'summary.json').read_bytes()
        with self.assertRaises(FileExistsError):
            run_config(self.config, output)
        self.assertEqual((output / 'summary.json').read_bytes(), original)

    def test_policy_isolated_from_reference_metadata_and_transition_info(self):
        self.config['backend'] = {'classpath': __name__ + ':ContinuingPrivateInfoGrid'}
        self.config['policy'] = {'classpath': __name__ + ':TwoStepGuardPolicy', 'options': {'marker': 'plugin'}}
        summary = run_config(self.config, self.base / 'private')
        self.assertEqual(summary['completed'], 1)
        self.assertEqual(summary['technical_error'], 0)
        policy = create_component('policy', self.config['policy'])
        self.assertEqual(policy.marker, 'plugin')

    def test_step_limit_and_backend_truncation(self):
        self.config['policy']['options'] = {'actions': ['left'], 'repeat': True}
        self.config['run']['max_steps'] = 3
        output = self.base / 'limit'
        run_config(self.config, output)
        record = self.records(output)[0]
        self.assertEqual(record['steps'], 3)
        self.assertEqual(record['termination_reason'], 'max_steps')
        self.assertTrue(record['truncated'])
        self.assertFalse(record['terminated'])
        self.assertFalse(record['metrics']['success'])
        self.config['backend'] = {'classpath': __name__ + ':TruncatingGrid'}
        output = self.base / 'backend-limit'
        run_config(self.config, output)
        record = self.records(output)[0]
        self.assertEqual(record['steps'], 1)
        self.assertEqual(record['termination_reason'], 'backend_truncated')

    def test_stop_on_last_allowed_action_is_not_runner_truncation(self):
        self.config['run']['max_steps'] = 2
        output = self.base / 'stop-at-limit'
        run_config(self.config, output)
        record = self.records(output)[0]
        self.assertTrue(record['terminated'])
        self.assertFalse(record['truncated'])
        self.assertEqual(record['termination_reason'], 'stop')

    def test_technical_errors_are_logged_and_later_episodes_are_attempted(self):
        second = copy.deepcopy(self.document['episodes'][0])
        second['episode_id'] = 'two'
        self.document['episodes'].append(second)
        self.path.write_text(json.dumps(self.document))
        self.config['policy'] = {'classpath': __name__ + ':FailingPolicy'}
        output = self.base / 'errors'
        summary = run_config(self.config, output)
        self.assertEqual(summary['status'], 'technical_error')
        self.assertEqual(summary['technical_error'], 2)
        self.assertEqual(summary['completed'], 0)
        rows = self.records(output)
        self.assertEqual([row['episode_id'] for row in rows], ['one', 'two'])
        self.assertTrue(all(row['error_phase'] == 'policy_act' for row in rows))
        self.config['run']['fail_fast'] = True
        summary = run_config(self.config, self.base / 'fast-errors')
        self.assertEqual(summary['attempted'], 1)
        self.assertEqual(summary['missing'], 1)

    def test_setup_errors_also_leave_summary(self):
        self.config['policy'] = {'classpath': 'definitely_missing_plugin:Policy'}
        output = self.base / 'setup-error'
        summary = run_config(self.config, output)
        self.assertEqual(summary['status'], 'technical_error')
        self.assertEqual(summary['attempted'], 0)
        self.assertEqual(len(summary['lifecycle_errors']), 1)
        self.assertTrue((output / 'summary.json').is_file())

    def test_duplicate_ids_and_invalid_coordinates_rejected(self):
        self.document['episodes'].append(copy.deepcopy(self.document['episodes'][0]))
        self.path.write_text(json.dumps(self.document))
        with self.assertRaisesRegex(ValueError, 'Duplicate episode_id'):
            JsonDataset(str(self.path)).load()
        self.document['episodes'].pop()
        self.document['episodes'][0]['start_rotation'] = [0, 1, 0]
        self.path.write_text(json.dumps(self.document))
        with self.assertRaises(ValueError):
            JsonDataset(str(self.path)).load()

    def test_synthetic_r2r_json_and_gzip_parse_and_grid_run(self):
        # Entirely fabricated fixture, no real benchmark annotations copied.
        document = {'episodes': [{'episode_id': 7, 'scene_id': 'mp3d/synthetic/synthetic.glb',
            'instruction': {'instruction_text': 'Move two synthetic grid cells and stop.'},
            'start_position': [1, 0, 1],
            'goals': [{'position': [3, 0, 1]}], 'reference_path': [[1, 0, 1], [3, 0, 1]]}]}
        for suffix in ('.json', '.json.gz'):
            path = self.base / ('fabricated_r2r' + suffix)
            if suffix.endswith('.gz'):
                with gzip.open(path, 'wt') as stream:
                    json.dump(document, stream)
            else:
                path.write_text(json.dumps(document))
            episode = R2RDataset(str(path), scenes_root=str(self.base / 'scenes')).load()[0]
            self.assertEqual(episode.episode_id, '7')
            self.assertTrue(episode.scene_id.startswith(str(self.base / 'scenes')))
            self.assertIn('goals', episode.reference)
            config = copy.deepcopy(self.config)
            config['dataset'] = {'type': 'r2r', 'options': {'path': str(path), 'scenes_root': str(self.base / 'scenes')}}
            config['policy']['options']['actions'] = ['forward', 'forward', 'stop']
            output = self.base / ('r2r-run' + suffix)
            summary = run_config(config, output)
            self.assertEqual(summary['completed'], 1)
            self.assertTrue(summary['synthetic'])
            self.assertFalse(summary['benchmark'])
            self.assertTrue(self.records(output)[0]['metrics']['success'])

    def test_environment_and_relative_file_resolution(self):
        path = self.base / 'config.json'
        config = copy.deepcopy(self.config)
        config['dataset']['options']['path'] = '${VLN_TEST_FOLDER}/episodes.json'
        path.write_text(json.dumps(config))
        with patch.dict(os.environ, {'VLN_TEST_FOLDER': '.'}):
            resolved = load_config(path)
        self.assertEqual(resolved['dataset']['options']['path'], str(self.path))
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'VLN_TEST_FOLDER'):
                load_config(path)
        self.document['episodes'][0]['scene_id'] = 'assets/room.glb'
        self.path.write_text(json.dumps(self.document))
        self.assertEqual(JsonDataset(str(self.path)).load()[0].scene_id, str(self.base / 'assets/room.glb'))

    def test_seed_stability_and_lazy_component_imports(self):
        episode = JsonDataset(str(self.path)).load()[0]
        self.assertEqual(stable_episode_seed(123, episode), stable_episode_seed(123, episode))
        code = ('import sys; import vln_robot; from vln_robot.registry import list_components; '
                'from vln_robot.runner import stable_episode_seed; '
                'print(stable_episode_seed(123, vln_robot.Episode("one", "synthetic-room", "x"))); '
                'list_components(); assert "torch" not in sys.modules; assert "habitat" not in sys.modules')
        values = []
        for hashseed in ('1', '200'):
            env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONHASHSEED=hashseed)
            values.append(subprocess.check_output([sys.executable, '-c', code], env=env, text=True))
        self.assertEqual(values[0], values[1])
        self.assertEqual(int(values[0]), stable_episode_seed(123, episode))
        self.assertEqual(set(list_components()), {'backend', 'dataset', 'policy'})

    def test_relocation_keeps_seed_and_annotation_changes_are_fingerprinted(self):
        episode = JsonDataset(str(self.path)).load()[0]
        relocated = copy.deepcopy(episode)
        relocated.scene_id = '/relocated/assets/scene.glb'
        self.assertEqual(stable_episode_seed(123, episode), stable_episode_seed(123, relocated))
        first = run_config(self.config, self.base / 'before-data-edit')
        self.document['episodes'][0]['reference']['goal_position'] = [3, 1]
        self.path.write_text(json.dumps(self.document))
        second = run_config(self.config, self.base / 'after-data-edit')
        self.assertEqual(first['config_fingerprint'], second['config_fingerprint'])
        self.assertNotEqual(first['data_provenance']['source_file_sha256'],
                            second['data_provenance']['source_file_sha256'])
        self.assertNotEqual(first['data_provenance']['episode_content_sha256'],
                            second['data_provenance']['episode_content_sha256'])
        self.assertIn('[base_seed, episode_id]', first['seed_protocol'])
        provenance = json.loads((self.base / 'after-data-edit/provenance.json').read_text())
        self.assertEqual(provenance['seed_protocol'], second['seed_protocol'])
        self.assertEqual(provenance['data_provenance'], second['data_provenance'])

    def test_two_repository_examples_run_without_optional_dependencies(self):
        for name, count in [('grid_routes', 2), ('grid_limit', 1)]:
            config = load_config(ROOT / 'configs/examples' / (name + '.json'))
            self.assertEqual(validate_config(config)['episodes'], count)
            summary = run_config(config, self.base / name)
            self.assertEqual(summary['completed'], count)
            self.assertEqual(summary['technical_error'], 0)
            self.assertFalse(summary['benchmark'])


if __name__ == '__main__':
    unittest.main()
