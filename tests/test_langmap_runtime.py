"""Real subprocess/core integration tests with an explicitly synthetic worker.

No Habitat, NumPy, GPU, downloaded annotations or scenes are required.
"""
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vln_robot.backends.langmap_habitat import LangMapHabitatBackend
from vln_robot.backends._langmap_worker import final_position_metrics, inside, nearest_goal_distance
from vln_robot.contracts import Action, Episode
from vln_robot.policies.scripted import ScriptedPolicy
from vln_robot.registry import create_component
from vln_robot.runner import run_config

FIXTURE = ROOT / 'tests/fixtures/langmap_worker.py'


class GuardPolicy(ScriptedPolicy):
    def reset(self, task, seed):
        assert set(vars(task)) == {'episode_id', 'instruction'}
        assert 'private-answer' not in repr(task)
        super().reset(task, seed)

    def act(self, observation):
        assert set(observation.sensors) == {'rgb_path'}
        assert Path(observation.sensors['rgb_path']).is_file()
        assert 'private-answer' not in repr(observation)
        return super().act(observation)


class ScoreTests(unittest.TestCase):
    def test_final_position_scoring_keeps_stop_as_separate_endpoint(self):
        for reason in ('stop', 'max_steps', 'backend_truncated'):
            value = final_position_metrics(2, 0.1, 4, reason)
            self.assertEqual(value['success'], 1)
            self.assertEqual(value['spl'], 0.5)
            self.assertEqual(value['success_with_policy_stop'], float(reason == 'stop'))
            self.assertFalse(value['benchmark'])
        self.assertEqual(final_position_metrics(2, 0.25, 2, 'stop')['success'], 0)
        self.assertEqual(final_position_metrics(0, 0, 0, 'stop')['spl'], 1)
        self.assertEqual(final_position_metrics(None, 0.1, 2, 'stop')['spl'], 0)
        self.assertEqual(final_position_metrics(2, None, 2, 'stop')['success'], 0)
        self.assertIsNone(final_position_metrics(float('inf'), float('inf'), 2, 'stop')['final_geodesic_distance_m'])
        with self.assertRaises(ValueError):
            final_position_metrics(1, 0.1, float('nan'), 'stop')

    def test_distance_is_minimum_of_individual_queries_with_unreachable_filter(self):
        class Query:
            pass
        class Finder:
            called = []
            def find_path(self, query):
                self.called.append(query.requested_ends)
                assert len(query.requested_ends) == 1
                query.geodesic_distance = query.requested_ends[0][0]
                return query.geodesic_distance != 99
        finder = Finder()
        goals = [{'position': [value, 0, 0]} for value in (8, 99, 2, float('inf'), float('nan'))]
        self.assertEqual(nearest_goal_distance(finder, [0, 0, 0], goals, Query), 2)
        self.assertEqual(len(finder.called), 5)
        self.assertIsNone(nearest_goal_distance(finder, [0, 0, 0], [{'position': [99, 0, 0]}], Query))


class RuntimeBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)

    def backend(self, **options):
        arguments = dict(python_path=sys.executable, observations_dir=str(self.base / 'observations'),
                         scenes_root=str(self.base / 'scenes'), max_steps=2, timeout_seconds=3)
        arguments.update(options)
        backend = create_component('backend', {'type': 'langmap_habitat', 'options': arguments})
        backend._worker_path = FIXTURE
        self.addCleanup(backend.close)
        return backend

    def episode(self):
        return Episode('synthetic', str(self.base / 'scenes/test.glb'), 'Turn and stop',
                       [0, 0, 0], [0, 0, 0, 1], reference={'goals': [{'position': [9, 0, 0]}]})

    def test_registered_backend_transports_rgb_and_stop_without_extra_motion(self):
        backend = self.backend()
        observation = backend.reset(self.episode(), 42)
        self.assertEqual(observation.step, 0)
        self.assertEqual(set(observation.sensors), {'rgb_path'})
        self.assertEqual(backend.step(Action.FORWARD).observation.step, 1)
        stopped = backend.step(Action.STOP)
        self.assertTrue(stopped.terminated)
        self.assertFalse(stopped.truncated)
        backend.end_episode('stop')
        self.assertEqual(backend.metrics()['path_length_m'], 0.25)
        self.assertEqual(backend.metrics()['steps'], 2)
        with self.assertRaises(RuntimeError):
            backend.step(Action.FORWARD)
        process = backend._process
        backend.close()
        self.assertIsNotNone(process.poll())
        backend.close()

    def test_step_limit_and_multiple_resets(self):
        backend = self.backend()
        backend.reset(self.episode(), 1)
        backend.step(Action.LEFT)
        transition = backend.step(Action.RIGHT)
        self.assertTrue(transition.truncated)
        backend.end_episode('max_steps')
        self.assertEqual(backend.metrics()['termination_reason'], 'max_steps')
        self.assertEqual(backend.reset(self.episode(), 2).step, 0)

    def test_process_exit_timeout_and_sensor_leak_are_reported(self):
        for behavior, message in [('exit', 'exited'), ('timeout', 'timed out'), ('leak', 'only rgb_path')]:
            with self.subTest(behavior=behavior):
                backend = self.backend(observations_dir=str(self.base / behavior), timeout_seconds=1,
                                       worker_env={'LANGMAP_FIXTURE_BEHAVIOR': behavior})
                with self.assertRaisesRegex((RuntimeError, ValueError), message):
                    backend.reset(self.episode(), 0)
                backend.end_episode('technical_error')
                backend.close()

    def test_scheduler_gpu_visibility_cannot_be_overridden(self):
        with self.assertRaisesRegex(ValueError, 'scheduler'):
            self.backend(worker_env={'CUDA_VISIBLE_DEVICES': '7'})

    def test_native_worker_control_plane_without_habitat(self):
        requests = [dict(id=1, operation='configure', options={
            'observations_dir': str(self.base), 'scenes_root': str(self.base)}),
            dict(id=2, operation='close')]
        result = subprocess.run([sys.executable, str(ROOT / 'src/vln_robot/backends/_langmap_worker.py')],
                                input=''.join(json.dumps(row) + '\n' for row in requests),
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        responses = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([row['id'] for row in responses], [1, 2])
        self.assertTrue(all(row['ok'] for row in responses))

    def test_dataset_backend_policy_runner_end_to_end_without_model(self):
        annotations = self.base / 'annotations'
        annotations.mkdir()
        row = dict(episode_id=0, start_position=[0, 0, 0], start_rotation=[0, 0, 0, 1],
                   target_object_ids=['chair_1'], object_category='chair', room_name='Bedroom',
                   region_id='r1', instance_id='chair_1')
        document = {'goals': [{'object_id': 'chair_1', 'position': [1, 0, 0],
                               'annot_unique_concise_description': 'red chair'}],
                    'region_annotation': {'r1': {'region_category': 'Bedroom', 'concise_description': 'a rug'}}}
        for level in ('instance', 'region', 'room', 'object'):
            document['episodes_by_' + level + '_level'] = [row]
        with gzip.open(annotations / '00999-Synthetic.json.gz', 'wt', encoding='utf-8') as stream:
            json.dump(document, stream)
        config = {
            'dataset': {'type': 'langmap', 'options': {'path': str(annotations), 'scenes_root': str(self.base / 'scenes')}},
            'backend': {'type': 'langmap_habitat', 'options': {
                'python_path': sys.executable, 'observations_dir': str(self.base / 'observations'),
                'scenes_root': str(self.base / 'scenes'), 'max_steps': 500}},
            'policy': {'classpath': 'test_langmap_runtime:GuardPolicy', 'options': {'actions': ['left', 'forward', 'right', 'forward', 'stop']}},
            'run': {'max_steps': 5}}
        original_start = LangMapHabitatBackend._start
        def start_fixture(instance):
            instance._worker_path = FIXTURE
            return original_start(instance)
        with patch.object(LangMapHabitatBackend, '_start', start_fixture):
            summary = run_config(config, self.base / 'run')
        self.assertEqual(summary['status'], 'completed')
        self.assertEqual(summary['completed'], 4)
        self.assertFalse(summary['benchmark'])
        rows = [json.loads(line) for line in (self.base / 'run/episodes.jsonl').read_text().splitlines()]
        self.assertTrue(all(row['actions'] == ['left', 'forward', 'right', 'forward', 'stop'] for row in rows))
        self.assertTrue(all(row['metrics']['path_length_m'] == 0.5 for row in rows))


if __name__ == '__main__':
    unittest.main()
