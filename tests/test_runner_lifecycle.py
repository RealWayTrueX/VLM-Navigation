"""Stdlib-only lifecycle checks using synthetic classpath plugins."""
import contextlib
import io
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
from vln_robot.cli import main
from vln_robot.contracts import Action, Observation, Transition
from vln_robot.runner import _append, run_config


class LifecycleBackend:
    synthetic = True
    instances = []

    def __init__(self, reset_step=0, step_increment=1, stop_increment=1,
                 interrupt_phase=None, fail_end=False, assets=False):
        self.reset_step, self.step_increment = reset_step, step_increment
        self.stop_increment, self.interrupt_phase = stop_increment, interrupt_phase
        self.fail_end, self.assets = fail_end, assets
        self.episode_id = None
        self.ends, self.metrics_calls = [], []
        self.closed = False
        type(self).instances.append(self)

    @property
    def asset_provenance(self):
        if not self.assets:
            return {}
        return {'status': 'reported', 'scene': self.episode_id,
                'scope': 'synthetic on-disk identity fixture'}

    def reset(self, episode, seed):
        self.episode_id = episode.episode_id
        self.step_number = self.reset_step
        if self.interrupt_phase == 'reset':
            raise KeyboardInterrupt()
        return Observation({'position': [0, 0]}, step=self.step_number)

    def step(self, action):
        if self.interrupt_phase == 'step':
            raise KeyboardInterrupt()
        self.step_number += self.stop_increment if action == Action.STOP else self.step_increment
        return Transition(Observation({'position': [self.step_number, 0]}, self.step_number),
                          terminated=action == Action.STOP)

    def end_episode(self, reason):
        self.ends.append((self.episode_id, reason))
        if self.fail_end:
            raise RuntimeError('synthetic cleanup failure')

    def metrics(self):
        assert self.ends[-1][0] == self.episode_id, 'end_episode must precede metrics'
        self.metrics_calls.append(self.episode_id)
        if self.interrupt_phase == 'metrics':
            raise KeyboardInterrupt()
        return {'termination_reason': self.ends[-1][1]}

    def close(self):
        self.closed = True
        if self.interrupt_phase == 'close':
            raise KeyboardInterrupt()


class LifecyclePolicy:
    instances = []

    def __init__(self, interrupt_episode=None, interrupt_after=1, setup_interrupt=False,
                 failure_episode=None, close_interrupt=False, assets=False):
        if setup_interrupt:
            raise KeyboardInterrupt()
        self.interrupt_episode, self.interrupt_after = interrupt_episode, interrupt_after
        self.failure_episode, self.close_interrupt = failure_episode, close_interrupt
        self.assets, self.closed = assets, False
        self.tasks = []
        type(self).instances.append(self)

    @property
    def asset_provenance(self):
        return {'status': 'reported', 'model_sha256': 'synthetic-model-identity'} if self.assets else {}

    def reset(self, task, seed):
        self.episode_id = task.episode_id
        self.tasks.append(task.episode_id)

    def act(self, observation):
        if self.episode_id == self.failure_episode:
            raise ValueError('synthetic policy failure')
        if self.episode_id == self.interrupt_episode and observation.step >= self.interrupt_after:
            raise KeyboardInterrupt()
        return Action.FORWARD if observation.step == 0 else Action.STOP

    def close(self):
        self.closed = True
        if self.close_interrupt:
            raise KeyboardInterrupt()


class LegacyLifecycleBackend(LifecycleBackend):
    end_episode = None

    def metrics(self):
        return {'steps': self.step_number}


class SignalPolicy(LifecyclePolicy):
    def act(self, observation):
        import signal
        os.kill(os.getpid(), signal.SIGINT)
        raise AssertionError('SIGINT must interrupt this policy call')


class RunnerLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.path = self.base / 'episodes.json'
        self.path.write_text(json.dumps({'schema_version': 1, 'episodes': [
            {'episode_id': name, 'scene_id': 'synthetic-scene', 'instruction': 'Move then stop.'}
            for name in ('first', 'second', 'third')]}))
        self.config = {
            'dataset': {'type': 'json', 'options': {'path': str(self.path)}},
            'backend': {'classpath': __name__ + ':LifecycleBackend', 'options': {}},
            'policy': {'classpath': __name__ + ':LifecyclePolicy', 'options': {}},
            'run': {'seed': 123, 'max_steps': 4}}
        self.output = self.base / 'run'
        LifecycleBackend.instances.clear()
        LifecyclePolicy.instances.clear()

    def tearDown(self):
        self.temporary.cleanup()

    def run_case(self):
        result = run_config(self.config, self.output)
        self.assertEqual(result, json.loads((self.output / 'summary.json').read_text()))
        rows = [json.loads(line) for line in (self.output / 'episodes.jsonl').read_text().splitlines()]
        return result, rows

    def test_steps_include_stop_and_end_notification_precedes_metrics(self):
        summary, rows = self.run_case()
        self.assertEqual(summary['status'], 'completed')
        self.assertEqual(summary['interrupted'], 0)
        self.assertEqual([row['steps'] for row in rows], [2, 2, 2])
        events = [json.loads(line) for line in (self.output / 'events.jsonl').read_text().splitlines()]
        self.assertEqual([event['observation_step'] for event in events], [0, 1, 2] * 3)
        self.assertEqual(LifecycleBackend.instances[-1].ends,
                         [('first', 'stop'), ('second', 'stop'), ('third', 'stop')])

    def test_backend_without_optional_end_hook_remains_compatible(self):
        self.config['backend']['classpath'] = __name__ + ':LegacyLifecycleBackend'
        summary, rows = self.run_case()
        self.assertEqual(summary['completed'], 3)
        self.assertEqual(summary['component_assets']['backend'], {'status': 'not_reported'})
        self.assertTrue(all(row['backend_assets'] == {'status': 'not_reported'} for row in rows))

    def test_invalid_reset_clock_is_technical_error_before_policy_reset(self):
        self.config['backend']['options']['reset_step'] = 1
        summary, rows = self.run_case()
        self.assertEqual(summary['technical_error'], 3)
        self.assertEqual(LifecyclePolicy.instances[-1].tasks, [])
        self.assertTrue(all(row['error_phase'] == 'backend_reset' for row in rows))
        self.assertIn('Expected Observation.step 0, got 1', rows[0]['error_message'])
        self.assertTrue(all(reason == 'technical_error' for _, reason in LifecycleBackend.instances[-1].ends))

    def test_stale_step_and_stop_clock_are_technical_errors(self):
        for option, requested in [('step_increment', 'forward'), ('stop_increment', 'stop')]:
            with self.subTest(option=option):
                self.config['backend']['options'] = {option: 0}
                self.output = self.base / option
                summary, rows = self.run_case()
                self.assertEqual(summary['technical_error'], 3)
                self.assertTrue(all(row['error_phase'] == 'backend_step' for row in rows))
                self.assertTrue(all(row['requested_action'] == requested for row in rows))

    def test_interrupt_preserves_completed_rows_and_counts_current_separately(self):
        self.config['policy']['options']['interrupt_episode'] = 'second'
        summary, rows = self.run_case()
        self.assertEqual([row['status'] for row in rows], ['completed', 'interrupted'])
        self.assertEqual(rows[1]['actions'], ['forward'])
        self.assertEqual(rows[1]['interruption_phase'], 'policy_act')
        self.assertEqual((summary['expected'], summary['attempted'], summary['completed'],
                          summary['technical_error'], summary['interrupted'], summary['missing']),
                         (3, 2, 1, 0, 1, 1))
        self.assertEqual(summary['coverage'], 1 / 3)
        self.assertEqual(summary['status'], 'interrupted')
        self.assertEqual(LifecycleBackend.instances[-1].ends, [('first', 'stop'), ('second', 'interrupted')])
        self.assertTrue(LifecycleBackend.instances[-1].closed)
        self.assertTrue(LifecyclePolicy.instances[-1].closed)

    def test_setup_interrupt_writes_summary_and_closes_constructed_backend(self):
        self.config['policy']['options']['setup_interrupt'] = True
        summary, rows = self.run_case()
        self.assertEqual(summary['status'], 'interrupted')
        self.assertEqual((summary['attempted'], summary['missing'], summary['technical_error']), (0, 3, 0))
        self.assertEqual(rows, [])
        self.assertTrue(LifecycleBackend.instances[-1].closed)

    def test_reset_step_and_metrics_interruptions_stop_after_current_episode(self):
        for phase in ('reset', 'step', 'metrics'):
            with self.subTest(phase=phase):
                self.config['backend']['options']['interrupt_phase'] = phase
                self.output = self.base / phase
                summary, rows = self.run_case()
                self.assertEqual(summary['status'], 'interrupted')
                self.assertEqual((summary['interrupted'], summary['technical_error'], summary['missing']), (1, 0, 2))
                self.assertEqual(len(LifecycleBackend.instances[-1].ends), 1)
                reason = 'stop' if phase == 'metrics' else 'interrupted'
                self.assertEqual(LifecycleBackend.instances[-1].ends[0][1], reason)
                self.assertEqual(rows[0]['status'], 'interrupted')

    def test_end_hook_failure_preserves_primary_interruption(self):
        self.config['backend']['options']['fail_end'] = True
        self.config['policy']['options'].update(interrupt_episode='first', interrupt_after=0)
        summary, rows = self.run_case()
        self.assertEqual(summary['status'], 'interrupted')
        self.assertEqual((summary['technical_error'], summary['interrupted']), (0, 1))
        self.assertEqual(rows[0]['interruption_phase'], 'policy_act')
        self.assertEqual(rows[0]['cleanup_errors'][0]['error_message'], 'synthetic cleanup failure')
        self.assertEqual(summary['lifecycle_errors'][0]['phase'], 'end_episode')

    def test_end_hook_failure_is_technical_error_without_duplicate_notification(self):
        self.config['backend']['options']['fail_end'] = True
        summary, rows = self.run_case()
        self.assertEqual(summary['technical_error'], 3)
        self.assertEqual(len(LifecycleBackend.instances[-1].ends), 3)
        self.assertTrue(all(row['error_phase'] == 'end_episode' for row in rows))
        self.assertEqual(LifecycleBackend.instances[-1].metrics_calls, [])

    def test_runner_limit_notifies_backend_before_metrics(self):
        self.config['run']['max_steps'] = 1
        summary, rows = self.run_case()
        self.assertEqual(summary['completed'], 3)
        self.assertTrue(all(row['truncated'] for row in rows))
        self.assertTrue(all(row['metrics']['termination_reason'] == 'max_steps' for row in rows))

    def test_close_interrupt_does_not_prevent_other_resource_close(self):
        self.config['policy']['options']['close_interrupt'] = True
        summary, rows = self.run_case()
        self.assertEqual(summary['status'], 'interrupted')
        self.assertEqual((summary['completed'], summary['interrupted'], summary['technical_error']), (3, 0, 0))
        self.assertEqual(summary['coverage'], 1)
        self.assertEqual(summary['interruptions'][0]['phase'], 'policy_close')
        self.assertTrue(LifecycleBackend.instances[-1].closed)

    def test_record_fsync_interrupt_keeps_fully_written_record_once(self):
        with patch('vln_robot.runner.os.fsync', side_effect=[KeyboardInterrupt(), None]):
            summary, rows = self.run_case()
        self.assertEqual(summary['status'], 'interrupted')
        self.assertEqual((summary['completed'], summary['interrupted'], summary['missing']), (1, 0, 2))
        self.assertEqual([row['episode_id'] for row in rows], ['first'])

    def test_partial_jsonl_write_is_rolled_back(self):
        class InterruptedStream(io.StringIO):
            def write(self, payload):
                super().write(payload[:4])
                raise KeyboardInterrupt()
        stream = InterruptedStream('previous-record\n')
        stream.seek(0, 2)
        with self.assertRaises(KeyboardInterrupt):
            _append(stream, {'episode_id': 'not-fully-written'})
        self.assertEqual(stream.getvalue(), 'previous-record\n')

    def test_asset_snapshots_distinguish_setup_from_each_scene(self):
        self.config['backend']['options']['assets'] = True
        self.config['policy']['options']['assets'] = True
        summary, rows = self.run_case()
        provenance = json.loads((self.output / 'provenance.json').read_text())
        self.assertEqual(summary['component_assets'], provenance['component_assets'])
        self.assertEqual(provenance['component_assets']['dataset'], {'status': 'not_reported'})
        self.assertIsNone(provenance['component_assets']['backend']['scene'])
        self.assertEqual([row['backend_assets']['scene'] for row in rows], ['first', 'second', 'third'])
        self.assertIn('on-disk', summary['asset_provenance_scope'])
        self.assertTrue(all('policy_assets' not in row for row in rows))

    def test_cli_returns_130_for_interrupted_run(self):
        self.config['policy']['options'].update(interrupt_episode='first', interrupt_after=0)
        config_path = self.base / 'config.json'
        config_path.write_text(json.dumps(self.config))
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(['run', '--config', str(config_path), '--output-dir', str(self.output)])
        self.assertEqual(code, 130)
        self.assertEqual(json.loads((self.output / 'summary.json').read_text())['status'], 'interrupted')

    def test_real_sigint_in_cli_process_writes_interrupted_summary(self):
        self.config['policy'] = {'classpath': 'test_runner_lifecycle:SignalPolicy'}
        # Explicit names are importable in the fresh CLI process regardless of
        # how unittest imported this module in the parent process.
        self.config['backend']['classpath'] = 'test_runner_lifecycle:LifecycleBackend'
        config_path = self.base / 'config.json'
        config_path.write_text(json.dumps(self.config))
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT / 'tests')])
        result = subprocess.run([sys.executable, '-m', 'vln_robot', 'run', '--config', str(config_path),
                                 '--output-dir', str(self.output)], env=env, capture_output=True,
                                text=True, timeout=10)
        self.assertEqual(result.returncode, 130, result.stderr)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual((summary['status'], summary['interrupted'], summary['technical_error']),
                         ('interrupted', 1, 0))


if __name__ == '__main__':
    unittest.main()
