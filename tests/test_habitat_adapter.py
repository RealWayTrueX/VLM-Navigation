"""Core import boundary plus explicitly opted-in real Habitat acceptance.

The real-scene tests need VLN_RUN_HABITAT_TESTS=1 and VLN_RUNTIME_ROOT. They do
not download assets and are skipped in the dependency-free core CI matrix.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class OptionalImportBoundaryTests(unittest.TestCase):
    def test_adapter_imports_do_not_load_optional_runtime(self):
        source = str(Path(__file__).resolve().parents[1] / 'src')
        code = ('import sys; import vln_robot.backends.habitat; '
                'import vln_robot.backends.langmap_habitat; '
                'import vln_robot.backends._langmap_worker; '
                'import vln_robot.policies.streamvln; '
                'assert not any(x in sys.modules for x in '
                '("torch", "numpy", "habitat", "habitat_sim", "transformers"))')
        env = dict(os.environ, PYTHONPATH=source)
        result = subprocess.run([sys.executable, '-S', '-c', code], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(os.environ.get('VLN_RUN_HABITAT_TESTS') == '1', 'requires opt-in real Habitat runtime and public assets')
class RealHabitatAdapterTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from vln_robot.backends.habitat import HabitatBackend
        from vln_robot.contracts import Episode
        self.np = np
        root = Path(os.environ['VLN_RUNTIME_ROOT'])
        self.recorded = np.load(root / 'outputs/demos/public_render_gpu1/observation_step_000.npz')
        self.after_forward = np.load(root / 'outputs/demos/public_render_gpu1/observation_step_001.npz')
        scene = root / 'data/public/habitat-test-scenes_v1.0/skokloster-castle.glb'
        self.backend = HabitatBackend(max_steps=2, gpu_device_id=0,
                                      expected_physical_gpu=int(os.environ.get('VLN_TEST_PHYSICAL_GPU', '1')))
        self.episode = Episode(episode_id='public-adapter-test', scene_id=str(scene),
                               instruction='Move forward and stop.',
                               start_position=self.recorded['agent_position'].tolist(),
                               start_rotation=self.recorded['agent_rotation_xyzw'].tolist(),
                               reference={'goal': [99, 99, 99]}, metadata={'private_test_marker': 'not-an-observation'})

    def tearDown(self):
        self.backend.close()
        self.recorded.close()
        self.after_forward.close()

    def test_real_sensors_coordinates_movement_and_truncation(self):
        from vln_robot.contracts import Action
        initial = self.backend.reset(self.episode, seed=20260915)
        self.assertTrue(self.np.array_equal(initial.sensors['rgb'], self.recorded['rgb']))
        self.assertTrue(self.np.array_equal(initial.sensors['depth_m'], self.recorded['depth_m']))
        self.assertNotIn('goal', initial.sensors)
        self.assertNotIn('reference', initial.sensors)
        self.assertNotIn('private_test_marker', initial.sensors)
        moved = self.backend.step(Action.FORWARD)
        self.assertTrue(self.np.array_equal(moved.observation.sensors['rgb'], self.after_forward['rgb']))
        self.assertTrue(self.np.allclose(moved.observation.sensors['gps'], self.after_forward['gps']))
        self.assertFalse(moved.terminated)
        turned = self.backend.step(Action.LEFT)
        self.assertTrue(turned.truncated)
        self.assertFalse(turned.terminated)
        self.assertGreater(abs(float(turned.observation.sensors['compass'])), 0.1)
        self.assertNotIn('success', self.backend.metrics())
        json.dumps(self.backend.metrics())

    def test_stop_is_terminal_without_fabricated_movement(self):
        from vln_robot.contracts import Action
        initial = self.backend.reset(self.episode, seed=20260915)
        stopped = self.backend.step(Action.STOP)
        self.assertTrue(stopped.terminated)
        self.assertFalse(stopped.truncated)
        self.assertTrue(self.np.array_equal(stopped.observation.sensors['rgb'], initial.sensors['rgb']))
        self.assertEqual(self.backend.metrics()['path_length_m'], 0.0)
        with self.assertRaises(RuntimeError):
            self.backend.step(Action.FORWARD)

    def test_sensors_match_actual_habitat_lab_after_turns(self):
        """Compare an independent Lab Env before and after physical actions."""
        import habitat
        from habitat.core.dataset import Dataset
        from habitat.tasks.vln.vln import InstructionData, VLNEpisode
        from habitat_baselines.config.default import get_config
        from vln_robot.contracts import Action
        upstream = Path(os.environ['VLN_STREAMVLN_ROOT'])
        sys.path.insert(0, str(upstream / 'streamvln'))
        from habitat_extensions import measures  # noqa: F401: register configs
        config = get_config(str(upstream / 'config/vln_r2r.yaml'))
        with habitat.config.read_write(config):
            config.habitat.task.measurements = {}
            config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
        episode = VLNEpisode(episode_id='lab-parity', scene_id=self.episode.scene_id,
                             start_position=self.episode.start_position,
                             start_rotation=self.episode.start_rotation,
                             goals=[], reference_path=[], trajectory_id=0,
                             instruction=InstructionData(instruction_text=self.episode.instruction))
        dataset = Dataset()
        dataset.episodes = [episode]
        reference = []
        keys = ('rgb', 'depth', 'gps', 'compass')
        ids = [1] * 6 + [2] * 6
        env = habitat.Env(config=config, dataset=dataset)
        try:
            env.seed(20260915)
            env.current_episode = episode
            observation = env.reset()
            reference.append({k: observation[k].copy() for k in keys})
            for action in ids:
                observation = env.step(action)
                reference.append({k: observation[k].copy() for k in keys})
        finally:
            env.close()
        self.backend.max_steps = 48
        observation = self.backend.reset(self.episode, 20260915)
        errors = {'rgb_max_abs_error': 0.0, 'normalized_depth_max_abs_error': 0.0,
                  'gps_max_abs_error': 0.0, 'compass_max_abs_error': 0.0}
        for index, old in enumerate(reference):
            if index:
                observation = self.backend.step(Action.FORWARD if ids[index - 1] == 1 else Action.LEFT).observation
            s = observation.sensors
            actual = {'rgb': s['rgb'], 'depth': (self.np.clip(s['depth_m'], 0, 10) / 10)[..., None],
                      'gps': s['gps'], 'compass': self.np.asarray([s['compass']])}
            for key, error_key in zip(keys, errors):
                error = float(self.np.max(self.np.abs(actual[key].astype(float) - old[key].astype(float))))
                errors[error_key] = max(errors[error_key], error)
        report = dict(errors, observation_count=len(reference), actions=ids,
                      reference='Actual locked Habitat-Lab Env', benchmark=False)
        requested = os.environ.get('VLN_HABITAT_TEST_OUTPUT_DIR')
        if requested:
            root = Path(requested)
            root.mkdir(parents=True, exist_ok=False)
        else:
            root = Path(tempfile.mkdtemp(prefix='modular_habitat_sensor_parity_',
                        dir=Path(os.environ['VLN_RUNTIME_ROOT']) / 'outputs'))
        (root / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
        for key, value in errors.items():
            self.assertLessEqual(value, 1e-6, key)


if __name__ == '__main__':
    unittest.main()
