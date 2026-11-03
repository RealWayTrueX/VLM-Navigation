"""Memory-slot selection rules for the G1 diagnostic; synthetic inputs only, no simulator."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrations/streamvln/scripts'))
import memory_probe as mp  # noqa: E402


def yaw_quaternion(yaw):
    return [math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0]


class SelectionRules(unittest.TestCase):
    def test_uniform_matches_upstream_slice_at_every_session_start(self):
        for start in range(32, 501, 32):
            expected = list(range(start))[slice(0, start, start // 8)]
            self.assertEqual(mp.uniform_indices(start, 8), expected)
            self.assertEqual(len(mp.uniform_indices(start, 8)), 8)
        self.assertEqual(mp.uniform_indices(32, None, 4), list(range(0, 32, 4)))
        with self.assertRaises(ValueError):
            mp.uniform_indices(0, 8)
        with self.assertRaises(ValueError):
            mp.uniform_indices(4, 8)

    def test_recent_is_the_eight_frames_before_the_session(self):
        self.assertEqual(mp.recent_indices(64, 8), list(range(56, 64)))
        with self.assertRaises(ValueError):
            mp.recent_indices(4, 8)

    def test_format_preserving_and_order_controls(self):
        self.assertEqual(mp.current_indices(64, 8), [64] * 8)
        with self.assertRaises(ValueError):
            mp.current_indices(0, 8)
        uniform = mp.uniform_indices(64, 8)
        self.assertEqual(mp.reversed_indices(uniform), uniform[::-1])
        shuffled = mp.shuffled_indices(uniform, episode_seed=123, session_start=64)
        self.assertEqual(sorted(shuffled), uniform)
        self.assertNotEqual(shuffled, uniform)
        self.assertEqual(shuffled, mp.shuffled_indices(uniform, 123, 64))            # deterministic
        self.assertNotEqual(shuffled, mp.shuffled_indices(uniform, 123, 64, memory_seed=1))
        self.assertNotEqual(shuffled, mp.shuffled_indices(uniform, 124, 64))
        self.assertEqual(mp.shuffled_indices([5], 1, 32), [5])
        self.assertEqual(mp.FORMAT_PRESERVING_NULLS, ('current', 'black'))
        self.assertTrue(all(mp.mode_spec(m)['injects_memory'] for m in mp.FORMAT_PRESERVING_NULLS + mp.ORDER_CONTROLS))

    def test_modes_are_explicit_and_only_uniform_is_not_diagnostic(self):
        self.assertEqual(set(mp.MODES), {'uniform', 'none', 'recent', 'oracle', 'oracle_distinct', 'foreign',
                                         'current', 'shuffle', 'reverse', 'black'})
        self.assertFalse(mp.is_diagnostic('uniform'))
        self.assertTrue(all(mp.is_diagnostic(m) for m in mp.MODES if m != 'uniform'))
        self.assertFalse(mp.mode_spec('none')['injects_memory'])
        self.assertTrue(mp.mode_spec('oracle')['uses_reference_path'])
        with self.assertRaises(ValueError):
            mp.mode_spec('learned')

    def test_yaw_conventions_follow_habitat_forward_minus_z(self):
        for yaw in (0.0, math.pi / 2, -math.pi / 3, 2.5):
            self.assertAlmostEqual(mp.yaw_from_rotation_wxyz(yaw_quaternion(yaw)), math.atan2(math.sin(yaw), math.cos(yaw)))
        self.assertAlmostEqual(mp.yaw_from_direction(0, -1), 0.0)       # forward
        self.assertAlmostEqual(mp.yaw_from_direction(-1, 0), math.pi / 2)  # left turn
        with self.assertRaises(ValueError):
            mp.yaw_from_rotation_wxyz([0, 0, 0, 0])

    def test_route_yaws_skip_zero_length_segments(self):
        path = [[0, 0, 0], [0, 0, 0], [0, 0, -2], [2, 0, -2]]
        yaws = mp.route_yaws(path)
        self.assertAlmostEqual(yaws[0], 0.0)
        self.assertAlmostEqual(yaws[1], 0.0)
        self.assertAlmostEqual(yaws[2], mp.yaw_from_direction(2, 0))
        self.assertAlmostEqual(yaws[3], mp.yaw_from_direction(2, 0))
        self.assertEqual(mp.route_yaws([[1, 0, 1]]), [0.0])

    def test_oracle_prefers_aligned_frames_near_route_nodes_and_fills_uniformly(self):
        path = [[0, 0, 0], [0, 0, -4], [4, 0, -4]]
        positions = [[0, 0, 10.0]] * 32
        yaws = [0.0] * 32
        positions[3], yaws[3] = [0.2, 0, 0], math.pi        # near node 0, facing away
        positions[5], yaws[5] = [0.5, 0, 0], 0.0            # near node 0, facing the route
        positions[17], yaws[17] = [0, 0, -4.5], mp.yaw_from_direction(1, 0)
        positions[30], yaws[30] = [4, 3.5, -4], 0.0         # other floor: outside the 3D radius
        fallback = mp.uniform_indices(32, 8)
        chosen, info = mp.oracle_indices(32, 8, positions, yaws, path, fallback)
        self.assertEqual(info['anchor_steps'], [5, 17])
        self.assertEqual(len(chosen), 8)
        self.assertEqual(chosen, sorted(chosen))
        self.assertTrue({5, 17} <= set(chosen))
        self.assertNotIn(3, chosen)
        self.assertNotIn(30, chosen)
        self.assertEqual(set(chosen) - {5, 17}, set(fallback[:6]))

    def test_oracle_thins_extra_anchors_and_never_uses_future_frames(self):
        path = [[0, 0, -float(i)] for i in range(12)]
        positions = [[0, 0, -i * 0.5] for i in range(40)]
        yaws = [0.0] * 40
        chosen, info = mp.oracle_indices(24, 8, positions, yaws, path, mp.uniform_indices(24, 8))
        self.assertEqual(len(chosen), 8)
        self.assertTrue(all(i < 24 for i in chosen))
        self.assertEqual(info['anchor_count'], 8)
        with self.assertRaises(ValueError):
            mp.oracle_indices(32, 8, positions[:10], yaws[:10], path, mp.uniform_indices(32, 8))

    def test_distinct_oracle_never_uses_a_uniform_frame(self):
        path = [[0, 0, 0], [0, 0, -4], [4, 0, -4]]
        positions = [[0, 0, 10.0]] * 32
        yaws = [0.0] * 32
        positions[4], yaws[4] = [0.1, 0, 0], 0.0            # best anchor of node 0, but a uniform frame
        positions[5], yaws[5] = [0.5, 0, 0], 0.0            # second best: the distinct pick takes it
        positions[17], yaws[17] = [0, 0, -4.5], mp.yaw_from_direction(1, 0)
        uniform = mp.uniform_indices(32, 8)
        plain, _ = mp.oracle_indices(32, 8, positions, yaws, path, uniform)
        self.assertIn(4, plain)
        chosen, info = mp.distinct_oracle_indices(32, 8, positions, yaws, path, uniform)
        self.assertEqual(info['anchor_steps'], [5, 17])
        self.assertEqual(len(chosen), 8)
        self.assertEqual(chosen, sorted(chosen))
        self.assertFalse(set(chosen) & set(uniform))
        self.assertEqual(set(chosen) - {5, 17}, {2, 6, 10, 14, 18, 22})   # the grid halfway between uniform frames

    def test_distinct_oracle_fills_from_the_nearest_frames_when_the_grid_runs_out(self):
        positions = [[0, 0, 10.0]] * 64
        yaws = [0.0] * 64
        uniform = mp.uniform_indices(64, 8)
        chosen, info = mp.distinct_oracle_indices(64, 8, positions, yaws, [[0, 0, 0]], uniform)
        self.assertEqual(info['anchor_count'], 0)
        self.assertEqual(chosen, [4, 12, 20, 28, 36, 44, 52, 60])
        self.assertEqual(mp.mode_spec('oracle_distinct')['uses_reference_path'], True)

    def test_polyline_samples_follow_arc_length_from_the_route_start(self):
        samples = mp.polyline_samples([[0, 0, 0], [0, 0, -4], [4, 0, -4]], 8)
        self.assertEqual(len(samples), 8)
        self.assertEqual(samples[0]['position'], [0.0, 0.0, 0.0])
        self.assertEqual(samples[2]['position'], [0.0, 0.0, -2.0])
        self.assertEqual(samples[4]['position'], [0.0, 0.0, -4.0])
        self.assertEqual(samples[6]['position'], [2.0, 0.0, -4.0])
        self.assertAlmostEqual(samples[1]['yaw'], 0.0)
        self.assertAlmostEqual(samples[6]['yaw'], mp.yaw_from_direction(1, 0))
        self.assertEqual(len(mp.polyline_samples([[1, 0, 1]], 8)), 8)

    def test_donor_is_deterministic_same_scene_different_route_and_distant_goal(self):
        own = ('k3', [[0, 0, 0], [0, 0, -5]], [0, 0, -5])
        candidates = [own,
                      ('k1', [[1, 0, 0], [9, 0, 0]], [9, 0, 0]),
                      ('k2', [[0, 0, 0], [0, 0, -5]], [0, 0, -5]),      # same route, other instruction
                      ('k4', [[2, 0, 0], [1, 0, -6]], [1, 0, -6]),      # goal 1.4 m away
                      ('k5', [[3, 0, 0], [3, 0, 8]], [3, 0, 8])]
        self.assertEqual(mp.select_donor(*own, candidates)[0], 'k5')
        self.assertEqual(mp.select_donor(*own, list(reversed(candidates)))[0], 'k5')
        self.assertEqual(mp.select_donor(*own, candidates[:4])[0], 'k1')  # wraps around
        self.assertIsNone(mp.select_donor(*own, [own, candidates[2], candidates[3]]))

    def test_session_record_marks_injection(self):
        self.assertEqual(mp.session_record(32, 'none'), {'step': 32, 'mode': 'none', 'injected': False,
                                                          'frame_steps': None})
        record = mp.session_record(64, 'oracle', [0, 8], anchor_steps=[8])
        self.assertEqual(record['frame_steps'], [0, 8])
        self.assertEqual(record['anchor_steps'], [8])


class RunIdentity(unittest.TestCase):
    """The memory mode is part of the immutable run fingerprint and summary."""
    def test_memory_mode_changes_fingerprint_and_blocks_cross_mode_resume(self):
        import contextlib
        import io
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import eval_support
        from summarize_results import summarize

        def command_output(command, **kwargs):
            if command[:2] == ['git', 'ls-files']:
                return 'eval.py\n'
            if command[:2] == ['git', 'rev-parse']:
                return 'test-commit\n'
            return 'test-package==1.0\n'

        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            for folder in ('src/StreamVLN', 'configs', 'weights/model', 'data/datasets/r2r/val_unseen'):
                (fixture / folder).mkdir(parents=True)
            (fixture / 'src/StreamVLN/eval.py').write_text('source')
            (fixture / 'configs/vln_r2r.yaml').write_text('config')
            (fixture / 'weights/model/config.json').write_text('{}')
            (fixture / 'data/datasets/r2r/val_unseen/val_unseen.json.gz').write_bytes(b'annotation')
            manifest = fixture / 'manifest.json'
            manifest.write_text(json.dumps({'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
                                            'episodes': [{'scene_id': 'mp3d/a/a.glb', 'episode_id': '1'}]}))
            signatures = {}
            with patch('eval_support.subprocess.check_output', side_effect=command_output), \
                    contextlib.redirect_stdout(io.StringIO()):
                for mode in ('uniform', 'none'):
                    args = SimpleNamespace(project_root=str(fixture), run_dir=str(fixture / f'run_{mode}'),
                                           manifest=str(manifest), model=str(fixture / 'weights/model'),
                                           config=str(fixture / 'configs/vln_r2r.yaml'), seed=20260915,
                                           save_video=False, gpus='0,1', sim_gpu_ids='0,1', resume=False,
                                           memory_mode=mode)
                    self.assertEqual(eval_support.prepare_run(args), 0)
                    metadata = json.loads((fixture / f'run_{mode}/run_metadata.json').read_text())
                    self.assertEqual(metadata['identity']['parameters']['memory_mode'], mode)
                    self.assertIn('memory_probe_sha256', metadata['identity'])
                    signatures[mode] = metadata['config_fingerprint']
                self.assertNotEqual(signatures['uniform'], signatures['none'])
                args.resume, args.memory_mode = True, 'oracle'
                with self.assertRaisesRegex(ValueError, 'Resume rejected'):
                    eval_support.prepare_run(args)
            summary = summarize(fixture / 'run_none')
            self.assertEqual(summary['memory_probe']['mode'], 'none')
            self.assertTrue(summary['memory_probe']['diagnostic_intervention'])
            self.assertIn('not comparable', summary['author_reference']['comparison'])


@unittest.skipUnless(all(__import__('importlib').util.find_spec(m) for m in ('numpy', 'PIL')),
                     'numpy and Pillow are optional for the display strip')
class DisplayStrip(unittest.TestCase):
    def test_strip_size_is_constant_for_any_memory_content(self):
        import numpy as np
        thumb = np.zeros((96, 128, 3), np.uint8)
        empty = mp.render_memory_strip(640, [], [], 'no memory yet')
        full = mp.render_memory_strip(640, [thumb] * 8, [f's{i}' for i in range(8)], 'memory')
        self.assertEqual(empty.shape, full.shape)
        self.assertEqual(full.shape[1], 640)
        self.assertEqual(mp.thumbnail(np.zeros((480, 640, 3), np.uint8)).shape, (96, 128, 3))


if __name__ == '__main__':
    unittest.main()
