"""Asset changes must remain visible even when configuration paths do not change."""
import shutil
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vln_robot.backends.grid import GridBackend
from vln_robot.backends.habitat import HabitatBackend, _distributed_navmesh_simulator
from vln_robot.contracts import Action, Episode
from vln_robot.provenance import file_identity, model_directory_identity


class AssetProvenanceTests(unittest.TestCase):
    def test_nested_indexed_weight_changes_are_tracked(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            (root / 'shards').mkdir()
            weights = root / 'shards' / 'part.safetensors'
            weights.write_bytes(b'weights A')
            index = root / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': {'tensor': 'shards/part.safetensors'}}))
            first = model_directory_identity(root)
            weights.write_bytes(b'weights B')
            second = model_directory_identity(root)
            self.assertIn('shards/part.safetensors', first['files'])
            self.assertNotEqual(first['content_sha256'], second['content_sha256'])
            index.write_text(json.dumps({'weight_map': {'tensor': '../outside.bin'}}))
            with self.assertRaisesRegex(ValueError, 'inside its model directory'):
                model_directory_identity(root)

    def test_same_path_replacement_changes_content_identity(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            weights = root / 'model.safetensors'
            weights.write_bytes(b'weights A')
            first = model_directory_identity(root)
            weights.write_bytes(b'weights B')
            second = model_directory_identity(root)
            self.assertNotEqual(first['content_sha256'], second['content_sha256'])
            self.assertEqual(first['root'], second['root'])

    def test_relocation_and_cache_metadata_do_not_change_identity(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location) / 'a'
            root.mkdir()
            (root / 'config.json').write_text('{"vision": "external"}')
            (root / 'tokenizer.model').write_bytes(b'vocab')
            other = Path(location) / 'b'
            shutil.copytree(root, other)
            (other / '.cache').mkdir()
            (other / '.cache' / 'metadata.json').write_text('{}')
            a, b = model_directory_identity(root), model_directory_identity(other)
            self.assertEqual(a['content_sha256'], b['content_sha256'])
            self.assertNotEqual(a['root'], b['root'])
            self.assertIn('external dependencies', a['scope'])

    def test_symlink_identity_tracks_target_bytes(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            blob = root / 'blob'
            blob.write_bytes(b'first')
            link = root / 'model.bin'
            link.symlink_to(blob)
            first = file_identity(link)
            blob.write_bytes(b'second')
            self.assertNotEqual(first['sha256'], file_identity(link)['sha256'])
            self.assertEqual(first['path'], str(blob))


class BackendEndNotificationTests(unittest.TestCase):
    def test_navmesh_rebuild_is_rejected_during_simulator_construction(self):
        class Simulator:
            def __init__(self, config):
                self.recompute_navmesh()

            def recompute_navmesh(self):
                raise AssertionError('Original fallback must never execute')

        with self.assertRaisesRegex(RuntimeError, 'automatic recomputation is disabled'):
            _distributed_navmesh_simulator(SimpleNamespace(Simulator=Simulator), None)

    def test_grid_end_tolerates_reset_failure(self):
        backend = GridBackend()
        backend.reset(Episode('previous', 'grid', 'Move'), 1)
        backend.step(Action.FORWARD)
        with self.assertRaises(ValueError):
            backend.reset(Episode('bad', 'grid', 'Move', start_position=[0, 0]), 1)
        backend.end_episode('technical_error')
        self.assertEqual(backend.metrics(), {})
        backend.close()

    def test_grid_runner_limit_ends_actions_but_preserves_metrics(self):
        backend = GridBackend()
        backend.reset(Episode('one', 'grid', 'Move forward'), 1)
        backend.step(Action.FORWARD)
        backend.end_episode('max_steps')
        self.assertEqual(backend.metrics()['path_length'], 1)
        self.assertEqual(backend.metrics()['termination_reason'], 'max_steps')
        self.assertFalse(backend.metrics()['success'])
        with self.assertRaises(RuntimeError):
            backend.step(Action.FORWARD)
        backend.reset(Episode('two', 'grid', 'Stop'), 1)
        self.assertEqual(backend.step(Action.STOP).observation.step, 1)
        backend.close()

    def test_habitat_preserves_backend_reason_and_records_runner_reason(self):
        backend = HabitatBackend.__new__(HabitatBackend)
        backend._telemetry = {'termination_reason': 'max_episode_steps'}
        backend.end_episode('backend_truncated')
        self.assertEqual(backend.metrics()['termination_reason'], 'max_episode_steps')
        self.assertEqual(backend.metrics()['runner_termination_reason'], 'backend_truncated')
        self.assertTrue(backend._done)
        backend._telemetry = {'termination_reason': None}
        backend.end_episode('interrupted')
        self.assertEqual(backend.metrics()['termination_reason'], 'interrupted')


if __name__ == '__main__':
    unittest.main()
