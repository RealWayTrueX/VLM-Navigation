import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/check_publication.py'
spec = importlib.util.spec_from_file_location('publication', SCRIPT)
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)


class PublicationChecks(unittest.TestCase):
    def test_credentials_and_machine_details_are_rejected(self):
        secret = ('gh' + 'p_' + 'a' * 30).encode()
        self.assertIn('provider_token', publication.inspect_blob('src/example.py', secret))
        personal = ('/' + 'home' + '/' + 'researcher' + '/private').encode()
        self.assertIn('machine_home_path', publication.inspect_blob('doc/note.md', personal))
        address = (str(100) + '.' + str(72) + '.' + str(1) + '.' + str(2)).encode()
        self.assertIn('nonpublic_network_address', publication.inspect_blob('README.md', address))

    def test_forced_additions_and_external_links_are_rejected(self):
        self.assertIn('private_or_runtime_file', publication.inspect_blob('doc/internal/team.md', b'private'))
        self.assertIn('private_or_runtime_file', publication.inspect_blob('doc/private/access.py', b'private'))
        self.assertIn('symlink_or_embedded_repository', publication.inspect_blob('src/link', b'', '120000'))
        self.assertIn('file_over_1_MiB', publication.inspect_blob('doc/huge.md', b'x' * (publication.MAX_BYTES + 1)))
        for suffix in ('local.json', 'local.yaml', 'local.yml'):
            self.assertIn('private_or_runtime_file', publication.inspect_blob('configs/examples/server' + suffix, b'{}'))

    def test_standard_json_credentials_are_rejected(self):
        for key in ('pass' + 'word', 'api' + '_key', 'client' + '_secret'):
            payload = json.dumps({key: 'synthetic' + '_value_12345'}).encode()
            self.assertIn('assigned_secret', publication.inspect_blob('configs/examples/service.json', payload))

    def test_index_contents_are_scanned_instead_of_clean_worktree(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(['git', 'init', '-q', folder], check=True)
            secret = ('hf' + '_' + 'x' * 30).encode()
            (root / 'README.md').write_bytes(secret)
            subprocess.run(['git', '-C', folder, 'add', 'README.md'], check=True)
            (root / 'README.md').write_text('clean on disk')
            indexed = list(publication.candidates(root, 'staged'))
            self.assertEqual(indexed[0][2], secret)
            self.assertIn('provider_token', publication.inspect_blob(*[indexed[0][0], indexed[0][2], indexed[0][1]]))

    def test_clean_source_is_allowed(self):
        self.assertEqual(publication.inspect_blob('src/vln_robot/example.py', b'print("hello")\n'), [])

    def test_video_exception_requires_reviewed_path_bytes_and_mode(self):
        name = 'doc/demos/reviewed.mp4'
        video = b'\x00\x00\x00\x20ftypisom' + b'x' * publication.MAX_BYTES
        entries = {name: (len(video), hashlib.sha256(video).hexdigest())}
        with patch.dict(publication.REVIEWED_VIDEOS, entries, clear=True):
            self.assertEqual(publication.inspect_blob(name, video), [])
            for bad in (video[:-1] + b'y', video[:-1], video + b'x'):
                self.assertIn('reviewed_video_content_mismatch', publication.inspect_blob(name, bad))
            for mode in ('120000', '160000', '100755'):
                self.assertIn('reviewed_video_requires_regular_file', publication.inspect_blob(name, video, mode))
            self.assertIn('private_or_runtime_file', publication.inspect_blob('doc/demos/unreviewed.mp4', video))
            self.assertIn('private_or_runtime_file', publication.inspect_blob('doc/internal/reviewed.mp4', video))

    def test_a_file_reviewed_in_several_versions_accepts_each_and_nothing_else(self):
        name = 'doc/presentation/talk.pptx'
        first = b'PK\x03\x04' + b'a' * publication.MAX_BYTES
        second = b'PK\x03\x04' + b'b' * (publication.MAX_BYTES + 7)
        entries = {name: [(len(first), hashlib.sha256(first).hexdigest()), (len(second), hashlib.sha256(second).hexdigest())]}
        with patch.dict(publication.REVIEWED_VIDEOS, entries, clear=True):
            self.assertEqual(publication.inspect_blob(name, first), [])
            self.assertEqual(publication.inspect_blob(name, second), [])
            self.assertIn('reviewed_video_content_mismatch', publication.inspect_blob(name, second[:-1] + b'c'))
            self.assertEqual(publication.read_limit(name), len(second))

    def test_reviewed_video_candidates_check_full_bytes_in_each_scope(self):
        name = 'doc/demos/reviewed.mp4'
        video = b'\x00\x00\x00\x20ftypisom' + b'x' * publication.MAX_BYTES
        altered = video[:-1] + b'y'
        entries = {name: (len(video), hashlib.sha256(video).hexdigest())}
        with tempfile.TemporaryDirectory() as folder, patch.dict(publication.REVIEWED_VIDEOS, entries, clear=True):
            root = Path(folder)
            target = root / name
            target.parent.mkdir(parents=True)
            subprocess.run(['git', 'init', '-q', folder], check=True)
            target.write_bytes(altered)
            subprocess.run(['git', '-C', folder, 'add', name], check=True)
            subprocess.run(['git', '-C', folder, '-c', 'user.name=Test',
                            '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
            target.write_bytes(video)
            for scope in ('worktree', 'staged', 'history'):
                candidates = list(publication.candidates(root, scope))
                self.assertEqual(len(candidates), 1)
                candidate, mode, data = candidates[0]
                expected = video if scope == 'worktree' else altered
                self.assertEqual(data, expected)
                issues = publication.inspect_blob(candidate, data, mode)
                if scope == 'worktree':
                    self.assertEqual(issues, [])
                else:
                    self.assertIn('reviewed_video_content_mismatch', issues)
            # An oversized replacement must remain bounded and be rejected.
            target.write_bytes(video + b'z' * 100)
            subprocess.run(['git', '-C', folder, 'add', name], check=True)
            for scope in ('worktree', 'staged'):
                candidate, mode, data = next(publication.candidates(root, scope))
                self.assertEqual(len(data), len(video) + 1)
                self.assertIn('reviewed_video_content_mismatch', publication.inspect_blob(candidate, data, mode))

    def test_removed_credentials_are_still_found_in_reachable_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(['git', 'init', '-q', folder], check=True)
            def commit():
                subprocess.run(['git', '-C', folder, 'add', 'README.md'], check=True)
                subprocess.run(['git', '-C', folder, '-c', 'user.name=Test',
                                '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
            (root / 'README.md').write_text('hf' + '_' + 'x' * 30)
            commit()
            (root / 'README.md').write_text('now clean')
            commit()
            history = list(publication.candidates(root, 'history'))
            self.assertEqual(len(history), 2)
            self.assertTrue(any('provider_token' in publication.inspect_blob(name, data, mode)
                                for name, mode, data in history))

    def test_reviewed_video_on_another_branch_is_checked_without_narrowing_history(self):
        name = 'doc/demos/reviewed.mp4'
        video = b'\x00\x00\x00\x20ftypisom' + b'x' * publication.MAX_BYTES
        entries = {name: (len(video), hashlib.sha256(video).hexdigest())}
        with tempfile.TemporaryDirectory() as folder, patch.dict(publication.REVIEWED_VIDEOS, entries, clear=True):
            root = Path(folder)
            def git(*args):
                return subprocess.run(['git', '-C', folder, *args], check=True, capture_output=True)
            def commit():
                git('add', '.')
                git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture')
            git('init', '-q', '-b', 'main')
            (root / 'README.md').write_text('clean')
            commit()
            git('checkout', '-qb', 'other-topic')
            target = root / name
            target.parent.mkdir(parents=True)
            target.write_bytes(video)
            commit()
            git('checkout', '-q', 'main')
            self.assertFalse(target.exists())
            history = list(publication.candidates(root, 'history'))
            self.assertTrue(any(path == name for path, _mode, _data in history))
            self.assertTrue(all(not publication.inspect_blob(path, data, mode)
                                for path, mode, data in history))
            git('checkout', '-q', 'other-topic')
            target.write_bytes(video[:-1] + b'y')
            commit()
            git('checkout', '-q', 'main')
            history = list(publication.candidates(root, 'history'))
            self.assertTrue(any('reviewed_video_content_mismatch' in publication.inspect_blob(path, data, mode)
                                for path, mode, data in history))
