import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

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
