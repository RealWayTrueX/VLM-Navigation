"""Evaluation-patch upgrades never reset unknown edits in an upstream checkout."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bootstrap_legacy import sync_patch  # noqa: E402


def run(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


class PatchUpgrade(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='patch_upgrade_')
        self.root = Path(self.temporary.name)
        self.repo = self.root / 'upstream'
        self.repo.mkdir()
        run(self.repo, 'init', '-q')
        run(self.repo, 'config', 'user.email', 'test@example.invalid')
        run(self.repo, 'config', 'user.name', 'test')
        self.source = self.repo / 'eval.py'
        self.pristine = ''.join(f'line {i}\n' for i in range(40))
        self.source.write_text(self.pristine)
        (self.repo / 'other.py').write_text('untouched\n')
        run(self.repo, 'add', '.')
        run(self.repo, 'commit', '-q', '-m', 'pristine')
        self.v1 = self.make_patch('v1', {3: 'line 3 patched v1\n'})
        self.v2 = self.make_patch('v2', {3: 'line 3 patched v2\n', 30: 'line 30 memory probe\n'})

    def tearDown(self):
        self.temporary.cleanup()

    def make_patch(self, name, changes):
        lines = self.pristine.splitlines(keepends=True)
        for index, text in changes.items():
            lines[index] = text
        self.source.write_text(''.join(lines))
        patch = self.root / f'{name}.patch'
        patch.write_text(run(self.repo, 'diff'))
        run(self.repo, 'checkout', '--', 'eval.py')
        return patch

    def test_fresh_checkout_gets_current_patch_and_is_then_current(self):
        self.assertEqual(sync_patch(self.repo, self.v2, [self.v1]), 'applied')
        self.assertIn('memory probe', self.source.read_text())
        self.assertEqual(sync_patch(self.repo, self.v2, [self.v1], check_only=True), 'current')

    def test_older_patch_requires_explicit_upgrade_and_keeps_other_edits(self):
        run(self.repo, 'apply', str(self.v1))
        (self.repo / 'other.py').write_text('local edit kept\n')
        with self.assertRaisesRegex(RuntimeError, '--upgrade-patch'):
            sync_patch(self.repo, self.v2, [self.v1])
        with self.assertRaisesRegex(RuntimeError, '--upgrade-patch'):
            sync_patch(self.repo, self.v2, [self.v1], check_only=True, upgrade=True)
        self.assertIn('v1', self.source.read_text())
        self.assertEqual(sync_patch(self.repo, self.v2, [self.v1], upgrade=True), 'upgraded')
        self.assertIn('patched v2', self.source.read_text())
        self.assertNotIn('patched v1', self.source.read_text())
        self.assertEqual((self.repo / 'other.py').read_text(), 'local edit kept\n')

    def test_unknown_edits_are_refused_without_modification(self):
        edited = self.pristine.replace('line 3\n', 'line 3 local experiment\n')
        self.source.write_text(edited)
        with self.assertRaises(subprocess.CalledProcessError):
            sync_patch(self.repo, self.v2, [self.v1], upgrade=True)
        self.assertEqual(self.source.read_text(), edited)

    def test_failed_upgrade_restores_the_older_patch(self):
        run(self.repo, 'apply', str(self.v1))
        # A local edit inside the v2-only hunk blocks the new patch after reversal.
        text = self.source.read_text().replace('line 30\n', 'line 30 local\n')
        self.source.write_text(text)
        with self.assertRaisesRegex(RuntimeError, 'older patch restored'):
            sync_patch(self.repo, self.v2, [self.v1], upgrade=True)
        self.assertEqual(self.source.read_text(), text)


if __name__ == '__main__':
    unittest.main()
