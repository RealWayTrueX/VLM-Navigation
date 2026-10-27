"""Run-reproduction check on fabricated records; not navigation results."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from compare_runs import compare, first_divergence, main  # noqa: E402
from test_memory_probe_analysis import BASE, BASE_CATS, make_run  # noqa: E402


class CompareRuns(unittest.TestCase):
    def test_first_divergence_covers_length_changes(self):
        self.assertIsNone(first_divergence([1, 2, 0], [1, 2, 0]))
        self.assertEqual(first_divergence([1, 2, 0], [1, 3, 0]), 1)
        self.assertEqual(first_divergence([1, 2], [1, 2, 0]), 2)

    def test_identical_runs_pass_and_any_action_change_fails(self):
        with tempfile.TemporaryDirectory() as root:
            reference = make_run(root, 'one_proc', 'uniform', list(zip(BASE, BASE_CATS)))
            same = make_run(root, 'two_procs', 'uniform', list(zip(BASE, BASE_CATS)))
            changed = list(BASE)
            changed[1] = changed[1][:5] + [3] + changed[1][6:]
            other = make_run(root, 'changed', 'uniform', list(zip(changed, BASE_CATS)))
            report = compare(reference, [same, other])
            self.assertFalse(report['all_identical'])
            self.assertEqual(report['runs'][0]['identical_episodes'], 4)
            self.assertEqual(report['runs'][1]['differing'][0]['fields'], ['actions'])
            self.assertEqual(report['runs'][1]['differing'][0]['first_action_divergence'], 5)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(reference), str(same)]), 0)
                self.assertEqual(main([str(reference), str(other)]), 1)

    def test_incomplete_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            reference = make_run(root, 'full', 'uniform', list(zip(BASE, BASE_CATS)))
            partial = make_run(root, 'partial', 'uniform', list(zip(BASE[:3], BASE_CATS[:3])))
            with self.assertRaisesRegex(ValueError, 'Complete unique coverage'):
                compare(reference, [partial])


if __name__ == '__main__':
    unittest.main()
