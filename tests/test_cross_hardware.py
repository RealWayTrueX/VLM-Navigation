"""Cross-hardware pairing on fabricated records; not navigation results."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from analyze_cross_hardware import analyze, main  # noqa: E402
from test_memory_probe_analysis import BASE, BASE_CATS, make_run  # noqa: E402


def reference(failures):
    rows = [{'scene_id': f'scene{index % 2}', 'episode_id': str(index), 'category': category,
             'termination': 'limit' if category.startswith('limit') else 'stop',
             'first_goal_entry_step': 5 if 'after_entering' in category else None,
             'final_distance_m': distance, 'steps': steps}
            for index, category, distance, steps in failures]
    return {'run': 'baseline_4090', 'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
            'counts': {'total': 4, 'failure': len(rows)}, 'metrics': {'spl': 0.4}, 'failures': rows}


class CrossHardware(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = make_run(self.root, 'h200_uniform', 'uniform', list(zip(BASE, BASE_CATS)))

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, failures):
        path = self.root / f'reference_{len(failures)}.json'
        path.write_text(json.dumps(reference(failures)))
        return path

    def test_identical_outcomes_are_equivalent(self):
        path = self.write([(2, 'stop_after_entering', 3.5, 40), (3, 'limit_never_entered', 9.0, 500)])
        summary = analyze(self.run, path, resamples=200)['summary']
        self.assertEqual(summary['delta_sr']['delta'], 0)
        self.assertTrue(summary['equivalent_within_margin'])
        self.assertEqual(summary['both_failed'], {'episodes': 2, 'same_steps_and_final_distance': 2})
        self.assertEqual(summary['endpoints']['run']['timeout_rate'], 0.25)
        self.assertEqual(summary['endpoints']['reference_4090']['sr_among_stoppers'], 2 / 3)

    def test_flip_is_counted_and_breaks_equivalence(self):
        path = self.write([(1, 'stop_never_entered_far', 8.0, 40), (2, 'stop_after_entering', 3.5, 40),
                           (3, 'limit_never_entered', 9.0, 500)])
        summary = analyze(self.run, path, resamples=200)['summary']
        self.assertEqual(summary['flips'], {'gained': 1, 'lost': 0})
        self.assertAlmostEqual(summary['delta_sr']['delta'], 0.25)
        self.assertFalse(summary['equivalent_within_margin'])
        self.assertEqual(summary['category_transitions']['stop_never_entered_far -> success'], 1)

    def test_missing_reference_episode_and_overwrite_are_refused(self):
        path = self.write([(2, 'stop_after_entering', 3.5, 40)])
        data = json.loads(path.read_text())
        data['failures'][0]['episode_id'] = '99'
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'missing from the run'):
            analyze(self.run, path, resamples=10)
        output = self.root / 'report.json'
        output.write_text('{}')
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            main(['--run', str(self.run), '--reference', str(path), '--output', str(output)])


if __name__ == '__main__':
    unittest.main()
