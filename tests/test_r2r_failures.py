"""Failure observations preserve score boundaries, step indices and provenance."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_r2r_failures import (aggregate, classify_failure, episode_observations,
    revisit_events, stationary_segments, turn_segments, verify_merged_rows, verify_summary)


class FailureAnalysisTests(unittest.TestCase):
    def test_strict_goal_and_near_miss_boundaries(self):
        self.assertEqual(classify_failure(False, 'stop', [5, 3]), 'stop_never_entered_near')
        self.assertEqual(classify_failure(False, 'stop', [5, 4]), 'stop_never_entered_far')
        self.assertEqual(classify_failure(False, 'stop', [2.999, 4]), 'stop_after_entering')
        self.assertEqual(classify_failure(False, 'max_episode_steps', [5, 2.999]), 'limit_after_entering')
        self.assertEqual(classify_failure(False, 'max_episode_steps', [5, 3]), 'limit_never_entered')
        self.assertEqual(classify_failure(True, 'stop', [5, 2]), 'success')
        with self.assertRaises(ValueError):
            classify_failure(False, 'unrecognized', [5, 3])

    def test_stationary_forward_attempts_allow_turns_but_movement_breaks(self):
        actions = [1, 2, 1, 1, 1, 0]
        segments = stationary_segments(actions, [.0, .0, .024, .025, .0, .0])
        self.assertEqual(segments, [dict(start_step=1, end_step=3, forward_attempts=2),
                                    dict(start_step=5, end_step=5, forward_attempts=1)])
        self.assertEqual(stationary_segments([2, 3, 0], [0, 0, 0]), [])

    def test_same_direction_turns_are_strictly_contiguous(self):
        turns = turn_segments([2, 2, 3, 3, 3, 1, 3])
        self.assertEqual([s['count'] for s in turns], [2, 3, 1])
        self.assertEqual(turns[1]['start_step'], 3)

    def test_revisit_requires_translation_and_action_gap(self):
        positions = [[x, 0, 0] for x in [0, 1, 2, 1, 0]]
        events = revisit_events(positions, [1, 1, 1, 1], radius=.1, min_gap=3, min_travel=2)
        self.assertEqual(events, [dict(step=4, prior_step=0, distance_m=0.0, travel_since_prior_m=4.0)])
        self.assertEqual(revisit_events([[0, 0, 0]] * 50, [0] * 49), [])
        self.assertEqual(revisit_events(positions, [1, 1, 1, 1], min_gap=20), [])
        self.assertEqual(revisit_events(positions, [1, 1, 1, 1], min_gap=3, min_travel=5), [])

    def test_turn_after_return_does_not_count_as_another_revisit(self):
        positions = [[x, 0, 0] for x in [0, 1, 2, 1, 0, 0]]
        events = revisit_events(positions, [1, 1, 1, 1, 0], radius=.1, min_gap=3, min_travel=2)
        self.assertEqual([event['step'] for event in events], [4])

    def make_row(self):
        return dict(episode_id='7', episode_key='key', scene_id='mp3d/example/example.glb',
                    actions=[1, 1, 0], trajectory=[{'position': [x, 0, 0]} for x in (0, .25, .5, .5)],
                    steps=3, termination_reason='stop', invalid_output_count=0,
                    metrics={'success': 0})

    def test_goal_entry_exit_and_best_step_are_observation_indices(self):
        row, detail = episode_observations(self.make_row(), [4, 2.8, 3.2, 3.2],
                                          [{'step': 0, 'parsed_actions': [1, 1, 0]}])
        self.assertEqual(row['first_goal_entry_step'], 1)
        self.assertEqual(row['first_goal_exit_step'], 2)
        self.assertEqual(row['best_step'], 1)
        self.assertEqual(row['steps_after_best'], 2)
        self.assertEqual(row['inside_goal_steps'], 1)
        self.assertEqual(row['category'], 'stop_after_entering')
        self.assertEqual(detail['goal_entry_steps'], [1])
        self.assertIn('goal_entered_then_left', row['flags'])
        self.assertNotIn('collision', row['flags'])

    def test_observation_arrays_cannot_silently_truncate(self):
        with self.assertRaises(ValueError):
            episode_observations(self.make_row(), [4, 2.8, 3.2], [{'step': 0, 'parsed_actions': [1, 1, 0]}])
        with self.assertRaises(ValueError):
            episode_observations(self.make_row(), [4, float('nan'), 3.2, 3.2], [{'step': 0, 'parsed_actions': [1, 1, 0]}])

    def test_failure_denominators_exclude_success_controls(self):
        row = self.make_row()
        bad, d1 = episode_observations(row, [4, 3.5, 3.2, 3.2], [{'step': 0, 'parsed_actions': [1, 1, 0]}])
        row.update(episode_id='8', episode_key='other', metrics={'success': 1})
        good, d2 = episode_observations(row, [4, 3, 2.8, 2.8], [{'step': 0, 'parsed_actions': [1, 1, 0]}])
        report = aggregate([bad, good], [d1, d2])
        self.assertEqual(report['counts']['failure'], 1)
        self.assertEqual(sum(c['count'] for c in report['primary_categories']), 1)
        self.assertEqual(report['failures'], [bad])
        for item in report['secondary_indicators']:
            self.assertEqual(item['failure']['denominator'], 1)
            self.assertEqual(item['success']['denominator'], 1)
            self.assertEqual(item['all']['denominator'], 2)

    def test_merged_export_cannot_hide_duplicates_or_changes(self):
        row = self.make_row()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            export = path / 'episodes.jsonl'
            export.write_text(json.dumps(row) + '\n')
            verify_merged_rows(path, [row])
            export.write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaises(ValueError):
                verify_merged_rows(path, [row])
            changed = copy.deepcopy(row)
            changed['actions'][0] = 2
            export.write_text(json.dumps(changed) + '\n')
            with self.assertRaises(ValueError):
                verify_merged_rows(path, [row])

    def test_summary_metrics_must_match_verified_records(self):
        metadata = dict(run_id='run', config_fingerprint='fingerprint')
        rows = [{'metrics': dict(success=1, spl=.5, oracle_success=1, distance_to_goal=2)}]
        summary = dict(metadata, completed=1, unique_count=1, technical_error=0, missing=0, incomplete=0,
                       full_val_unseen_complete=True, metrics=dict(sr=1, spl=.5, oracle_success=1, distance_to_goal=2))
        verify_summary(summary, rows, metadata)
        summary['metrics']['sr'] = .99
        with self.assertRaises(ValueError):
            verify_summary(summary, rows, metadata)


if __name__ == '__main__':
    unittest.main()
