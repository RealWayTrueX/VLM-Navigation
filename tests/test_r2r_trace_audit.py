"""The audit must accept valid recovery without hiding ambiguous provenance."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_r2r_trace import check_trace_attempts, episode_key


class TraceAuditTests(unittest.TestCase):
    def setUp(self):
        identity = dict(run_id='test', config_fingerprint='fixed', seed=7, rank=0,
                        episode_id='1', scene_id='mp3d/example/example.glb', instruction_id=None)
        identity['episode_key'] = episode_key(identity)
        pose = {'position': [0, 0, 0], 'rotation_wxyz': [1, 0, 0, 0]}
        self.row = dict(identity, actions=[1, 0], trajectory=[pose, pose, pose], steps=2,
                        inference_calls=1, invalid_output_count=0, termination_reason='stop')
        self.attempt = [dict(identity, status='generation', step=0, raw_text='↑STOP',
                             parsed_actions=[1, 0], invalid_output=False, inference_seconds=1),
                        dict(identity, status='action', step=1, action=1, agent_state=pose),
                        dict(identity, status='action', step=2, action=0, agent_state=pose)]

    def test_valid_recovery_keeps_failed_attempt(self):
        check = check_trace_attempts(self.row, self.attempt[:2] + self.attempt)
        self.assertTrue(check['passed'])
        self.assertEqual(check['matching_attempt_indices'], [1])
        self.assertEqual(check['historical_nonmatching_attempt_count'], 1)

    def test_equivalent_duplicate_ignores_timing_only(self):
        duplicate = copy.deepcopy(self.attempt)
        duplicate[0]['inference_seconds'] = 2
        check = check_trace_attempts(self.row, self.attempt + duplicate)
        self.assertTrue(check['passed'])
        self.assertEqual(check['equivalent_duplicate_matches'], 1)

    def test_same_actions_different_generated_content_are_ambiguous(self):
        duplicate = copy.deepcopy(self.attempt)
        duplicate[0]['raw_text'] = 'I will go ↑STOP'
        check = check_trace_attempts(self.row, self.attempt + duplicate)
        self.assertFalse(check['passed'])
        self.assertTrue(check['ambiguous'])

    def test_missing_initial_generation_is_not_discarded(self):
        check = check_trace_attempts(self.row, self.attempt[1:] + self.attempt)
        self.assertFalse(check['passed'])
        self.assertTrue(check['missing_initial_generation_boundary'])

    def test_trimming_output_queue_cannot_pass(self):
        changed = copy.deepcopy(self.attempt)
        changed[0].update(raw_text='↑↑STOP', parsed_actions=[1, 1, 0])
        self.assertFalse(check_trace_attempts(self.row, changed)['passed'])

    def test_identity_fields_cannot_disagree_with_stored_key(self):
        changed = copy.deepcopy(self.attempt)
        changed[1]['episode_id'] = '2'
        self.assertFalse(check_trace_attempts(self.row, changed)['passed'])

    def test_prior_incomplete_attempt_cannot_have_foreign_fingerprint(self):
        prior = copy.deepcopy(self.attempt[:2])
        prior[0]['config_fingerprint'] = 'foreign'
        check = check_trace_attempts(self.row, prior + self.attempt)
        self.assertFalse(check['passed'])
        self.assertTrue(check['identity_mismatch_in_any_attempt'])

    def test_incomplete_attempt_after_completed_trace_is_ambiguous(self):
        check = check_trace_attempts(self.row, self.attempt + self.attempt[:2])
        self.assertFalse(check['passed'])
        self.assertTrue(check['ambiguous'])


if __name__ == '__main__':
    unittest.main()
