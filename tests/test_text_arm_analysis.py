"""Text-arm pairing on fabricated records and traces; not navigation results."""
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from analyze_text_arm import analyze, decision_steps, phase  # noqa: E402
from eval_support import append_jsonl, atomic_json, episode_key, fingerprint, sha256_file, stable_seed  # noqa: E402
from test_memory_probe_analysis import BASE, BASE_CATS, EPISODES, metrics  # noqa: E402


def make_run(root, name, arm, episodes, injected=()):
    """Like the G1 fixture, plus the prompt arm and a generation trace (a call every 4 actions)."""
    run = Path(root) / name
    run.mkdir()
    atomic_json(run / 'manifest.json', {'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen', 'episodes': EPISODES})
    identity = {'manifest_sha256': sha256_file(run / 'manifest.json'), 'annotation_sha256': 'annotation',
                'config_sha256': 'config', 'model': [], 'model_integrity': None,
                'parameters': {'num_frames': 32, 'num_history': 8, 'num_future_steps': 4, 'model_max_length': 4096,
                               'seed': 20260915, 'memory_mode': 'uniform', 'prompt_arm': arm}}
    signature = fingerprint(identity)
    atomic_json(run / 'run_metadata.json', {'run_id': name, 'config_fingerprint': signature, 'identity': identity})
    for index, (actions, category) in enumerate(episodes):
        key = episode_key(EPISODES[index])
        termination = 'max_episode_steps' if category.startswith('limit') else 'stop'
        append_jsonl(run / 'rank_0.jsonl', dict(
            EPISODES[index], episode_key=key, instruction_id=None, dataset='R2R_VLNCE_v1-3', split='val_unseen',
            run_id=name, config_fingerprint=signature, status='completed', termination_reason=termination,
            metrics=metrics(category), steps=len(actions), actions=actions,
            trajectory=[{'position': [0, 0, 0]}] * (len(actions) + 1), seed=stable_seed(20260915, key),
            episode_instruction='private instruction text', memory_probe={'mode': 'uniform', 'sessions': []},
            prompt_arm={'arm': arm, 'injected_calls': list(injected)}))
        for step in range(0, len(actions), 4):
            append_jsonl(run / 'trace_rank_0.jsonl', {'status': 'generation', 'episode_key': key, 'step': step})
    (run / 'exitcode').write_text('0\n')
    (run / 'launcher_exitcode').write_text('0\n')
    return run


class TextArmAnalysis(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = self.temporary.name
        self.baseline = make_run(self.root, 'uniform', 'none', list(zip(BASE, BASE_CATS)))

    def tearDown(self):
        self.temporary.cleanup()

    def test_gain_sources_are_split_by_injection(self):
        arm = list(BASE)
        arm[1] = BASE[1][:10] + [3] * 29 + [0]          # loses a success after call 2 (step 4)
        arm[3] = [1] * 60 + [3] * 9 + [0]               # gains one after call 13 (step 48)
        cats = ['success', 'stop_never_entered_far', 'stop_after_entering', 'success']
        run = make_run(self.root, 'reminder', 'reins_reminder_v1', list(zip(arm, cats)), injected=(2, 13))
        summary = analyze(self.baseline, run, resamples=200)['summary']
        self.assertEqual(summary['flips'], {'gained': 1, 'lost': 1})
        self.assertEqual(summary['flips_by_phase'], {'gained': {'from_call_13': 1}, 'lost': {'from_call_2': 1}})
        self.assertEqual(summary['determinism']['prefix_mismatches'], 0)
        self.assertEqual(summary['divergence_phase']['identical'], 2)
        self.assertEqual(summary['injected_calls'], {'[2, 13]': 4})

    def test_divergence_before_call_two_is_a_determinism_failure(self):
        arm = list(BASE)
        arm[0] = BASE[0][:2] + [2] + BASE[0][3:]
        run = make_run(self.root, 'early', 'reins_reminder_v1', list(zip(arm, BASE_CATS)))
        summary = analyze(self.baseline, run, resamples=50)['summary']
        self.assertEqual(summary['determinism']['prefix_mismatches'], 1)
        self.assertEqual(summary['divergence_phase']['before_first_injection'], 1)

    def test_wrong_sides_are_refused(self):
        same = make_run(self.root, 'also_uniform', 'none', list(zip(BASE, BASE_CATS)))
        with self.assertRaisesRegex(ValueError, 'injects no text'):
            analyze(self.baseline, same, resamples=10)
        arm = make_run(self.root, 'arm', 'reins_reminder_v1', list(zip(BASE, BASE_CATS)))
        with self.assertRaisesRegex(ValueError, 'upstream prompt'):
            analyze(arm, arm, resamples=10)

    def test_trace_keeps_the_last_attempt_and_phase_boundaries(self):
        key = episode_key(EPISODES[0])
        trace = Path(self.root) / 'retry'
        trace.mkdir()
        for step in (0, 4, 0, 4, 8):  # an interrupted attempt, then the completed one
            append_jsonl(trace / 'trace_rank_1.jsonl', {'status': 'generation', 'episode_key': key, 'step': step})
        self.assertEqual(decision_steps(trace)[key], [0, 4, 8])
        steps = list(range(0, 100, 4))
        self.assertEqual(phase(None, steps, (2, 13)), 'identical')
        self.assertEqual(phase(3, steps, (2, 13)), 'before_first_injection')
        self.assertEqual(phase(47, steps, (2, 13)), 'from_call_2')
        self.assertEqual(phase(48, steps, (2, 13)), 'from_call_13')


if __name__ == '__main__':
    unittest.main()
