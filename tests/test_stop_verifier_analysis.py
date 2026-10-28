"""Stop-verifier analysis on fabricated runs; not navigation results."""
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from analyze_stop_verifier import analyze, select  # noqa: E402
from eval_support import append_jsonl, atomic_json, episode_key, fingerprint, sha256_file, stable_seed  # noqa: E402
from test_memory_probe_analysis import BASE, BASE_CATS, EPISODES, chunk, metrics  # noqa: E402

GATE = {'mode': 'jepa', 'variant': 'checklist', 'suppress_steps': 8, 'max_rejections': 2, 'tau': 0.95,
        'unresolved': 'reject'}


def event(step, distance, decision, reason='verifier'):
    return {'step': step, 'goal_distance_m': distance, 'decision': decision, 'reason': reason, 'stage': 1,
            'verifier_seconds': 1.5}


def summary(*events):
    events = list(events)
    decisions = [e['decision'] for e in events]
    return {'mode': GATE['mode'], 'conditions': ['by the sofa'], 'events': events,
            'proposed_stops': len(decisions) - decisions.count('masked'), 'rejected': decisions.count('reject'),
            'accepted': decisions.count('accept'), 'masked': decisions.count('masked')}


def make_run(root, name, episodes, gate=None):
    run = Path(root) / name
    run.mkdir()
    atomic_json(run / 'manifest.json', {'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen', 'episodes': EPISODES})
    parameters = {'num_frames': 32, 'num_history': 8, 'num_future_steps': 4, 'model_max_length': 4096,
                  'seed': 20260915, 'memory_mode': 'uniform', 'prompt_arm': 'none'}
    if gate:
        parameters['stop_gate'] = gate
    identity = {'manifest_sha256': sha256_file(run / 'manifest.json'), 'annotation_sha256': 'annotation',
                'config_sha256': 'config', 'model': [], 'model_integrity': None, 'parameters': parameters}
    signature = fingerprint(identity)
    atomic_json(run / 'run_metadata.json', {'run_id': name, 'config_fingerprint': signature, 'identity': identity})
    for index, (actions, category, gate_summary) in enumerate(episodes):
        ep = EPISODES[index]
        key = episode_key(ep)
        row = dict(ep, episode_key=key, instruction_id=None, dataset='R2R_VLNCE_v1-3', split='val_unseen',
                   run_id=name, config_fingerprint=signature, status='completed',
                   termination_reason='max_episode_steps' if category.startswith('limit') else 'stop',
                   metrics=metrics(category), steps=len(actions), actions=actions,
                   trajectory=[{'position': [0, 0, 0]}] * (len(actions) + 1), seed=stable_seed(20260915, key),
                   episode_instruction='private instruction text', elapsed_seconds=10.0, inference_seconds=2.0,
                   inference_calls=len(actions) // 4 + 1, peak_gpu_allocated_bytes=100, stop_gate=gate_summary)
        append_jsonl(run / f'rank_{index % 2}.jsonl', row)
    (run / 'exitcode').write_text('0\n')
    (run / 'launcher_exitcode').write_text('0\n')
    return run


def gate_episodes():
    """Episode 0 accepted near; 1 falsely rejected and lost; 2 corrected; 3 never stops."""
    return [(BASE[0], 'success', summary(event(19, 1.0, 'accept'))),
            (BASE[1][:39] + [2, 2, 1, 0], 'stop_never_entered_far', summary(
                event(39, 2.0, 'reject'), event(42, 6.0, 'accept'))),
            (BASE[2][:39] + [1] * 10 + [0], 'success', summary(event(39, 4.0, 'reject'), event(49, 1.0, 'accept'))),
            (BASE[3], 'limit_never_entered', summary())]


class StopVerifierAnalysis(unittest.TestCase):
    def runs(self, root, gate=GATE, episodes=None):
        baseline = make_run(root, 'baseline', [(a, c, None) for a, c in zip(BASE, BASE_CATS)])
        return baseline, make_run(root, f"gate_{gate['mode']}_{gate['tau']}_{gate['suppress_steps']}",
                                  episodes or gate_episodes(), gate)

    def test_pairs_score_each_decision_against_the_goal_radius(self):
        with tempfile.TemporaryDirectory() as root:
            baseline, gate = self.runs(root)
            report = analyze(baseline, gate, resamples=200)
        result = report['summary']
        self.assertEqual(result['flips'], {'gained': 1, 'lost': 1})
        self.assertEqual(result['determinism']['prefix_mismatches'], 0)
        self.assertEqual(result['episodes_with_rejection'], 2)
        scoring = result['scoring']
        self.assertEqual(scoring['verifier_decisions'],
                         {'accept_near': 2, 'accept_far': 1, 'reject_near': 1, 'reject_far': 1})
        self.assertEqual((scoring['corrected_episodes'], scoring['false_rejections']), (1, 1))
        self.assertEqual(result['gate']['proposed_stops'], 5)
        self.assertEqual(report['stop_gate'], GATE)

    def test_a_change_before_the_first_proposed_stop_is_a_determinism_failure(self):
        episodes = gate_episodes()
        actions, category, gate_summary = episodes[2]
        episodes[2] = ([3] + actions[1:], category, gate_summary)
        with tempfile.TemporaryDirectory() as root:
            baseline, gate = self.runs(root, episodes=episodes)
            self.assertEqual(analyze(baseline, gate, resamples=50)['summary']['determinism']['prefix_mismatches'], 1)

    def test_baseline_must_have_the_gate_off(self):
        with tempfile.TemporaryDirectory() as root:
            _, gate = self.runs(root)
            with self.assertRaisesRegex(ValueError, 'gate off'):
                analyze(gate, gate, resamples=10)

    def test_selection_maximises_the_mean_change_and_breaks_ties(self):
        def report(mode, tau, steps, delta, false_rejections=0, rejected=1):
            gate = dict(GATE, mode=mode, tau=tau, suppress_steps=steps)
            return {'stop_gate': gate, 'summary': {'delta_sr': {'delta': delta},
                                                   'scoring': {'false_rejections': false_rejections},
                                                   'gate': {'rejected': rejected}}}
        reports = [report('recent', 0.95, 4, 0.02), report('jepa', 0.95, 4, 0.01), report('jepa', 0.90, 4, 0.03),
                   report('recent', 0.95, 8, 0.03), report('jepa', 0.95, 8, 0.02, false_rejections=2),
                   report('jepa', 0.90, 8, 0.02, false_rejections=1)]
        chosen = select(reports)['chosen']
        self.assertEqual((chosen['suppress_steps'], chosen['tau']), (4, 0.90))  # mean 0.025 at both N; N=4 fewer
        self.assertAlmostEqual(chosen['score'], 0.025)
        self.assertEqual(chosen['false_rejections'], 0)


if __name__ == '__main__':
    unittest.main()
