"""STOP-confidence analysis on fabricated traces; not navigation results."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from analyze_decision_logprobs import action_probabilities, analyze_run, auroc  # noqa: E402
from eval_support import append_jsonl, episode_key  # noqa: E402
from test_memory_probe_analysis import BASE, BASE_CATS, EPISODES, make_run  # noqa: E402

STOP, FORWARD = 50669, 76286


def logprobs(p_stop, generated):
    """Fabricated decision log-probabilities with the given first-token STOP probability."""
    rest = (1 - p_stop) / 3
    first = {'STOP': math.log(p_stop), '↑': math.log(rest), '←': math.log(rest), '→': math.log(rest)}
    best = STOP if p_stop > rest else FORWARD
    return {'action_first_token': first, 'generated_token_ids': generated,
            'generated_token_logprobs': [math.log(p_stop) if token == STOP else math.log(rest) for token in generated],
            'first_top5': [[best, max(math.log(p_stop), math.log(rest))]]}


class DecisionLogprobs(unittest.TestCase):
    def test_auroc_counts_ties_as_half(self):
        self.assertEqual(auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(auroc([0.5], [0.5]), 0.5)
        self.assertIsNone(auroc([], [0.1]))

    def test_action_probabilities_are_renormalised(self):
        probabilities = action_probabilities(logprobs(0.4, [STOP]))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertAlmostEqual(probabilities['STOP'], 0.4)

    def test_run_report_separates_stops_and_checks_decoding(self):
        with tempfile.TemporaryDirectory() as root:
            run = make_run(root, 'uniform', 'uniform', list(zip(BASE, BASE_CATS)))
            # Episodes 0/1 succeed, 2 stops outside the radius, 3 hits the step limit.
            for index, actions in enumerate(BASE):
                key = episode_key(EPISODES[index])
                for step in range(0, len(actions), 4):
                    final = step + 4 >= len(actions) and BASE_CATS[index] != 'limit_never_entered'
                    p_stop = {0: 0.9, 1: 0.7, 2: 0.6}.get(index, 0.05) if final else 0.05
                    generated = [STOP] if final else [FORWARD] * 4
                    append_jsonl(Path(run) / 'trace_rank_0.jsonl', {
                        'status': 'generation', 'episode_key': key, 'step': step,
                        'decision_logprobs': logprobs(p_stop, generated)})
            report = analyze_run(run, STOP)
        stop = report['executed_stop']
        self.assertEqual((stop['success'], stop['outside']), (2, 1))
        self.assertEqual(stop['auroc_success_vs_outside'], 1.0)
        self.assertEqual(report['first_token_not_argmax'], 0)
        self.assertIn('0', report['p_stop_first_by_session'])
        self.assertGreater(report['decisions_with_logprobs'], 100)


if __name__ == '__main__':
    unittest.main()
