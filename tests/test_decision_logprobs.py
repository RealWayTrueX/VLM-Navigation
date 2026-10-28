"""STOP-confidence analysis on fabricated traces; not navigation results."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / 'scripts'))
from analyze_decision_logprobs import analyze_run, auroc, first_action_stop  # noqa: E402
from eval_support import append_jsonl, episode_key  # noqa: E402
from test_memory_probe_analysis import BASE, BASE_CATS, EPISODES, make_run  # noqa: E402

STOP, FORWARD = 50669, 76286
ACTIONS = {50669, 76286, 71858, 51018}
HEADER, IM_END = [151644, 77091, 198], 151645  # '<|im_start|>assistant\n' ... '<|im_end|>'


def logprobs(p_stop, actions, v6=False):
    """Fabricated decision log-probabilities of a reply whose first action has STOP probability p_stop."""
    rest = (1 - p_stop) / 3
    generated = HEADER + actions + [IM_END]
    values = [0.0] * len(HEADER) + [math.log(p_stop) if token == STOP else math.log(rest) for token in actions] + [0.0]
    record = {'action_first_token': {'STOP': -41.0, '↑': -40.5, '←': -39.3, '→': -39.5},  # read at the header
              'generated_token_ids': generated, 'generated_token_logprobs': values,
              'first_top5': [[HEADER[0], 0.0]]}
    if v6:
        record['action_at_first_action'] = {'STOP': math.log(p_stop), '↑': math.log(rest), '←': math.log(rest),
                                            '→': math.log(rest)}
    return record


class DecisionLogprobs(unittest.TestCase):
    def test_auroc_counts_ties_as_half(self):
        self.assertEqual(auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(auroc([0.5], [0.5]), 0.5)
        self.assertIsNone(auroc([], [0.1]))

    def test_first_action_is_read_after_the_chat_header(self):
        is_stop, exact, low, high = first_action_stop(logprobs(0.4, [STOP]), ACTIONS, STOP)
        self.assertTrue(is_stop)
        self.assertAlmostEqual(exact, 0.4)
        self.assertEqual((low, high), (exact, exact))
        # v4/v5 record, first action FORWARD with p = 0.2: P(STOP) is only bounded by 1 - 0.2
        is_stop, exact, low, high = first_action_stop(logprobs(0.4, [FORWARD] * 4), ACTIONS, STOP)
        self.assertEqual((is_stop, exact, low), (False, None, 0.0))
        self.assertAlmostEqual(high, 0.8)
        # v6 logs the action log-probabilities at the first action: exact either way
        self.assertAlmostEqual(first_action_stop(logprobs(0.4, [FORWARD] * 4, v6=True), ACTIONS, STOP)[1], 0.4)
        self.assertIsNone(first_action_stop({'generated_token_ids': HEADER + [IM_END],
                                             'generated_token_logprobs': [0.0] * 4}, ACTIONS, STOP))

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
        first_session = report['p_stop_first_by_session']['0']
        self.assertIsNone(first_session['mean_p_stop_first'])  # v4-style record: bounds only
        low, high = first_session['mean_p_stop_first_bounds']
        self.assertLess(low, high)
        self.assertGreater(report['decisions_with_logprobs'], 100)


if __name__ == '__main__':
    unittest.main()
