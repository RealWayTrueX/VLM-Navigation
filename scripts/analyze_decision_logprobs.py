#!/usr/bin/env python3
"""Policy STOP confidence from decision log-probabilities (survey candidate 3).

Reads the generation traces of complete runs (patch v4+, `decision_logprobs`) and reports,
per run: (1) the probability that a decision call's first action is STOP, by 32-step session,
which is the per-mode curve the memory-as-stage-cue reading predicts to differ; (2) at every
executed STOP, the probability of the STOP token where it was generated, and how well it
separates successful stops from stops outside the goal radius (AUROC, Mann-Whitney);
(3) a decoding check: the first generated token must be the most probable one.

Each reply starts with the chat header '<|im_start|>assistant\n', so the first action is not
the first generated token. Patches v4 and v5 logged the four action log-probabilities only at
the header (`action_first_token`, B10 of the HPC record), where they carry no information, so
for their runs (1) is reported as the share of calls whose first action is STOP and as bounds:
P(STOP) is exact where STOP was generated and lies in [0, 1 - p(generated action)] elsewhere.
Patch v6 logs the action log-probabilities at the first action (`action_at_first_action`),
which gives the exact value. All probabilities are full-vocabulary values.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

from analyze_benchmark import read_verified_run
from analyze_memory_probe import run_identity

SESSION = 32
DEFAULT_ACTION_TOKENS = {'STOP': [50669], '↑': [76286], '←': [71858], '→': [51018]}  # StreamVLN v1-3


def last_attempt_generations(run_dir):
    """Generation rows of each episode's last attempt, in call order."""
    calls = defaultdict(list)
    for path in sorted(Path(run_dir).glob('trace_rank_*.jsonl')):
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get('status') != 'generation':
                    continue
                if row['step'] == 0:
                    calls[row['episode_key']] = []
                calls[row['episode_key']].append(row)
    return calls


def first_action_stop(logprobs, action_tokens, stop_token_id):
    """(first action is STOP, exact P(STOP) or None, lower bound, upper bound) at the reply's first action.

    None if the reply contains no action token (the invalid-output rule then stops).
    """
    tokens = logprobs['generated_token_ids']
    position = next((index for index, token in enumerate(tokens) if token in action_tokens), None)
    if position is None:
        return None
    is_stop = tokens[position] == stop_token_id
    if logprobs.get('action_at_first_action'):  # patch v6
        p_stop = math.exp(logprobs['action_at_first_action']['STOP'])
        return is_stop, p_stop, p_stop, p_stop
    p_generated = math.exp(logprobs['generated_token_logprobs'][position])
    return (is_stop, p_generated, p_generated, p_generated) if is_stop else (is_stop, None, 0.0, 1.0 - p_generated)


def run_action_tokens(run_dir):
    """First token ID of each action string, as the evaluator logged it (rank 0 runtime record)."""
    path = Path(run_dir) / 'rank_0_runtime.json'
    if path.is_file():
        logged = json.loads(path.read_text()).get('action_token_ids')
        if logged:
            return {ids[0] for ids in logged.values()}
    return {ids[0] for ids in DEFAULT_ACTION_TOKENS.values()}


def auroc(positives, negatives):
    """P(score of a positive > score of a negative), ties counted half (Mann-Whitney U / n1 n2)."""
    if not positives or not negatives:
        return None
    ranked = sorted([(value, 1) for value in positives] + [(value, 0) for value in negatives])
    rank_sum, index = 0.0, 0
    while index < len(ranked):
        end = index
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            end += 1
        average = (index + 1 + end) / 2
        rank_sum += average * sum(label for _, label in ranked[index:end])
        index = end
    n1, n2 = len(positives), len(negatives)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n2)


def analyze_run(run_dir, stop_token_id):
    _, rows, _ = read_verified_run(Path(run_dir))
    metadata, identity, mode = run_identity(Path(run_dir))
    generations = last_attempt_generations(run_dir)
    action_tokens = run_action_tokens(run_dir)
    by_session = defaultdict(list)
    stop_scores = {'success': [], 'outside': []}
    argmax_violations = calls_with_logprobs = 0
    for row in rows:
        calls = generations.get(row['episode_key'], [])
        for call in calls:
            logprobs = call.get('decision_logprobs')
            if not logprobs:
                continue
            calls_with_logprobs += 1
            if logprobs['generated_token_ids'][0] != logprobs['first_top5'][0][0]:
                argmax_violations += 1
            first = first_action_stop(logprobs, action_tokens, stop_token_id)
            if first is not None:
                by_session[call['step'] // SESSION].append(first)
        if row['termination_reason'] not in ('stop', 'invalid_output_stop') or not calls:
            continue
        logprobs = calls[-1].get('decision_logprobs')
        if not logprobs or stop_token_id not in logprobs['generated_token_ids']:
            continue
        position = logprobs['generated_token_ids'].index(stop_token_id)
        score = math.exp(logprobs['generated_token_logprobs'][position])
        stop_scores['success' if row['metrics']['success'] else 'outside'].append(score)
    sessions = {}
    for session, values in sorted(by_session.items()):
        exact = [value[1] for value in values]
        sessions[str(session)] = {
            'decisions': len(values), 'stop_first_share': sum(value[0] for value in values) / len(values),
            'mean_p_stop_first': None if None in exact else sum(exact) / len(exact),
            'mean_p_stop_first_bounds': [sum(value[2] for value in values) / len(values),
                                         sum(value[3] for value in values) / len(values)]}
    return {'run_id': metadata['run_id'], 'memory_mode': mode,
            'prompt_arm': identity['parameters'].get('prompt_arm', 'none'),
            'decisions_with_logprobs': calls_with_logprobs, 'first_token_not_argmax': argmax_violations,
            'p_stop_first_by_session': sessions,
            'executed_stop': {'success': len(stop_scores['success']), 'outside': len(stop_scores['outside']),
                              'mean_p_stop_success': (sum(stop_scores['success']) / len(stop_scores['success'])
                                                      if stop_scores['success'] else None),
                              'mean_p_stop_outside': (sum(stop_scores['outside']) / len(stop_scores['outside'])
                                                      if stop_scores['outside'] else None),
                              'auroc_success_vs_outside': auroc(stop_scores['success'], stop_scores['outside'])}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--stop-token-id', type=int, default=50669, help='Tokenizer id of "STOP" (StreamVLN v1-3)')
    parser.add_argument('--output', type=Path, help='JSON report; never overwrites')
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error('Refusing to overwrite an existing report')
    report = {'stop_token_id': args.stop_token_id, 'runs': [analyze_run(run, args.stop_token_id) for run in args.runs]}
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
