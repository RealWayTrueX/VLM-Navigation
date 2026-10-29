#!/usr/bin/env python3
"""Offline judge-chosen look-back on rendered views (SV2 record, extension with a stronger judge).

Reads the index and frames of render_lookback_views.py. For every episode and variant the judge gets
the instruction and the candidate views in time order (current view last) with the look-back prompt
`lb-prompts-v1`, then the same views in reverse order with the letters reassigned. If both answers name
the same view, the agent goes there; otherwise it takes the variant's default. Variants (W in metres):

  rj:W  stop, the R target (d = index distance) and up to 2 earlier keyframes within W of path, at least
        0.75 m further back than the R target and from each other; default: the R target.
  lj:W  stop and up to 3 keyframes within W of path, at least 0.5 m before the stop and 0.75 m from
        each other; default: stay (as in L).
  r     no judge: the R target (for --score only, to compare with R on the same index).

Writes one JSON line per episode and variant (resumable, shardable). --score prints the paired result
of each variant against the gate-off run, from the index's true goal distances. With --informative-only
the judge is asked only where the shown views differ in success (some inside the goal radius, some
outside); elsewhere every answer gives the same success, so SR is exact and the default stands in
for SPL.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'integrations/streamvln/scripts'))
import verifier_prompts  # noqa: E402

SPACING_M = 0.75
GOAL_RADIUS_M = 3.0
MAX_STEPS = 500


def views(entry, variant):
    """(steps shown in time order, default step) of one variant, or None if no question is asked."""
    family, window = variant.split(':')
    window = float(window)
    stop, target, back = entry['stop'], entry['retreat_target'], entry['path_back']
    keyframes = sorted(entry['keyframes'], key=lambda kb: -kb[0])  # latest first
    chosen = []
    if family == 'rj':
        if target is None:
            return None
        last = back[str(target)]
        for step, length in keyframes:
            if len(chosen) == 2:
                break
            if step < target and length <= window and length >= last + SPACING_M:
                chosen.append(step)
                last = length
        return sorted(chosen) + [target, stop], target
    last = 0.5 - SPACING_M  # the first keyframe must be at least 0.5 m before the stop
    for step, length in keyframes:
        if len(chosen) == 3:
            break
        if length <= window and length >= last + SPACING_M:
            chosen.append(step)
            last = length
    return (sorted(chosen) + [stop], stop) if chosen else None


ANSWER_PREFIX = '{"view": "'  # Qwen3.5 explains before answering; the prefix makes it answer at once


class Qwen35Judge:
    """Qwen3.5 (unified vision-language) in non-thinking mode, greedy; the 640x480 views are not resized.

    Without a prefix the model writes free text before the JSON and a short token limit cuts the answer
    off; with `prefix` the reply starts with it (as the 7B judge's own replies do) and a few tokens suffice.
    """

    def __init__(self, model_dir, device='cpu', threads=None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if threads:
            torch.set_num_threads(threads)
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()

    def ask(self, prompt, images=(), prefix=''):
        content = [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': prompt}]
        text = self.processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False) + prefix
        inputs = self.processor(text=[text], images=list(images) or None, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=8 if prefix else 256, do_sample=False,
                                         temperature=None, top_p=None, top_k=None)
        reply = self.processor.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        return (prefix + reply).strip()


def load_judge(kind, model_dir, threads):
    if kind == 'qwen2.5-vl':
        import torch
        if threads:
            torch.set_num_threads(threads)
        from qwen_judge import QwenJudge
        return QwenJudge(model_dir, device='cpu')
    return Qwen35Judge(model_dir, threads=threads)


def ask_all(args):
    from PIL import Image
    index = [e for part in sorted(args.index_dir.glob('index_*of*.json')) for e in json.loads(part.read_text())['episodes']]
    index.sort(key=lambda e: e['episode_key'])
    shard, shards = (int(v) for v in args.shard.split('/'))
    out = args.output / f'answers_{args.label}_{shard}of{shards}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r['episode_key'], r['variant']) for r in map(json.loads, out.open())}
    judge = load_judge(args.judge, args.model_dir, args.threads)
    with out.open('a') as stream:
        for number, entry in enumerate(index):
            if number % shards != shard:
                continue
            for variant in args.variants:
                if (entry['episode_key'], variant) in done:
                    continue
                shown = views(entry, variant)
                record = {'episode_key': entry['episode_key'], 'variant': variant, 'judge': args.label}
                if shown is None:
                    record.update(shown=None, answers=[], chosen=None)
                elif args.informative_only and len({entry['goal_distance'][str(s)] < GOAL_RADIUS_M
                                                     for s in shown[0]}) == 1:
                    record.update(shown=shown[0], default=shown[1], answers=[], chosen=shown[1], agreed=False,
                                  skipped='uninformative')
                else:
                    order, default = shown
                    images = {s: Image.open(args.index_dir / 'frames' / f"{entry['name']}_step{s:03d}.png").convert('RGB')
                              for s in order}
                    answers = []
                    for presented in (order, order[::-1]):
                        prompt = verifier_prompts.lookback_prompt(entry['instruction'], len(presented))
                        start = time.time()
                        text = (judge.ask(prompt, [images[s] for s in presented], prefix=ANSWER_PREFIX)
                                if args.judge == 'qwen3.5' else judge.ask(prompt, [images[s] for s in presented]))
                        view = verifier_prompts.parse_view(text, len(presented))
                        answers.append({'order': presented, 'raw': text, 'seconds': round(time.time() - start, 2),
                                        'step': None if view is None else presented[view]})
                    picks = [a['step'] for a in answers]
                    agreed = picks[0] is not None and picks[0] == picks[1]
                    record.update(shown=order, default=default, answers=answers,
                                  chosen=picks[0] if agreed else default, agreed=agreed)
                stream.write(json.dumps(record) + '\n')
                stream.flush()
    return 0


def score(args):
    from analyze_memory_probe import mcnemar_exact, paired_delta
    index = {e['episode_key']: e for part in sorted(args.index_dir.glob('index_*of*.json'))
             for e in json.loads(part.read_text())['episodes']}
    run_rows = json.loads((args.index_dir / 'baseline_outcomes.json').read_text())  # every episode of the run
    # Landing poses of the returns executed in habitat-sim (simulate_lookback_returns.py), where available;
    # otherwise the target pose stands in for the landing pose.
    landed = {}
    for part in sorted(args.index_dir.glob('returns_*of*.json')):
        for key, value in json.loads(part.read_text()).items():
            for step, ret in value['returns'].items():
                landed[(key, step)] = ret
    print(f'simulated returns available: {len(landed)}')
    answers = {}
    for path in sorted(args.output.glob(f'answers_{args.label}_*.jsonl')):
        for record in map(json.loads, path.open()):
            answers[(record['episode_key'], record['variant'])] = record
    for variant in args.variants:
        pairs, asked, agreed, moved, judged = [], 0, 0, 0, 0
        for key, base in sorted(run_rows.items()):
            entry, record = index.get(key), answers.get((key, variant))
            success, spl = base['success'], base['spl']
            if entry is not None and variant == 'r':
                record = {'shown': [entry['retreat_target']], 'answers': [],
                          'chosen': entry['stop'] if entry['retreat_target'] is None else entry['retreat_target']}
            if entry is not None:
                if record is None:
                    raise SystemExit(f'missing answer for {key} {variant}')
                step = record['chosen'] if record['shown'] is not None else (
                    entry['retreat_target'] if variant.startswith('rj') and entry['retreat_target'] is not None
                    else entry['stop'])
                asked += record['shown'] is not None
                judged += bool(record['answers'])
                agreed += bool(record.get('agreed'))
                if step != entry['stop'] and entry['stop'] + entry['return_actions'][str(step)] + 1 <= MAX_STEPS:
                    moved += 1
                    ret = landed.get((key, str(step)))
                    distance = ret['landing_goal_distance'] if ret else entry['goal_distance'][str(step)]
                    success = float(distance < GOAL_RADIUS_M)
                    walked = entry['path_length'] + entry['path_back'][str(step)]
                    spl = success * entry['shortest'] / max(walked, entry['shortest']) if entry['shortest'] > 0 else success
            pairs.append({'episode_key': key, 'scene': json.loads(key)[2], 'success_baseline': base['success'],
                          'success_probe': success, 'spl_baseline': base['spl'], 'spl_probe': spl})
        rng = random.Random(20261028)
        gained = sum(p['success_probe'] > p['success_baseline'] for p in pairs)
        lost = sum(p['success_probe'] < p['success_baseline'] for p in pairs)
        d = paired_delta(pairs, 'success', 2000, rng)
        c = paired_delta(pairs, 'success', 2000, rng, by_scene=True)
        s = paired_delta(pairs, 'spl', 2000, rng)
        print(f"{args.label} {variant}: SR {100 * sum(p['success_baseline'] for p in pairs) / len(pairs):.2f} -> "
              f"{100 * sum(p['success_probe'] for p in pairs) / len(pairs):.2f}, "
              f"dSR {100 * d['delta']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] "
              f"scene CI [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] "
              f"+{gained}/-{lost} p={mcnemar_exact(gained, lost):.2g} dSPL {100 * s['delta']:+.2f} | asked {asked}, "
              f"judged {judged}, agreed {agreed}, moved {moved} of {len(pairs)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index-dir', required=True, type=Path, help='render_lookback_views.py output')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--label', required=True, help='name of the judge in file names, e.g. q35-27b')
    parser.add_argument('--judge', choices=['qwen2.5-vl', 'qwen3.5'], default='qwen3.5')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--variants', nargs='+', default=['rj:2', 'rj:3', 'lj:2', 'lj:3'])
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--informative-only', action='store_true')
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args(argv)
    return score(args) if args.score else ask_all(args)


if __name__ == '__main__':
    sys.exit(main())
