#!/usr/bin/env python3
"""The stop verifier's goal checklists for the development episodes, per prompt version (SV record).

Development aid for the checklist prompt: the episode-start call of the verifier service
(verifier_prompts.checklist_prompt and parse_checklist with the frozen QwenJudge, greedy)
on every episode of a development manifest, once per requested prompt version, one JSON
line per episode and version. Navigation is not run. val-unseen manifests are refused, so
the wording is developed on the development episodes only. Runs in the verifier
environment; never overwrites its output.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

import verifier_prompts
from eval_support import episode_key, load_manifest


def instructions(annotation, dataset, split):
    with gzip.open(annotation, 'rt') as stream:
        episodes = json.load(stream)['episodes']
    return {episode_key(e, dataset, split): e['instruction']['instruction_text'] for e in episodes}


def write_checklists(judge, manifest_path, annotation, versions, output):
    manifest, keys = load_manifest(manifest_path)
    if manifest['split'] != 'val_seen':
        raise ValueError('Checklist prompts are developed on the val-seen development episodes only')
    texts = instructions(annotation, manifest['dataset'], manifest['split'])
    with open(output, 'x') as stream:
        for key in keys:
            for version in versions:
                raw = judge.ask(verifier_prompts.checklist_prompt(texts[key], version))
                conditions, parsed = verifier_prompts.parse_checklist(raw)
                stream.write(json.dumps({'episode_key': key, 'prompt_version': version, 'instruction': texts[key],
                                         'conditions': conditions, 'parsed': parsed, 'raw': raw},
                                        ensure_ascii=False) + '\n')
                stream.flush()
    return len(keys) * len(versions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--judge', required=True, help='Qwen2.5-VL-7B-Instruct snapshot directory')
    parser.add_argument('--manifest', required=True, type=Path, help='Development (val-seen) manifest')
    parser.add_argument('--annotation', required=True, type=Path, help='val_seen.json.gz')
    parser.add_argument('--versions', nargs='+', default=sorted(verifier_prompts.CHECKLIST_PROMPTS),
                        choices=sorted(verifier_prompts.CHECKLIST_PROMPTS))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    from qwen_judge import QwenJudge
    count = write_checklists(QwenJudge(args.judge, args.device), args.manifest, args.annotation, args.versions,
                             args.output)
    print(f'{count} checklists written to {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
