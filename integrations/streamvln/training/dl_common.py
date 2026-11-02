#!/usr/bin/env python3
"""Shared helpers of the DAgger round (DL record): episode files, parts, resuming, LoRA targets, time budget.

The trajectory, DAgger and training logic is upstream StreamVLN's; these helpers only choose which
episodes a process works on and which of them are already done. Standard library only.
"""
import gzip
import hashlib
import json
import re
from pathlib import Path

# LoRA goes on the language model's projections only: never on the vision tower, the projector or the resampler.
LM_TARGETS = (r'^(?!.*(?:vision_tower|mm_projector|vision_resampler)).*'
              r'\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def scene_of(episode):
    """House of an R2R-CE episode ('mp3d/<house>/<house>.glb')."""
    return episode['scene_id'].split('/')[1]


def read_dataset(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def write_dataset(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # no file name and mtime 0 in the header, so that the same episodes give the same bytes
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as f:
        f.write(json.dumps(dataset).encode())


def ordered(episodes):
    """Episodes by house, then by episode id, so that a part loads few houses."""
    return sorted(episodes, key=lambda e: (scene_of(e), int(e['episode_id'])))


def parse_part(text):
    """'I/K' -> (I, K) with 1 <= I <= K."""
    match = re.fullmatch(r'(\d+)/(\d+)', text)
    if not match:
        raise ValueError(f'part must look like I/K, not {text!r}')
    index, count = int(match[1]), int(match[2])
    if not 1 <= index <= count:
        raise ValueError(f'part {index} of {count} does not exist')
    return index, count


def part(episodes, index, count):
    """The index-th of count contiguous parts of the ordered episodes."""
    rows = ordered(episodes)
    bounds = [round(len(rows) * j / count) for j in range(count + 1)]
    return rows[bounds[index - 1]:bounds[index]]


def done_ids(path, field):
    """Episode ids with a record in a JSON-lines file (one object per finished episode); a cut last line is ignored."""
    path = Path(path)
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        try:
            ids.add(str(json.loads(line)[field]))
        except (json.JSONDecodeError, KeyError):
            continue
    return ids


def remaining(episodes, done):
    return [e for e in episodes if str(e['episode_id']) not in done]


def budget_exceeded(start, now, seconds):
    """Whether a job that started at start has used its time budget."""
    return now - start >= seconds


def expert_targets(labels, targets, action_tokens, ignore_index):
    """Labels of one training sample with the target of every action token replaced by the expert's action at that step.

    Each action is one token, so the dialogue (input_ids) keeps the executed actions, which match the images, and only
    what the model is asked to predict changes. Tokens outside the assistant's turns carry ignore_index and stay as
    they are. Raises if the sample does not hold exactly one action token per target.
    """
    tokens = set(action_tokens.values())
    positions = [i for i, token in enumerate(labels) if token != ignore_index and token in tokens]
    if len(positions) != len(targets):
        raise ValueError(f'{len(positions)} action tokens for {len(targets)} targets')
    corrected = list(labels)
    for position, action in zip(positions, targets):
        corrected[position] = action_tokens[action]
    return corrected


def with_expert_targets(dataset_class, ignore_index):
    """Upstream's dataset, with the expert's targets for rollouts that record expert_actions (DL5 record).

    Annotations without expert_actions (the expert trajectories, the rollouts of earlier rounds) are unchanged.
    """
    class ExpertTargetDataset(dataset_class):
        def __getitem__(self, i):
            item = super().__getitem__(i)
            ep_id, _, _, valid_idx = self.data_list[i]
            expert = self.nav_data[ep_id].get('expert_actions')
            if expert is None:
                return item
            input_ids, labels, images, time_ids, task = item
            # as upstream's dataset for the executed actions: the final frame's action is STOP
            steps = expert[1 + valid_idx:] + [0]
            action_tokens = {int(index): self.tokenizer.encode(text)[0] for index, text in self.idx2actions.items()}
            targets = [steps[step] for step in time_ids.tolist()]
            corrected = expert_targets(labels.tolist(), targets, action_tokens, ignore_index)
            return input_ids, labels.new_tensor(corrected), images, time_ids, task
    return ExpertTargetDataset
