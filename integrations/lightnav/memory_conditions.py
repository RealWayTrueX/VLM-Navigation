"""Memory conditions for LightNav-0 (CVPR memory study, second navigator).

LightNav-0 sees, at every call, its current observation (the ``current`` SlowFast tier: the
newest two frames at full resolution) and a memory: every other tier, which samples the
episode back to its first frames (``fast``, ``mid``, ``long``, ``anchor``). A condition
changes only what fills the memory. The segment layout, the frame indices (and so the
timestamps), the pooling and the prompt stay as the checkpoint expects, except in
``removed``, which drops the memory segments; the prompt then holds one ``<video>``, as at
the first two steps of every episode.

Conditions (the names of the StreamVLN study in brackets):

- ``standard``: unchanged; LightNav-0's own code path, with its ViT cache.
- ``nocache``: unchanged frames, without the ViT cache; the baseline that the other
  conditions are paired with, since they cannot use the cache (it is keyed by frame index).
- ``removed`` [Removed]: memory segments dropped.
- ``current`` [Current x8]: every memory frame replaced by the current frame.
- ``black`` [Black x8]: every memory frame replaced by a black frame.
- ``shuffle`` [Shuffled]: the memory's frame pairs (ViT tubelets) in a random order, the
  order of the two frames inside a pair kept; seeded per episode and step.
- ``reverse`` [Reversed]: the memory frames in reverse order.

``plan`` works on frame indices only and needs no third-party package; ``build_segments``
applies a plan to LightNav-0's episode buffer.
"""
from __future__ import annotations

import hashlib
import random

MODES = ('standard', 'nocache', 'removed', 'current', 'black', 'shuffle', 'reverse')
BLACK = -1  # source index of a black frame


def _rng(seed: int, instruction: str, current_abs: int) -> random.Random:
    digest = hashlib.sha256(f'{seed}|{current_abs}|{instruction}'.encode('utf-8')).digest()
    return random.Random(int.from_bytes(digest[:8], 'big'))


def plan(segments, tiers, mode, current_abs, instruction='', seed=0):
    """Return [(segment, sources)]: the segments to keep and, per position, the frame index whose
    content fills it (``BLACK`` for a black frame). ``segments`` is the output of
    ``lightnav.slowfast.slowfast_segments`` (oldest first, each with ``frame_ids`` and ``tier``).
    """
    if mode not in MODES:
        raise ValueError(f'unknown memory mode {mode!r}; expected one of {MODES}')
    is_current = [t.get('name') == 'current' for t in tiers]
    kept = [s for s in segments if not (mode == 'removed' and not is_current[s['tier']])]
    memory = [i for i, s in enumerate(kept) if not is_current[s['tier']]]
    sources = [list(s['frame_ids']) for s in kept]
    if mode in ('current', 'black'):
        fill = current_abs if mode == 'current' else BLACK
        for i in memory:
            sources[i] = [fill] * len(sources[i])
    elif mode == 'reverse':
        flat = [f for i in memory for f in sources[i]][::-1]
        for i in memory:
            sources[i], flat = flat[:len(sources[i])], flat[len(sources[i]):]
    elif mode == 'shuffle':
        pairs = [tuple(sources[i][k:k + 2]) for i in memory for k in range(0, len(sources[i]), 2)]
        _rng(seed, instruction, current_abs).shuffle(pairs)
        for i in memory:
            n = len(sources[i]) // 2
            sources[i] = [f for p in pairs[:n] for f in p]
            pairs = pairs[n:]
    return list(zip(kept, sources))


def build_segments(episode_frames, current_abs, n_available, tiers, mode, instruction='', seed=0):
    """The ``video_segments`` of one call under ``mode`` (LightNav-0's format: video, frame_indices,
    total_frames, pool_spatial, pool_mode). Frame indices stay those of the layout."""
    import numpy as np
    import torch

    from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor
    from lightnav.slowfast import slowfast_segments

    layout = slowfast_segments(current_abs, n_available, tiers)
    total = int(episode_frames.shape[0])
    black = None
    out = []
    for segment, sources in plan(layout, tiers, mode, current_abs, instruction, seed):
        frames = []
        for src in sources:
            if src == BLACK:
                if black is None:
                    h, w = (int(v) for v in episode_frames.shape[-2:])
                    black = rgb_frame_to_model_tensor(np.zeros((h, w, 3), dtype=np.uint8), (h, w))
                    black = black.to(dtype=episode_frames.dtype, device=episode_frames.device)
                frames.append(black)
            else:
                frames.append(episode_frames[src])
        out.append({'video': torch.stack(frames), 'frame_indices': list(segment['frame_ids']), 'total_frames': total,
                    'pool_spatial': segment['pool_spatial'], 'pool_mode': segment['pool_mode']})
    return out
