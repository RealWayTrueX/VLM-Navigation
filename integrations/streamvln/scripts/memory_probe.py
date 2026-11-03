#!/usr/bin/env python3
"""Counterfactual memory interventions for the G1 memory-utilization diagnostic.

The pinned StreamVLN evaluator resets its KV cache every ``num_frames`` (32)
actions. The first generation of each new session receives ``num_history`` (8)
memory frames sampled from all earlier observations at a uniform stride. The
pinned ``StreamVLNForCausalLM.encode_rgbd`` (upstream commit e48f6ff) treats
the first ``model.num_history`` views as memory and uses RGB only; depth, pose
and intrinsics do not enter its computation. Each memory frame is pooled to
196 tokens.

This module decides *which* frames fill those 8 memory slots. It is standard
library only so that the selection rules are unit-tested without a simulator,
GPU, or model. ``uniform`` reproduces the upstream selection exactly; all other
modes are diagnostic interventions and must never be reported as the baseline.
"""
import hashlib
import math
import random

PROTOCOL = 'streamvln-memory-probe-v2'
DEFAULT_MODE = 'uniform'
ORACLE_RADIUS_M = 2.0
DONOR_MIN_GOAL_SEPARATION_M = 3.0

# Format-preserving null controls keep the 8 memory slots and the memory
# sentence (the prompt format the checkpoint was trained with) and vary only
# the information in the slots. 'none' removes the format itself and is an
# out-of-distribution upper bound, not a measure of memory content.
MODES = {
    'uniform': {
        'description': 'Upstream rule: 8 frames from all earlier observations at stride session_start // 8.',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': False,
        'renders_extra_views': False},
    'none': {
        'description': 'Memory removed: no memory frames and no memory sentence; each 32-step session '
                       'starts from the instruction and current view only.',
        'injects_memory': False, 'source': None, 'uses_reference_path': False,
        'renders_extra_views': False},
    'recent': {
        'description': 'The 8 observations immediately before the session start (most recent context).',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': False,
        'renders_extra_views': False},
    'oracle': {
        'description': 'Own earlier observations chosen with the ground-truth reference path: for each '
                       'route node, the frame within 2 m whose heading best matches the route direction; '
                       'remaining slots filled from the uniform frames. Diagnostic upper bound only.',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': True,
        'renders_extra_views': False},
    'oracle_distinct': {
        'description': 'As oracle, but no slot may hold a uniform frame: route anchors are searched among the '
                       'other earlier observations, and remaining slots are filled from the frames halfway '
                       'between uniform frames, then the nearest others. Diagnostic upper bound only.',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': True,
        'renders_extra_views': False},
    'foreign': {
        'description': 'RGB of the 8 memory slots replaced by views rendered along the reference path of a '
                       'different episode in the same scene (different route, goal at least 3 m away). '
                       'Geometry tensors are the own uniform frames; the pinned encoder ignores them.',
        'injects_memory': True, 'source': 'other_episode_render', 'uses_reference_path': True,
        'renders_extra_views': True},
    'current': {
        'description': 'Format-preserving null control: all 8 slots hold the observation at the session start '
                       '(the current view), so the memory block carries no information about the past.',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': False,
        'renders_extra_views': False},
    'shuffle': {
        'description': 'Permutation control: the 8 uniform frames in a seeded random order '
                       '(seed derived from the episode seed, the session start and --memory-seed).',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': False,
        'renders_extra_views': False},
    'reverse': {
        'description': 'Reversal control: the 8 uniform frames in reverse chronological order.',
        'injects_memory': True, 'source': 'own_history', 'uses_reference_path': False,
        'renders_extra_views': False},
    'black': {
        'description': 'Format-preserving null control: 8 black frames with the memory sentence kept '
                       '(NaVILA pads missing history with black frames). Geometry tensors are the own uniform frames.',
        'injects_memory': True, 'source': 'constant_image', 'uses_reference_path': False,
        'renders_extra_views': False},
}
FORMAT_PRESERVING_NULLS = ('current', 'black')
ORDER_CONTROLS = ('shuffle', 'reverse')


def mode_spec(mode):
    if mode not in MODES:
        raise ValueError(f'Unknown memory mode {mode!r}; choose one of {sorted(MODES)}')
    return dict(MODES[mode], mode=mode, protocol=PROTOCOL)


def is_diagnostic(mode):
    return mode_spec(mode)['mode'] != DEFAULT_MODE


def uniform_indices(session_start, num_history, num_future_steps=4):
    """Exactly ``range(0, session_start, stride)`` as in the upstream slice."""
    if session_start <= 0:
        raise ValueError('Memory is only injected at a positive session start')
    stride = num_future_steps if num_history is None else session_start // num_history
    if stride <= 0:
        raise ValueError('Uniform memory stride would be zero')
    return list(range(0, session_start, stride))


def recent_indices(session_start, count):
    if session_start < count:
        raise ValueError('Not enough earlier observations for recent memory')
    return list(range(session_start - count, session_start))


def current_indices(session_start, count):
    """The observation taken at the session start, repeated in every slot."""
    if session_start <= 0:
        raise ValueError('Memory is only injected at a positive session start')
    return [session_start] * count


def shuffle_seed(episode_seed, session_start, memory_seed=0):
    digest = hashlib.sha256(f'{int(episode_seed)}\0{int(session_start)}\0{int(memory_seed)}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big')


def shuffled_indices(indices, episode_seed, session_start, memory_seed=0):
    """A seeded permutation that is never the identity when more than one frame is present."""
    order = list(indices)
    if len(order) < 2:
        return order
    rng = random.Random(shuffle_seed(episode_seed, session_start, memory_seed))
    for _ in range(64):
        candidate = list(order)
        rng.shuffle(candidate)
        if candidate != order:
            return candidate
    return order[::-1]


def reversed_indices(indices):
    return list(indices)[::-1]


def _distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def yaw_from_direction(dx, dz):
    """Habitat yaw about +Y that makes the agent's forward (-Z) point along (dx, dz)."""
    return math.atan2(-float(dx), -float(dz))


def yaw_from_rotation_wxyz(rotation):
    """Yaw of the forward vector of a Habitat agent rotation stored as (w, x, y, z)."""
    w, x, y, z = (float(value) for value in rotation)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError('Rotation quaternion must be finite and non-zero')
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    # Rotate v = (0, 0, -1): v' = v + 2w(q x v) + 2 q x (q x v)
    vx, vy, vz = 0.0, 0.0, -1.0
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    fx = vx + 2 * (w * cx + ccx)
    fz = vz + 2 * (w * cz + ccz)
    return yaw_from_direction(fx, fz)


def route_yaws(path):
    """Heading of each reference-path node toward the next node (last node keeps the final segment)."""
    if len(path) < 1:
        raise ValueError('Reference path is empty')
    segments = []
    for a, b in zip(path, path[1:]):
        dx, dz = float(b[0]) - float(a[0]), float(b[2]) - float(a[2])
        segments.append(None if math.hypot(dx, dz) < 1e-6 else yaw_from_direction(dx, dz))
    yaws = []
    for index in range(len(path)):
        candidates = segments[index:] + segments[:index][::-1]
        if index == len(path) - 1:
            candidates = segments[::-1]
        yaws.append(next((value for value in candidates if value is not None), 0.0))
    return yaws


def evenly_spaced_subset(items, count):
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[0]]
    span = len(items) - 1
    picks = sorted({int(math.floor(i * span / (count - 1) + 0.5)) for i in range(count)})
    return [items[i] for i in picks]


def oracle_indices(session_start, count, positions, yaws, reference_path, fallback,
                   radius=ORACLE_RADIUS_M, exclude=()):
    """Route-anchored selection from the agent's own frames [0, session_start).

    ``positions[i]``/``yaws[i]`` describe the agent when observation i was taken.
    Each reference node contributes at most one anchor: the frame within
    ``radius`` metres (3D) whose heading best aligns with the route direction,
    ties broken by distance and then by the earlier frame. Anchors that exceed
    ``count`` are thinned evenly; missing slots are filled from ``fallback``
    (the uniform frames) in order. Frames in ``exclude`` are never chosen.
    The result is chronological.
    """
    if len(positions) < session_start or len(yaws) < session_start:
        raise ValueError('Agent states are missing for earlier observations')
    node_yaws = route_yaws(reference_path)
    excluded = set(exclude)
    anchors = []
    for node, node_yaw in zip(reference_path, node_yaws):
        best, best_score = None, None
        for index in range(session_start):
            if index in excluded:
                continue
            distance = _distance(positions[index], node)
            if distance > radius:
                continue
            score = (math.cos(yaws[index] - node_yaw), -distance, -index)
            if best_score is None or score > best_score:
                best, best_score = index, score
        if best is not None and best not in anchors:
            anchors.append(best)
    anchors = evenly_spaced_subset(sorted(anchors), count)
    chosen = list(anchors)
    for index in fallback:
        if len(chosen) >= count:
            break
        if index not in chosen and index not in excluded:
            chosen.append(index)
    if len(chosen) != count:
        raise ValueError('Oracle memory could not fill every memory slot')
    return sorted(chosen), {'anchor_steps': sorted(anchors), 'anchor_count': len(anchors),
                            'route_nodes': len(reference_path), 'radius_m': radius}


def distinct_oracle_indices(session_start, count, positions, yaws, reference_path, uniform,
                            radius=ORACLE_RADIUS_M):
    """``oracle_indices`` that never repeats a uniform frame (mode ``oracle_distinct``).

    Route anchors come from the other earlier frames; missing slots are filled from
    the frames halfway between consecutive uniform frames, then from the remaining
    frames nearest to that grid, earlier first.
    """
    stride = max(1, session_start // max(1, len(uniform)))
    grid = [u + stride // 2 for u in uniform if u + stride // 2 < session_start]
    rest = sorted(range(session_start), key=lambda i: (min((abs(i - g) for g in grid), default=0), i))
    return oracle_indices(session_start, count, positions, yaws, reference_path, grid + rest,
                          radius=radius, exclude=uniform)


def polyline_samples(path, count):
    """``count`` poses at arc-length fractions i/count (start included, end excluded)."""
    if not path:
        raise ValueError('Reference path is empty')
    points = [[float(v) for v in p] for p in path]
    lengths = [_distance(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    yaws = route_yaws(points)
    samples = []
    for i in range(count):
        target = total * i / count
        if total == 0 or not lengths:
            samples.append({'position': list(points[0]), 'yaw': yaws[0], 'arc_fraction': i / count})
            continue
        walked = 0.0
        for segment, length in enumerate(lengths):
            if walked + length >= target or segment == len(lengths) - 1:
                ratio = 0.0 if length == 0 else min(1.0, max(0.0, (target - walked) / length))
                a, b = points[segment], points[segment + 1]
                position = [a[k] + (b[k] - a[k]) * ratio for k in range(3)]
                samples.append({'position': position, 'yaw': yaws[segment], 'arc_fraction': i / count})
                break
            walked += length
    return samples


def _route_signature(path):
    return tuple(tuple(round(float(v), 3) for v in point) for point in path)


def select_donor(key, reference_path, goal, candidates, min_goal_separation=DONOR_MIN_GOAL_SEPARATION_M):
    """Deterministic same-scene donor: next key (cyclic, sorted) with a different route and distant goal.

    ``candidates`` is an iterable of (key, reference_path, goal_position) from
    the same scene. Returns the chosen tuple or None when no donor qualifies.
    """
    own = _route_signature(reference_path)
    eligible = sorted((c for c in candidates
                       if c[0] != key and _route_signature(c[1]) != own
                       and _distance(c[2], goal) >= min_goal_separation), key=lambda c: c[0])
    if not eligible:
        return None
    later = [c for c in eligible if c[0] > key]
    return (later or eligible)[0]


def session_record(step, mode, frame_steps=None, **extra):
    record = {'step': int(step), 'mode': mode, 'injected': mode_spec(mode)['injects_memory'],
              'frame_steps': None if frame_steps is None else [int(i) for i in frame_steps]}
    record.update(extra)
    return record


def render_memory_strip(width, thumbnails, labels, title, height=None):
    """Display-only strip of memory thumbnails for episode videos (never a model input)."""
    import numpy as np
    from PIL import Image, ImageDraw

    cell = max(4, width // 8)
    thumb_h = max(3, cell * 3 // 4)
    height = height or thumb_h + 34
    canvas = Image.new('RGB', (width, height), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 3), str(title), fill=(255, 235, 170))
    for index in range(8):
        x = index * cell
        thumb = thumbnails[index] if index < len(thumbnails) else None
        if thumb is not None:
            image = Image.fromarray(np.asarray(thumb, dtype=np.uint8)[..., :3]).resize((cell - 2, thumb_h))
            canvas.paste(image, (x + 1, 16))
        else:
            draw.rectangle((x + 1, 16, x + cell - 2, 16 + thumb_h), outline=(70, 70, 80))
        if index < len(labels):
            draw.text((x + 3, 18 + thumb_h), str(labels[index]), fill=(200, 210, 230))
    return np.asarray(canvas)


def thumbnail(rgb, size=(128, 96)):
    """Small display copy of an observation (never a model input)."""
    import numpy as np
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3]).resize(size))
