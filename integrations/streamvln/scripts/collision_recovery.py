#!/usr/bin/env python3
"""Collision recovery for the frozen StreamVLN evaluator (SV2 record, extension 5).

The evaluator lets the agent slide along obstacles, so a forward move leaves it where it is only
when it pushes straight into an obstacle or into a corner, and the navigator, which then sees the
same view, often asks for the same move again: 88 of the 1,839
val-unseen episodes of the baseline end at the step limit, almost all after hundreds of blocked
forward moves. Mode 'escape' reads only the agent's own pose record: once K forward moves in a
row (turns in between allowed) have left the agent in place and the navigator's next action
chunk again contains a forward move, that chunk is replaced by two turns of 15 degrees and two
forward moves. The side is the turn the navigator itself prefers as the chunk's first action,
and it is kept until a forward move succeeds, so that repeated escapes turn further instead of
back. The navigator then continues as before; as with the stop gate's rejections, its context
keeps its own reply. Mode 'none' leaves the evaluation unchanged. Standard library only.
"""
import math

PROTOCOL = 'streamvln-collision-recovery-v1'
DEFAULT_MODE = 'none'
MODES = ('none', 'escape')
STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
BLOCKED_M = 0.025  # as lookback.BLOCKED_M: a forward action that moved less than this was blocked
ESCAPE_TURNS = 2   # 30 degrees
ESCAPE_MOVES = 2   # 0.5 m


def settings(mode, blocked=4):
    """Run parameters as they enter the run fingerprint; None when recovery is off."""
    if mode not in MODES:
        raise ValueError(f'invalid collision-recovery mode {mode!r}')
    if int(blocked) < 1:
        raise ValueError('collision recovery needs at least one blocked forward move')
    if mode == DEFAULT_MODE:
        return None
    return {'protocol': PROTOCOL, 'mode': mode, 'blocked': int(blocked),
            'turns': ESCAPE_TURNS, 'moves': ESCAPE_MOVES}


def blocked_run(actions, positions):
    """Blocked forward moves in a row at the end of the record (turns keep the run, a forward that moves ends it).
    positions[i] is the pose before actions[i]."""
    run = 0
    for step, action in enumerate(actions):
        if action == FORWARD:
            run = run + 1 if math.dist(positions[step], positions[step + 1]) < BLOCKED_M else 0
    return run


class CollisionRecovery:
    """Per-process collision recovery; one episode at a time."""

    def __init__(self, mode=DEFAULT_MODE, blocked=4):
        self.settings = settings(mode, blocked)
        self.blocked = int(blocked)
        self.begin_episode()

    @property
    def active(self):
        return self.settings is not None

    def config(self):
        return self.settings

    def begin_episode(self):
        self.run, self.side, self.events = 0, None, []

    def moved(self, action, before, after):
        """Record one executed action with the agent's position before and after it."""
        if action != FORWARD:
            return
        if math.dist(before, after) < BLOCKED_M:
            self.run += 1
        else:
            self.run, self.side = 0, None

    def review(self, step, actions, first_action_logprobs):
        """The chunk to execute at this decision call and the event, or the navigator's chunk and None."""
        if (not self.active or self.run < self.blocked or not actions or actions[0] == STOP
                or FORWARD not in actions):
            return actions, None
        if self.side is None:
            logprobs = first_action_logprobs or {}
            left, right = logprobs.get('←', -math.inf), logprobs.get('→', -math.inf)
            self.side = LEFT if left >= right else RIGHT
        event = {'step': int(step), 'decision': 'escape', 'blocked_run': self.run,
                 'side': 'left' if self.side == LEFT else 'right', 'replaced': [int(a) for a in actions]}
        self.events.append(event)
        return [self.side] * ESCAPE_TURNS + [FORWARD] * ESCAPE_MOVES, event

    def end_episode(self):
        if not self.active:
            return None
        return {'mode': self.settings['mode'], 'escapes': len(self.events), 'events': self.events}
