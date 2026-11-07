#!/usr/bin/env python3
"""Warm-up before the frozen StreamVLN navigator's first decision (SV2 record, extension 6).

Mode 'spin' turns the agent in place before the navigator is first asked: 24 left turns of 15 degrees (a
full turn), then 4 left and 4 right turns, 32 actions that end at the start heading. The navigator is not
asked during these steps, so its first call falls on step 32, the start of its second 32-step session, and
the upstream memory rule gives it the frames of steps 0, 4, ..., 28: the start position seen from six
headings 60 degrees apart. Ending at the start heading keeps the meaning of instructions that begin with a
relative turn. The turns add no path length and count toward the step limit. Mode 'none' leaves the
evaluation unchanged. Standard library only.
"""
PROTOCOL = 'streamvln-warmup-v1'
DEFAULT_MODE = 'none'
MODES = ('none', 'spin')
LEFT, RIGHT = 2, 3
SPIN = (LEFT,) * 24 + (LEFT,) * 4 + (RIGHT,) * 4


def settings(mode):
    """Run parameters as they enter the run fingerprint; None when there is no warm-up."""
    if mode not in MODES:
        raise ValueError(f'invalid warm-up mode {mode!r}')
    if mode == DEFAULT_MODE:
        return None
    return {'protocol': PROTOCOL, 'mode': mode, 'actions': list(SPIN)}


class Warmup:
    def __init__(self, mode=DEFAULT_MODE):
        self.settings = settings(mode)

    @property
    def active(self):
        return self.settings is not None

    def config(self):
        return self.settings

    def actions(self):
        """The actions to execute before the navigator's first decision."""
        return list(SPIN) if self.active else []
