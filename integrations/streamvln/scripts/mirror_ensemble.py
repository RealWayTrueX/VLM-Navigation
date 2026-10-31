#!/usr/bin/env python3
"""Mirror ensemble for the frozen StreamVLN navigator (SV2 record, extension 7).

Mode 'mirror' asks the navigator twice at every decision call: as usual, and in a mirrored world, where
every image of the call is flipped left to right and the words left and right are swapped in the
instruction. The mirrored reply is mapped back (TURN LEFT and TURN RIGHT exchanged). If the two replies
start with the same action, the usual reply is executed; otherwise the reply whose first action has the
higher mean probability over the two calls is executed, the usual one on a tie. Each world keeps its own
conversation with the navigator, and both record the executed reply (mirrored in the mirrored world), so
the navigator never sees a reply that it did not act on. The evaluator names each call's image with a phrase
drawn from the episode's random stream; the mirrored call takes the usual call's phrase and no draw of its
own, so the usual world's prompts are those of the evaluation without the ensemble. Mode 'none' leaves the
evaluation unchanged.
Standard library only.
"""
import math
import re

PROTOCOL = 'streamvln-mirror-ensemble-v1'
DEFAULT_MODE = 'none'
MODES = ('none', 'mirror')
STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
MIRROR_ACTION = {STOP: STOP, FORWARD: FORWARD, LEFT: RIGHT, RIGHT: LEFT}
MIRROR_SYMBOL = {'STOP': 'STOP', '↑': '↑', '←': '→', '→': '←'}
SYMBOL = {STOP: 'STOP', FORWARD: '↑', LEFT: '←', RIGHT: '→'}
WORD = re.compile(r'\b(left|right)\b', re.IGNORECASE)
# 'right' as an adverb ('stop right there', 'wait right by the table', 'you are right next to the door')
# and 'left' as a verb ('the doorway you just left') keep their word; every other left and right swaps.
KEEP_AFTER = {'right': ('stop', 'wait', 'are', 'is'), 'left': ('just', 'have', 'has', 'had')}


def settings(mode):
    """Run parameters as they enter the run fingerprint; None when there is no ensemble."""
    if mode not in MODES:
        raise ValueError(f'invalid ensemble mode {mode!r}')
    if mode == DEFAULT_MODE:
        return None
    return {'protocol': PROTOCOL, 'mode': mode, 'rule': 'mean probability of the two first actions'}


def mirror_instruction(text):
    """The instruction for the mirrored world: left and right swapped, case kept."""
    def swap(match):
        word = match.group(1)
        before = re.findall(r'(\w+)\W*$', text[:match.start()])
        if before and before[0].lower() in KEEP_AFTER[word.lower()]:
            return word
        other = 'right' if word.lower() == 'left' else 'left'
        if word.isupper():
            return other.upper()
        return other.capitalize() if word[0].isupper() else other
    return WORD.sub(swap, text)


def mirror_logprobs(logprobs):
    """First-action log-probabilities of the mirrored call, keyed by the action in the real world."""
    return None if logprobs is None else {MIRROR_SYMBOL[symbol]: value for symbol, value in logprobs.items()}


def choose(usual, mirrored, usual_logprobs, mirrored_logprobs):
    """Which reply to execute: 'usual' or 'mirrored', and the two first actions' mean probabilities.

    usual and mirrored are the parsed replies (mirrored already mapped back), the log-probability dicts the
    first-action log-probabilities ({'STOP', '↑', '←', '→'}; the mirrored one already mapped back), or None.
    """
    first, other = (usual or [None])[0], (mirrored or [None])[0]
    if first is None and other is not None:
        return 'mirrored', None
    if first is None or other is None or first == other or usual_logprobs is None or mirrored_logprobs is None:
        return 'usual', None
    scores = {symbol: (math.exp(usual_logprobs[symbol]) + math.exp(mirrored_logprobs[symbol])) / 2
              for symbol in (SYMBOL[first], SYMBOL[other])}
    return ('mirrored' if scores[SYMBOL[other]] > scores[SYMBOL[first]] else 'usual'), scores


class MirrorEnsemble:
    def __init__(self, mode=DEFAULT_MODE):
        self.settings = settings(mode)
        self.begin_episode()

    @property
    def active(self):
        return self.settings is not None

    def config(self):
        return self.settings

    def begin_episode(self):
        self.calls, self.events = 0, []

    def review(self, step, usual, mirrored, usual_logprobs, mirrored_logprobs):
        """The reply to execute at this decision call and, if the two replies differ, an event to record."""
        self.calls += 1
        chosen, scores = choose(usual, mirrored, usual_logprobs, mirrored_logprobs)
        if list(usual) == list(mirrored):
            return usual, None
        event = {'step': step, 'decision': chosen, 'usual': list(usual), 'mirrored': list(mirrored),
                 'scores': scores}
        self.events.append(event)
        return (mirrored if chosen == 'mirrored' else usual), event

    def end_episode(self):
        if not self.active:
            return None
        return {'mode': self.settings['mode'], 'calls': self.calls,
                'differing_replies': len(self.events),
                'differing_first_actions': sum(e['usual'][:1] != e['mirrored'][:1] for e in self.events),
                'mirrored_chosen': sum(e['decision'] == 'mirrored' for e in self.events),
                'events': self.events}
