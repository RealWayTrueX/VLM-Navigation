#!/usr/bin/env python3
"""Stop-verification gate for the frozen StreamVLN evaluator (SV record).

When the navigator's next action is STOP, the gate asks the verifier service
(verifier_server, over verifier_protocol) whether to accept it. A rejected stop is
replaced by the navigator's most probable non-STOP action at that decision, STOP is
masked out of the navigator's generation for the next N steps, and at most R stops per
episode are rejected; the next proposed stop is then accepted without asking. A STOP that
still occurs while STOP is masked (the official invalid-output rule, or STOP spelled by
other tokens) is replaced the same way without asking the verifier and does not count
towards R. The navigator's dialogue history keeps what it generated; only the executed
action changes. The true distance to the goal at each proposed stop is recorded for
analysis only and never sent to the verifier. Mode 'none' disables the gate and leaves
the evaluation unchanged. Mode 'probe' (SV2 record, extension 4) needs no service: the judge
is a linear probe on the navigator's hidden state at each decision call (one probe per house,
fitted without that house), a proposed stop is rejected when its score is below the probe's
threshold, and while STOP is masked the agent stops at the first decision call whose score
exceeds a high threshold. Standard library only, except NumPy for the probe (the client needs
Pillow and NumPy to encode images).
"""
import hashlib
import json
import math

PROTOCOL = 'streamvln-stop-gate-v1'
DEFAULT_MODE = 'none'
MODES = ('none', 'recent', 'jepa', 'probe')
VARIANTS = ('checklist', 'arrival_only', 'current_only')
UNRESOLVED_POLICIES = ('reject', 'accept')
STOP = 0
MOVES = (1, 2, 3)  # forward 0.25 m, turn left 15 deg, turn right 15 deg


def load_probe(path):
    """{'houses': {scene id: (w, b, tau)}, 'layer': int, 'sha256': str} from export_probe_gate.py's npz."""
    import numpy as np
    from pathlib import Path
    raw = Path(path).read_bytes()
    with np.load(path, allow_pickle=False) as data:
        houses = {str(h): (data['w'][i].astype(np.float32), float(data['b'][i]), float(data['tau'][i]))
                  for i, h in enumerate(data['houses'])}
        layer = int(data['layer'])
    return {'houses': houses, 'layer': layer, 'sha256': hashlib.sha256(raw).hexdigest()}


def fallback_action(move_logprobs):
    """The most probable movement action given {action: logprob}; forward if nothing is known."""
    known = {action: value for action, value in (move_logprobs or {}).items() if action in MOVES}
    if not known:
        return MOVES[0]
    return max(MOVES, key=lambda action: known.get(action, float('-inf')))


class StopGate:
    """Per-process gate; one episode at a time."""

    def __init__(self, mode=DEFAULT_MODE, client=None, suppress_steps=8, max_rejections=2, tau=0.95,
                 unresolved='reject', variant='checklist', capacity=64, budget=2, probe_path=None, probe_high=0.9):
        if mode not in MODES or variant not in VARIANTS or unresolved not in UNRESOLVED_POLICIES:
            raise ValueError(f'invalid gate settings: {mode}, {variant}, {unresolved}')
        if mode in ('recent', 'jepa') and client is None:
            raise ValueError('an active gate needs a verifier client')
        self.probe, self.probe_high = None, float(probe_high)
        if mode == 'probe':
            if not probe_path:
                raise ValueError("mode 'probe' needs the probe file (VLN_PROBE_GATE)")
            self.probe = load_probe(probe_path)
        self.mode, self.client, self.variant = mode, client, variant
        self.suppress_steps, self.max_rejections = int(suppress_steps), int(max_rejections)
        self.tau, self.unresolved = float(tau), unresolved
        self.capacity, self.budget = int(capacity), int(budget)
        self.episode_key = None

    @property
    def active(self):
        return self.mode != 'none'

    def config(self):
        config = {'protocol': PROTOCOL, 'mode': self.mode, 'variant': self.variant,
                  'suppress_steps': self.suppress_steps, 'max_rejections': self.max_rejections,
                  'tau': self.tau, 'unresolved': self.unresolved, 'capacity': self.capacity, 'budget': self.budget}
        if self.probe:
            config.update(probe_sha256=self.probe['sha256'], probe_layer=self.probe['layer'],
                          probe_high=self.probe_high)
        return config

    def begin_episode(self, episode_key, instruction):
        self.episode_key, self.events = episode_key, []
        self.rejections, self.masked_until = 0, -1
        self.conditions = None
        self.score = None
        if self.probe:
            self.house = json.loads(episode_key)[2]
            self.w, self.b, self.probe_tau = self.probe['houses'][self.house]
        elif self.active:
            reply = self.client.request('begin_episode', episode_key=episode_key, instruction=instruction,
                                        mode=self.mode, variant=self.variant, capacity=self.capacity)
            self.conditions = reply['conditions']

    def observe(self, step, hidden):
        """Probe score of a decision call from its hidden state (None if it was not kept)."""
        if self.probe:
            self.score = None if hidden is None else 1.0 / (1.0 + math.exp(-(float(hidden @ self.w) + self.b)))

    def probe_stop(self, step):
        """While STOP is masked after a rejection: the event of stopping here if the score is high, else None."""
        if not (self.probe and self.stop_masked(step) and self.score is not None and self.score > self.probe_high):
            return None
        event = {'step': int(step), 'decision': 'probe_stop', 'reason': 'probe_high', 'score': self.score,
                 'probe_high': self.probe_high, 'rejections_before': self.rejections}
        self.events.append(event)
        return event

    def add_keyframe(self, step, rgb):
        if self.mode in ('recent', 'jepa'):
            from verifier_protocol import encode_image
            self.client.request('add_keyframe', episode_key=self.episode_key, step=int(step), image=encode_image(rgb))

    def stop_masked(self, step):
        """True while STOP must be kept out of the navigator's generation."""
        return self.active and step < self.masked_until

    def review_stop(self, step, rgb, move_logprobs, goal_distance):
        """Action to execute instead of a proposed STOP (STOP itself if accepted) and the event record."""
        event = {'step': int(step), 'goal_distance_m': float(goal_distance), 'rejections_before': self.rejections}
        if not self.active:
            return STOP, None
        if self.stop_masked(step):
            action = fallback_action(move_logprobs)
            event.update(decision='masked', reason='stop_masked', fallback_action=action,
                         move_logprobs=move_logprobs, masked_until_step=self.masked_until)
            self.events.append(event)
            return action, event
        if self.rejections >= self.max_rejections:
            event.update(decision='accept', reason='rejection_cap')
        elif self.probe:
            reject = self.score is not None and self.score < self.probe_tau
            event.update(decision='reject' if reject else 'accept', reason='probe', score=self.score,
                         probe_tau=self.probe_tau)
        else:
            from verifier_protocol import encode_image
            reply = self.client.request('verify', episode_key=self.episode_key, step=int(step),
                                        image=encode_image(rgb), budget=self.budget, tau=self.tau,
                                        unresolved=self.unresolved)
            event.update(decision=reply['decision'], reason='verifier', stage=reply['stage'],
                         evidence_steps=reply['evidence_steps'],
                         unresolved_policy_applied=bool(reply.get('unresolved_policy_applied')),
                         stage1={key: reply['stage1'][key] for key in ('states', 'arrival', 'decision', 'parsed')},
                         stage2=({key: reply['stage2'][key] for key in ('states', 'arrival', 'decision', 'parsed')}
                                 if 'stage2' in reply else None),
                         verifier_seconds=reply.get('seconds'))
        if event['decision'] == 'accept':
            self.events.append(event)
            return STOP, event
        self.rejections += 1
        action = fallback_action(move_logprobs)
        self.masked_until = step + 1 + self.suppress_steps
        event.update(fallback_action=action, move_logprobs=move_logprobs, masked_until_step=self.masked_until)
        self.events.append(event)
        return action, event

    def end_episode(self):
        """Per-episode summary for the episode record; also frees the service's episode state."""
        if not self.active:
            return None
        if not self.probe:
            self.client.request('end_episode', episode_key=self.episode_key)
        decisions = [event['decision'] for event in self.events]
        return {'mode': self.mode, 'variant': self.variant, 'conditions': self.conditions,
                'proposed_stops': len(decisions) - decisions.count('masked'), 'rejected': self.rejections,
                'accepted': decisions.count('accept'), 'masked': decisions.count('masked'),
                'verifier_calls': sum(event['reason'] == 'verifier' for event in self.events),
                'events': self.events}
