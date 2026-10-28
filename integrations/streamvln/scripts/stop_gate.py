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
the evaluation unchanged. Standard library only (the client needs Pillow and NumPy to
encode images).
"""
PROTOCOL = 'streamvln-stop-gate-v1'
DEFAULT_MODE = 'none'
MODES = ('none', 'recent', 'jepa')
VARIANTS = ('checklist', 'arrival_only', 'current_only')
UNRESOLVED_POLICIES = ('reject', 'accept')
STOP = 0
MOVES = (1, 2, 3)  # forward 0.25 m, turn left 15 deg, turn right 15 deg


def fallback_action(move_logprobs):
    """The most probable movement action given {action: logprob}; forward if nothing is known."""
    known = {action: value for action, value in (move_logprobs or {}).items() if action in MOVES}
    if not known:
        return MOVES[0]
    return max(MOVES, key=lambda action: known.get(action, float('-inf')))


class StopGate:
    """Per-process gate; one episode at a time."""

    def __init__(self, mode=DEFAULT_MODE, client=None, suppress_steps=8, max_rejections=2, tau=0.95,
                 unresolved='reject', variant='checklist', capacity=64, budget=2):
        if mode not in MODES or variant not in VARIANTS or unresolved not in UNRESOLVED_POLICIES:
            raise ValueError(f'invalid gate settings: {mode}, {variant}, {unresolved}')
        if mode != 'none' and client is None:
            raise ValueError('an active gate needs a verifier client')
        self.mode, self.client, self.variant = mode, client, variant
        self.suppress_steps, self.max_rejections = int(suppress_steps), int(max_rejections)
        self.tau, self.unresolved = float(tau), unresolved
        self.capacity, self.budget = int(capacity), int(budget)
        self.episode_key = None

    @property
    def active(self):
        return self.mode != 'none'

    def config(self):
        return {'protocol': PROTOCOL, 'mode': self.mode, 'variant': self.variant,
                'suppress_steps': self.suppress_steps, 'max_rejections': self.max_rejections,
                'tau': self.tau, 'unresolved': self.unresolved, 'capacity': self.capacity, 'budget': self.budget}

    def begin_episode(self, episode_key, instruction):
        self.episode_key, self.events = episode_key, []
        self.rejections, self.masked_until = 0, -1
        self.conditions = None
        if self.active:
            reply = self.client.request('begin_episode', episode_key=episode_key, instruction=instruction,
                                        mode=self.mode, variant=self.variant, capacity=self.capacity)
            self.conditions = reply['conditions']

    def add_keyframe(self, step, rgb):
        if self.active:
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
        self.client.request('end_episode', episode_key=self.episode_key)
        decisions = [event['decision'] for event in self.events]
        return {'mode': self.mode, 'variant': self.variant, 'conditions': self.conditions,
                'proposed_stops': len(decisions) - decisions.count('masked'), 'rejected': self.rejections,
                'accepted': decisions.count('accept'), 'masked': decisions.count('masked'),
                'verifier_calls': sum(event['reason'] == 'verifier' for event in self.events),
                'events': self.events}
