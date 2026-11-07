#!/usr/bin/env python3
"""Look-back stopping for the frozen StreamVLN evaluator (SV2 record).

Changes only where the agent stops. 'retreat' and 'judge' act at the executed STOP: the
agent returns along its own path to an earlier pose and stops there. 'retreat' returns to
the latest pose at least d metres of path back; 'judge' returns to the keyframe that the
verifier service's judge picks in both presentation orders, among keyframes at most W
metres back. 'early' acts at every decision call: the agent stops as soon as the
probability of STOP as the chunk's first action exceeds theta. A return turns around in
place and replays the agent's own actions in reverse order, left and right swapped, and
skips forward actions that did not move it, so it uses only the agent's own action and
pose record. The true distance to the goal is recorded for analysis only and never sent
to the service. Mode 'none' leaves the evaluation unchanged. Standard library only (the
client needs Pillow and NumPy to encode images).
"""
import math

PROTOCOL = 'streamvln-lookback-v1'
DEFAULT_MODE = 'none'
MODES = ('none', 'retreat', 'early', 'judge')
JUDGE_TAU = 0.90  # V-JEPA similarity above which a candidate keyframe is dropped
JUDGE_MAX_CANDIDATES = 3
STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
TURN_AROUND = (LEFT,) * 12  # 12 turns of 15 degrees
BLOCKED_M = 0.025  # a forward action that moved less than this was blocked


def path_back(positions):
    """Path length from each recorded position to the last one."""
    back = [0.0] * len(positions)
    for index in range(len(positions) - 2, -1, -1):
        back[index] = back[index + 1] + math.dist(positions[index], positions[index + 1])
    return back


def retreat_target(positions, distance):
    """Latest step whose path length to the last position is at least `distance`, or None."""
    back = path_back(positions)
    reached = [step for step, length in enumerate(back[:-1]) if length >= distance - 1e-9]
    return reached[-1] if reached else None


def settings(mode, distance=1.0, threshold=0.2, window=2.0):
    """Run parameters as they enter the run fingerprint; None when look-back is off."""
    if mode not in MODES:
        raise ValueError(f'invalid look-back mode {mode!r}')
    if mode == DEFAULT_MODE:
        return None
    value = {'protocol': PROTOCOL, 'mode': mode}
    if mode == 'retreat':
        value['distance'] = float(distance)
    elif mode == 'early':
        value['threshold'] = float(threshold)
    else:
        value.update(window=float(window), tau=JUDGE_TAU, max_candidates=JUDGE_MAX_CANDIDATES)
    return value


def return_actions(actions, positions, target):
    """Actions from the last pose back to the pose of step `target` (positions[i] is the pose before actions[i])."""
    if not 0 <= target < len(actions) or len(positions) != len(actions) + 1:
        raise ValueError(f'invalid return target {target} for {len(actions)} actions')
    swap = {FORWARD: FORWARD, LEFT: RIGHT, RIGHT: LEFT}
    moves = []
    for step in range(len(actions) - 1, target - 1, -1):
        action = actions[step]
        if action == FORWARD and math.dist(positions[step], positions[step + 1]) < BLOCKED_M:
            continue
        if action in swap:
            moves.append(swap[action])
    return list(TURN_AROUND) + moves


class Lookback:
    """Per-process look-back; one episode at a time."""

    def __init__(self, mode=DEFAULT_MODE, client=None, distance=1.0, threshold=0.2, window=2.0, max_steps=500):
        self.settings = settings(mode, distance, threshold, window)
        if mode == 'judge' and client is None:
            raise ValueError("look-back mode 'judge' needs a verifier client")
        self.mode, self.client = mode, client
        self.distance, self.threshold, self.window = float(distance), float(threshold), float(window)
        self.tau, self.max_candidates, self.max_steps = JUDGE_TAU, JUDGE_MAX_CANDIDATES, int(max_steps)
        self.episode_key = None
        self.plan = []

    @property
    def active(self):
        return self.mode != 'none'

    @property
    def uses_service(self):
        return self.mode == 'judge'

    def config(self):
        return self.settings or {'mode': DEFAULT_MODE}

    def begin_episode(self, episode_key, instruction):
        self.episode_key, self.event, self.plan, self.keyframes = episode_key, None, [], []
        if self.uses_service:
            self.client.request('begin_episode', episode_key=episode_key, instruction=instruction,
                                mode='jepa', variant='lookback')

    def add_keyframe(self, step, rgb):
        if self.uses_service:
            from verifier_protocol import encode_image
            self.keyframes.append(int(step))
            self.client.request('add_keyframe', episode_key=self.episode_key, step=int(step), image=encode_image(rgb))

    def early_stop(self, step, first_action_logprobs, goal_distance, policy_action):
        """The event record if the agent stops at this decision call (mode 'early'), else None."""
        if self.mode != 'early' or self.event is not None or not first_action_logprobs:
            return None
        probability = math.exp(first_action_logprobs.get('STOP', float('-inf')))
        if probability <= self.threshold:
            return None
        self.event = {'step': int(step), 'trigger': 'early', 'stop_probability': probability,
                      'policy_action': int(policy_action), 'goal_distance_at_trigger_m': float(goal_distance)}
        return self.event

    def review_stop(self, step, rgb, actions, positions, goal_distance):
        """(actions to execute before the final STOP, new event or None) when the agent executes STOP."""
        if self.mode not in ('retreat', 'judge') or self.event is not None:
            return [], None
        event = {'step': int(step), 'trigger': 'stop', 'goal_distance_at_trigger_m': float(goal_distance),
                 'target_step': None}
        if self.mode == 'retreat':
            event['target_step'] = retreat_target(positions, self.distance)
        else:
            back = path_back(positions)
            candidates = [s for s in reversed(self.keyframes) if s < step and back[s] <= self.window + 1e-9]
            if candidates:
                from verifier_protocol import encode_image
                reply = self.client.request('lookback', episode_key=self.episode_key, step=int(step),
                                            image=encode_image(rgb), candidates=candidates, tau=self.tau,
                                            max_candidates=self.max_candidates)
                event.update(target_step=reply.get('chosen_step'), shown_steps=reply.get('shown_steps'),
                             answers=reply.get('answers'), judge_seconds=reply.get('seconds'))
            event['candidates'] = candidates
        plan = []
        if event['target_step'] is not None:
            plan = return_actions(actions, positions, event['target_step'])
            if step + len(plan) + 1 > self.max_steps:
                event['skipped'] = 'step_limit'
                plan = []
        event['return_actions'] = len(plan)
        if plan:
            event['target_position'] = list(positions[event['target_step']])
        self.event, self.plan = event, plan
        return list(plan), event

    def landed(self, position, goal_distance):
        """Record where a return ended (analysis only)."""
        if self.event is not None and self.event.get('return_actions'):
            target = self.event['target_position']
            self.event.update(landing_position=list(position), landing_error_m=math.dist(position, target),
                              goal_distance_at_landing_m=float(goal_distance))

    def end_episode(self):
        """Per-episode summary for the episode record; also frees the service's episode state."""
        if not self.active:
            return None
        if self.uses_service:
            self.client.request('end_episode', episode_key=self.episode_key)
        return {'mode': self.mode, 'event': self.event}
