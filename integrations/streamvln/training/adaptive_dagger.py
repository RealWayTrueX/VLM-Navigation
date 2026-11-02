#!/usr/bin/env python3
"""The collector of the DL5 record: upstream's streamvln_dagger.py with the changes below, applied to its source when it
is loaded, so that the upstream checkout stays clean. Every change checks that its anchor occurs exactly once, so a
different upstream version fails at once instead of collecting something else.

- The mix: at every decision the expert acts with probability 1 - alpha^(t/T) (t steps so far, T the expert's action
  count of the episode), as Efficient-VLN's Adaptive DAgger, in place of a constant probability.
- The hand-over: upstream's tolerance for deviations is removed, so the navigator keeps exploring. A wrong STOP still
  hands over to the expert until the next reference waypoint.
- The labels: the expert's action at every visited state is recorded as expert_actions, next to the executed actions,
  and how many steps the expert drove as expert_steps.
- The keep rule: every rollout that ends within 0.5 m of the goal is kept, not only those with a detour.
"""
from pathlib import Path
import types

PATCHES = [
    ('        actions = [-1]\n',
     '        actions = [-1]\n        expert_actions = [-1]\n        expert_steps = 0\n'),
    ('                    from_expert = True if force_expert else random.random() < beta\n',
     '                    from_expert = True if force_expert else '
     'random.random() < 1.0 - self.args.adaptive_alpha ** (step_id / max(1, ref_actions_len))\n'),
    ('            error_not_toleranted = ((from_expert == False and action == 0 and metrics["distance_to_goal"] >= 3.0) '
     'or (accumulated_error/max(1,int(ref_actions_len/(len(ref_path)-1))) > 0.8) or accumulated_error > 12)\n',
     '            error_not_toleranted = (from_expert == False and action == 0 and metrics["distance_to_goal"] >= 3.0)\n'),
    ('            # update env\n            observation = env.step(action)\n',
     '            expert_action = action if force_episode_end or next_waypoint_id >= len(ref_path) '
     'else agent.get_next_action(ref_path[next_waypoint_id])\n'
     '            expert_action = action if expert_action is None else expert_action\n'
     '            expert_steps += int(action_source == "expert")\n'
     '            # update env\n            observation = env.step(action)\n'),
    ('            actions.append(action)\n',
     '            actions.append(action)\n            expert_actions.append(expert_action)\n'),
    ('            "actions": actions,\n',
     '            "actions": actions,\n            "expert_actions": expert_actions,\n'),
    ('        episode_save = metrics["distance_to_goal"] < MIDGOAL_RADIUS and (((not model_success) and '
     '(metrics["pl"] < RELATIVE_PATH_LENGTH_THRESHOLD)) or (metrics["pl"] < SUCCESS_RELATIVE_PATH_LENGTH_THRESHOLD))\n',
     '        episode_save = metrics["distance_to_goal"] < MIDGOAL_RADIUS\n'),
    ('            "accumulated_error": accumulated_error,\n',
     '            "accumulated_error": accumulated_error,\n            "expert_steps": expert_steps,\n'),
    ('                                  "accumulated_error": episode_dagger["metrics"]["accumulated_error"],\n',
     '                                  "accumulated_error": episode_dagger["metrics"]["accumulated_error"],\n'
     '                                  "expert_steps": episode_dagger["metrics"]["expert_steps"],\n'),
]


def patched_source(source):
    """Upstream's source with the changes applied; raises if an anchor does not occur exactly once."""
    for old, new in PATCHES:
        if source.count(old) != 1:
            raise ValueError(f'expected exactly one occurrence of {old.strip()[:70]!r}, found {source.count(old)}')
        source = source.replace(old, new)
    return source


def load_collector(upstream):
    """The changed StreamVLNDAggerCollector; upstream's folders must already be on sys.path."""
    path = Path(upstream) / 'streamvln' / 'streamvln_dagger.py'
    module = types.ModuleType('streamvln_dagger_adaptive')
    module.__file__ = str(path)
    exec(compile(patched_source(path.read_text()), str(path), 'exec'), module.__dict__)
    return module.StreamVLNDAggerCollector
