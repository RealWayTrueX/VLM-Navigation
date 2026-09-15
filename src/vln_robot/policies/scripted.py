"""A deterministic action sequence for interface and simulator smoke tests."""
from typing import Dict, List, Optional
from ..contracts import Action, Observation, Task


class ScriptedPolicy:
    def __init__(self, actions: Optional[List[str]] = None, repeat: bool = False,
                 actions_by_episode: Optional[Dict[str, List[str]]] = None):
        if type(repeat) is not bool:
            raise ValueError('repeat must be a boolean')
        self.actions = [Action(action) for action in (actions if actions is not None else ['stop'])]
        self.actions_by_episode = {str(key): [Action(action) for action in values]
                                   for key, values in (actions_by_episode or {}).items()}
        self.repeat = repeat
        self.closed = False
        self.last_diagnostics = {}

    def reset(self, task: Task, seed: int):
        if self.closed:
            raise RuntimeError('Cannot reset a closed policy')
        self.sequence = self.actions_by_episode.get(task.episode_id, self.actions)
        self.index = 0
        self.last_diagnostics = {'policy': 'scripted', 'seed': seed}

    def act(self, observation: Observation) -> Action:
        if self.index >= len(self.sequence):
            if self.repeat and self.sequence:
                self.index = 0
            else:
                self.last_diagnostics = {'sequence_exhausted': True}
                return Action.STOP
        action = self.sequence[self.index]
        self.last_diagnostics = {'script_index': self.index, 'sequence_exhausted': False}
        self.index += 1
        return action

    def close(self):
        self.closed = True
