"""Small shared contracts; optional integrations must not add imports here."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol


class Action(str, Enum):
    STOP = 'stop'
    FORWARD = 'forward'
    LEFT = 'left'
    RIGHT = 'right'


@dataclass
class Episode:
    episode_id: str
    scene_id: str
    instruction: str
    start_position: Optional[List[float]] = None
    start_rotation: Optional[List[float]] = None  # Quaternion in x, y, z, w order.
    reference: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    """The policy's task view deliberately excludes scene IDs and answer data."""
    episode_id: str
    instruction: str


@dataclass
class Observation:
    """Backend reset returns step 0; each action, including STOP, adds one."""
    sensors: Dict[str, Any]
    step: int = 0


@dataclass
class Transition:
    observation: Observation
    terminated: bool = False
    truncated: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class Dataset(Protocol):
    def load(self) -> List[Episode]: ...


class Backend(Protocol):
    """Synchronous actions with an optional ``end_episode(reason)`` hook.

    If provided, the hook is called once per attempted episode, before metrics
    on normal completion, or during cleanup after an error/interruption. Reasons
    are stop, backend_terminated, backend_truncated, max_steps, technical_error,
    and interrupted. It must tolerate a failed/partial reset and must not execute
    an additional navigation action. ``close`` still releases run-wide resources.
    """
    def reset(self, episode: Episode, seed: int) -> Observation: ...
    def step(self, action: Action) -> Transition: ...
    def metrics(self) -> Dict[str, Any]: ...
    def close(self) -> None: ...


class Policy(Protocol):
    def reset(self, task: Task, seed: int) -> None: ...
    def act(self, observation: Observation) -> Action: ...
    def close(self) -> None: ...
