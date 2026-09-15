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
    def reset(self, episode: Episode, seed: int) -> Observation: ...
    def step(self, action: Action) -> Transition: ...
    def metrics(self) -> Dict[str, Any]: ...
    def close(self) -> None: ...


class Policy(Protocol):
    def reset(self, task: Task, seed: int) -> None: ...
    def act(self, observation: Observation) -> Action: ...
    def close(self) -> None: ...
