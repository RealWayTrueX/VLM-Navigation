"""A deterministic synthetic 2D grid; this is not a 3D or R2R benchmark."""
import math
from typing import List, Optional
from ..contracts import Action, Episode, Observation, Transition


class GridBackend:
    synthetic = True
    benchmark = False
    _HEADINGS = ('north', 'east', 'south', 'west')
    _DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))

    def __init__(self, layout: Optional[List[str]] = None, default_start=None,
                 goal_position=None, default_heading: str = 'east'):
        self.layout = layout or ['#######', '#.....#', '#.....#', '#.....#', '#######']
        if (not isinstance(self.layout, list) or not self.layout or
            any(not isinstance(row, str) or len(row) != len(self.layout[0]) for row in self.layout) or
            not self.layout[0] or any(cell not in '.#' for row in self.layout for cell in row)):
            raise ValueError('Grid layout must be nonempty equal-width rows containing only . and #')
        if default_heading not in self._HEADINGS:
            raise ValueError('Unknown grid heading: ' + str(default_heading))
        self.default_heading = self._HEADINGS.index(default_heading)
        self.default_start = default_start or [1, 1]
        self.default_goal = goal_position or [len(self.layout[0]) - 2, len(self.layout) - 2]
        self.closed = False
        self.active = False
        self._ended = True

    @staticmethod
    def _cell(position):
        if not isinstance(position, (list, tuple)) or len(position) not in (2, 3):
            raise ValueError('Grid position needs [x,y] or a synthetic [x,height,z] projection')
        values = [position[0], position[-1]]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError('Grid coordinates must be finite numbers')
        return [int(round(value)) for value in values]

    def _blocked(self, cell):
        x, y = cell
        return y < 0 or y >= len(self.layout) or x < 0 or x >= len(self.layout[0]) or self.layout[y][x] == '#'

    def _observation(self):
        dx, dy = self._DELTAS[self.heading]
        x, y = self.position
        # Occupancy contains only walls, never a goal marker/reference field.
        occupancy = [[int(self._blocked([x + ox, y + oy])) for ox in (-1, 0, 1)] for oy in (-1, 0, 1)]
        return Observation(sensors={'position': list(self.position),
                           'heading': self._HEADINGS[self.heading],
                           'local_occupancy': occupancy,
                           'front_blocked': self._blocked([x + dx, y + dy])}, step=self.steps)

    def reset(self, episode: Episode, seed: int) -> Observation:
        if self.closed:
            raise RuntimeError('Cannot reset a closed grid backend')
        self.active, self._ended = False, True
        self.position = self._cell(episode.start_position or self.default_start)
        goal = episode.reference.get('goal_position')
        if goal is None and episode.reference.get('goals'):
            goal = episode.reference['goals'][0]['position']
        self.goal = self._cell(goal if goal is not None else self.default_goal)
        if self._blocked(self.position) or self._blocked(self.goal):
            raise ValueError('Grid start/goal is outside free grid cells; R2R coordinates are not a real 3D simulation')
        self.heading = self.default_heading
        if episode.start_rotation is not None:
            x, y, z, w = episode.start_rotation
            yaw = math.atan2(2 * (w * y + x * z), 1 - 2 * (y * y + z * z))
            self.heading = int(round(-yaw / (math.pi / 2))) % 4
        self.steps = self.distance = self.collisions = 0
        self.stopped = False
        self.termination_reason = None
        self.reached_goal = self.position == self.goal
        self.active = True
        self._ended = False
        return self._observation()

    def step(self, action: Action) -> Transition:
        if not self.active or self.stopped or self._ended:
            raise RuntimeError('Grid needs an active episode before stepping')
        action = Action(action)
        if action == Action.STOP:
            self.stopped = True
        elif action == Action.LEFT:
            self.heading = (self.heading - 1) % 4
        elif action == Action.RIGHT:
            self.heading = (self.heading + 1) % 4
        else:
            dx, dy = self._DELTAS[self.heading]
            target = [self.position[0] + dx, self.position[1] + dy]
            if self._blocked(target):
                self.collisions += 1
            else:
                self.position = target
                self.distance += 1
        self.steps += 1
        self.reached_goal = self.reached_goal or self.position == self.goal
        return Transition(self._observation(), terminated=self.stopped,
                          info={'synthetic': True, 'benchmark': False})

    def metrics(self):
        if not self.active:
            return {}
        return {'success': bool(self.stopped and self.position == self.goal),
                'reached_goal': self.reached_goal,
                'distance_to_goal': sum(abs(a - b) for a, b in zip(self.position, self.goal)),
                'path_length': self.distance, 'collisions': self.collisions,
                'termination_reason': self.termination_reason,
                'synthetic': True, 'benchmark': False}

    def end_episode(self, reason):
        self.termination_reason = reason
        # Keep completed-episode metrics available until reset/close.
        self.stopped = getattr(self, 'stopped', False) or reason == 'stop'
        self._ended = True

    def close(self):
        self.closed = True
        self.active = False
