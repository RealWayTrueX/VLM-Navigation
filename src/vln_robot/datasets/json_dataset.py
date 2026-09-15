"""Load the project's schema_version=1 episode interchange format."""
import copy
import json
import math
import os
from pathlib import Path
import re
from typing import List
from urllib.parse import urlparse
from ..contracts import Episode

_ENV_PATTERN = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')


def expand_environment(value: str) -> str:
    def replace(match):
        name = match.group(1)
        if name not in os.environ:
            raise ValueError('Required environment variable is not set: ' + name)
        return os.environ[name]
    return _ENV_PATTERN.sub(replace, value)


def validate_episodes(episodes: List[Episode]) -> List[Episode]:
    if not episodes:
        raise ValueError('Dataset must contain at least one episode')
    seen = set()
    for episode in episodes:
        if not isinstance(episode, Episode):
            raise TypeError('Dataset.load() must return Episode objects')
        for name in ('episode_id', 'scene_id', 'instruction'):
            value = getattr(episode, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError('Episode ' + name + ' must be a nonempty string')
        if episode.episode_id in seen:
            raise ValueError('Duplicate episode_id: ' + episode.episode_id)
        seen.add(episode.episode_id)
        if not isinstance(episode.reference, dict) or not isinstance(episode.metadata, dict):
            raise ValueError('Episode reference and metadata must be objects')
        for name, lengths in (('start_position', (2, 3)), ('start_rotation', (4,))):
            value = getattr(episode, name)
            if value is not None and (not isinstance(value, list) or len(value) not in lengths or
                any(isinstance(item, bool) or not isinstance(item, (int, float)) or
                    not math.isfinite(item) for item in value)):
                raise ValueError('Invalid finite coordinate list: ' + name)
    return episodes


class JsonDataset:
    def __init__(self, path: str):
        self.path = Path(path)

    def load(self) -> List[Episode]:
        document = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(document, dict) or type(document.get('schema_version')) is not int or document['schema_version'] != 1:
            raise ValueError('JSON dataset requires schema_version=1')
        if not isinstance(document.get('episodes'), list):
            raise ValueError('JSON dataset episodes must be a list')
        episodes = []
        for row in document['episodes']:
            if not isinstance(row, dict):
                raise ValueError('Each JSON episode must be an object')
            values = copy.deepcopy(row)
            if isinstance(values.get('scene_id'), str):
                scene = expand_environment(values['scene_id'])
                # Logical names stay names. Scene file references are anchored
                # to this dataset file, never to the caller's current directory.
                is_file_reference = ('/' in scene or '\\' in scene or
                                     scene.endswith(('.glb', '.gltf', '.ply', '.obj')))
                if is_file_reference and not Path(scene).is_absolute() and not urlparse(scene).scheme:
                    scene = str((self.path.resolve().parent / scene).resolve())
                values['scene_id'] = scene
            episodes.append(Episode(**values))
        return validate_episodes(episodes)
