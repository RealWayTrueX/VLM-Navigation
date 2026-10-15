"""Dependency-free, single-goal reader for the pinned LangMap release.

This is an annotation adapter, not a Habitat evaluator. Goal positions and
target IDs stay in Episode.reference; policies receive only Task. Sequential
episodes are counted but are never flattened into independent tasks.

Instruction templates and task exclusions follow bo-miao/LangMap commit
3f2cd6e37a7f06818f515b480b0e81293a8269af (MIT; see
integrations/langmap/UPSTREAM_LICENSE.txt). Description length is explicit,
unlike the upstream loader which infers it from the number of selected levels.
"""
import copy
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import re

from ..contracts import Episode
from ._langmap_exclusions import EXCLUDED_TASK_IDS
from .json_dataset import validate_episodes


NAVIGATION_TYPES = ('instance', 'region', 'room', 'object')
UPSTREAM_COMMIT = '3f2cd6e37a7f06818f515b480b0e81293a8269af'
DATASET_REVISION = 'b6683a38d5ed441114cd62bc6426948b3d07a53f'
TIE_NOTE = ", 'Tie: A & B' means the area spans both rooms A and B"


def _selection(values, allowed, name):
    if values is None:
        return None
    if not isinstance(values, (list, tuple)) or not values or any(
            not isinstance(value, str) or not value for value in values):
        raise ValueError(name + ' must be a nonempty list of strings')
    if len(set(values)) != len(values):
        raise ValueError(name + ' contains duplicates')
    if allowed is not None and set(values) - set(allowed):
        raise ValueError('Unknown ' + name + ': ' + str(sorted(set(values) - set(allowed))))
    return set(values)


def _vector(value, count):
    return (isinstance(value, list) and len(value) == count and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        for x in value))


def _instruction(row, nav_type, goals, regions, description):
    if nav_type == 'instance':
        goal = goals[row['instance_id']]
        text = goal['annot_unique_' + description + '_description']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Missing instance description')
        return 'Find the ' + text
    category = row['object_category']
    if not isinstance(category, str) or not category.strip():
        raise ValueError('Missing object category')
    if nav_type == 'object':
        return f'Find the {category}.'
    if nav_type == 'room':
        room = row['room_name']
        return f'Find the {category} in the {room}' + (TIE_NOTE if 'tie:' in room.lower() else '')
    region = regions[row['region_id']]
    room = region.get('region_category', 'region').lower()
    text = region[description + '_description']
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Missing region description')
    return f'Find the {category} in the {room} that has {text}' + (
        TIE_NOTE if 'tie:' in room.lower() or 'tie:' in text.lower() else '')


def _goal_positions(target_ids, goals):
    """Follow the official viewpoint expansion and object-centre fallback."""
    result = []
    for object_id in target_ids:
        goal = goals[object_id]
        viewpoints = goal.get('view_points', [])
        positions = [vp.get('agent_state', {}).get('position') for vp in viewpoints] if viewpoints else [goal['position']]
        for position in positions:
            if position is None:
                continue
            if not _vector(position, 3):
                raise ValueError('Invalid finite goal position')
            # radius=1.0 is the upstream NavigationGoal field, NOT the success
            # threshold. The pinned evaluator scores geodesic distance <0.25 m.
            result.append({'position': list(position), 'radius': 1.0})
    return result


class LangMapDataset:
    def __init__(self, path, scenes_root, *, navigation_types=None,
                 description='concise', scenes=None, episode_ids=None):
        if not scenes_root:
            raise ValueError('LangMap requires explicit scenes_root (HM3D val directory)')
        self.path = Path(path).expanduser().resolve()
        self.scenes_root = Path(scenes_root).expanduser().resolve()
        self.navigation_types = _selection(navigation_types, NAVIGATION_TYPES, 'navigation_types')
        self.scenes = _selection(scenes, None, 'scenes')
        self.episode_ids = _selection(episode_ids, None, 'episode_ids')
        if description not in ('concise', 'detailed'):
            raise ValueError('description must be concise or detailed')
        self.description = description
        self.load_report = None

    def load(self):
        files = sorted(self.path.glob('*.json.gz')) if self.path.is_dir() else [self.path]
        if not files or any(not p.is_file() or not p.name.endswith('.json.gz') for p in files):
            raise ValueError('LangMap path must contain per-scene *.json.gz annotations')
        available = {p.name[:-8] for p in files}
        if self.scenes is not None and self.scenes - available:
            raise ValueError('Requested scenes have no annotations: ' + str(sorted(self.scenes - available)))
        report = {'upstream_commit': UPSTREAM_COMMIT, 'description': self.description,
                  'source_files': [], 'raw_single_goal_tasks': 0, 'sequence_episodes_not_loaded': 0,
                  'excluded_tasks': [], 'skipped_tasks': [], 'filtered_tasks': 0}
        episodes = []
        selected_ids = set()
        for path in files:
            scene_name = path.name[:-8]
            if self.scenes is not None and scene_name not in self.scenes:
                continue
            if not re.fullmatch(r'[0-9]{5}-[A-Za-z0-9]+', scene_name):
                raise ValueError('Invalid HM3D scene annotation name: ' + path.name)
            scene_hash = scene_name.split('-', 1)[1]
            scene_path = (self.scenes_root / scene_name / (scene_hash + '.basis.glb')).resolve()
            if not scene_path.is_relative_to(self.scenes_root):
                raise ValueError('Scene path escapes scenes_root')
            report['source_files'].append({'name': path.name, 'bytes': path.stat().st_size,
                                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                document = json.load(stream)
            if not isinstance(document, dict) or not isinstance(document.get('goals'), list) or not isinstance(document.get('region_annotation'), dict):
                raise ValueError('Invalid LangMap scene document: ' + path.name)
            goals = {goal['object_id']: goal for goal in document['goals']}
            if len(goals) != len(document['goals']):
                raise ValueError('Duplicate goal object_id: ' + path.name)
            report['sequence_episodes_not_loaded'] += len(document.get('episode_by_sequence', []))
            source_ids = set()
            for nav_type in NAVIGATION_TYPES:
                rows = document.get('episodes_by_' + nav_type + '_level')
                if not isinstance(rows, list):
                    raise ValueError('Missing single-goal episode list: ' + nav_type)
                report['raw_single_goal_tasks'] += len(rows)
                for row in rows:
                    episode_id = f"{scene_name}_{nav_type}_{row['episode_id']}"
                    if episode_id in source_ids:
                        raise ValueError('Duplicate source episode_id: ' + episode_id)
                    source_ids.add(episode_id)
                    if episode_id in EXCLUDED_TASK_IDS:
                        report['excluded_tasks'].append(episode_id)
                        continue
                    if ((self.navigation_types is not None and nav_type not in self.navigation_types) or
                            (self.episode_ids is not None and episode_id not in self.episode_ids)):
                        report['filtered_tasks'] += 1
                        continue
                    try:
                        start, rotation = row['start_position'], row['start_rotation']
                        if not _vector(start, 3) or not _vector(rotation, 4):
                            report['skipped_tasks'].append({'episode_id': episode_id, 'reason': 'invalid_pose'})
                            continue
                        if abs(math.sqrt(sum(x*x for x in rotation)) - 1) > 0.1:
                            report['skipped_tasks'].append({'episode_id': episode_id, 'reason': 'invalid_rotation_norm'})
                            continue
                        target_ids = row['target_object_ids']
                        if not isinstance(target_ids, list) or any(not isinstance(x, str) for x in target_ids):
                            raise ValueError('Invalid target_object_ids')
                        targets = _goal_positions(target_ids, goals)
                        if not targets:
                            report['skipped_tasks'].append({'episode_id': episode_id, 'reason': 'no_goals'})
                            continue
                        instruction = _instruction(row, nav_type, goals, document['region_annotation'], self.description)
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f'{path.name}: {episode_id}: {exc}') from exc
                    episodes.append(Episode(
                        episode_id=episode_id, scene_id=str(scene_path), instruction=instruction,
                        start_position=list(start), start_rotation=list(rotation),
                        reference={'goals': targets, 'target_object_ids': copy.deepcopy(target_ids)},
                        metadata={'dataset_format': 'langmap', 'navigation_type': nav_type,
                                  'description': self.description, 'scene_name': scene_name,
                                  'original_episode_id': row['episode_id'], 'annotation_file': path.name,
                                  'diagnostic': True, 'benchmark': False}))
                    selected_ids.add(episode_id)
        if self.episode_ids is not None and self.episode_ids - selected_ids:
            raise ValueError('Requested episode_ids unavailable after filtering: ' + str(sorted(self.episode_ids - selected_ids)))
        validate_episodes(episodes)
        report['loaded_tasks'] = len(episodes)
        report['tasks_by_level'] = dict(sorted(Counter(ep.metadata['navigation_type'] for ep in episodes).items()))
        self.load_report = report
        return episodes
