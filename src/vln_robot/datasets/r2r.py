"""Read external R2R/VLN-CE annotations without bundling licensed datasets.

Parsing an annotation does not reproduce an official benchmark. The generic
runner always reports benchmark=false; formal scoring stays in the legacy flow.
Relative scene IDs require an explicit scenes_root and must remain within it.
Constructor paths are anchored once; the CLI resolves them against its config
directory before construction. Absolute scene IDs do not require a scene root.
"""
import copy
import gzip
import json
from pathlib import Path
from typing import List, Optional
from ..contracts import Episode
from .json_dataset import expand_environment, validate_episodes


class R2RDataset:
    def __init__(self, path: str, scenes_root: Optional[str] = None):
        self.path = Path(path).expanduser().resolve()
        self.scenes_root = Path(scenes_root).expanduser().resolve() if scenes_root else None

    def load(self) -> List[Episode]:
        opener = gzip.open if self.path.suffix == '.gz' else open
        with opener(self.path, 'rt', encoding='utf-8') as stream:
            document = json.load(stream)
        if not isinstance(document, dict) or not isinstance(document.get('episodes'), list):
            raise ValueError('R2R annotation requires an episodes list')
        episodes = []
        for index, row in enumerate(document['episodes']):
            raw_instruction = row.get('instruction')
            instruction = raw_instruction.get('instruction_text') if isinstance(raw_instruction, dict) else raw_instruction
            scene = expand_environment(str(row['scene_id']))
            scene_path = Path(scene).expanduser()
            if not scene_path.is_absolute():
                if self.scenes_root is None:
                    raise ValueError('Relative scene_id requires explicit scenes_root: ' + scene)
                scene_path = (self.scenes_root / scene.removeprefix('data/scene_datasets/')).resolve()
                if not scene_path.is_relative_to(self.scenes_root):
                    raise ValueError('Relative scene_id escapes scenes_root: ' + scene)
            scene = str(scene_path.resolve())
            reference = {key: copy.deepcopy(row[key]) for key in
                         ('goals', 'reference_path', 'shortest_paths', 'trajectory_id') if key in row}
            episodes.append(Episode(
                episode_id=str(row['episode_id']), scene_id=scene, instruction=instruction,
                start_position=copy.deepcopy(row.get('start_position')),
                start_rotation=copy.deepcopy(row.get('start_rotation')),
                reference=reference,
                metadata={'dataset_format': 'r2r', 'source_index': index,
                          'instruction_id': row.get('instruction_id')}))
        return validate_episodes(episodes)
