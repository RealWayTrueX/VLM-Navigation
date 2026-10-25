#!/usr/bin/env python3
"""Compare our reader with the pinned upstream class, without importing Habitat.

The caller supplies the official task.py. Its SHA-256 is checked before only
the dataset class is executed with lightweight record/registry substitutes.
This tests annotation translation, not simulator or scoring equivalence.
"""
import argparse
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from vln_robot.datasets.langmap import LangMapDataset


def official_class(path):
    lock = json.loads((ROOT / 'integrations/langmap/upstream.lock.json').read_text(encoding='utf-8'))
    expected = lock['code']['source_sha256']['VLN_CE/habitat_extensions/task.py']
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Official loader SHA-256 differs from upstream.lock.json')
    tree = ast.parse(data.decode('utf-8'))
    exclusions = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and any(
                          isinstance(target, ast.Name) and target.id == 'black_task_ids_'
                          for target in node.targets))
    dataset_class = next(node for node in tree.body
                         if isinstance(node, ast.ClassDef) and node.name == 'LangMapDatasetV1')
    namespace = {'gzip': gzip, 'json': json, 'os': os, 'List': List, 'Optional': Optional,
                 'Dataset': object, 'VLNEpisode': SimpleNamespace, 'VLNExtendedEpisode': SimpleNamespace,
                 'ExtendedInstructionData': SimpleNamespace, 'NavigationGoal': SimpleNamespace,
                 'VocabDict': dict, 'ALL_SCENES_MASK': '*', 'ALL_EPISODES_MASK': '*',
                 'black_task_ids_': exclusions,
                 'registry': SimpleNamespace(register_dataset=lambda **_kwargs: lambda cls: cls)}
    exec(compile(ast.Module(body=[dataset_class], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['LangMapDatasetV1']


def compare(args):
    cls = official_class(Path(args.upstream_loader))
    scenes_root = str(Path(args.scenes_root).resolve())
    config = SimpleNamespace(DATA_PATH=str(Path(args.annotations_dir).resolve()), SCENES_DIR=scenes_root,
                             CHECK=0, CONTENT_SCENES=['*'], NAVIGATION_TYPES=['*'])
    official = cls(config).episodes
    if args.description == 'detailed':
        # Upstream selects detailed wording only when <=2 levels are loaded.
        # Object/room wording is independent of the description setting.
        config.NAVIGATION_TYPES = ['region', 'instance']
        official = [ep for ep in official if ep.info['navigation_type'] in ('object', 'room')]
        official += cls(config).episodes
    actual = LangMapDataset(args.annotations_dir, scenes_root, description=args.description).load()
    expected = {ep.episode_id: ep for ep in official}
    if len(expected) != len(official) or set(expected) != {ep.episode_id for ep in actual}:
        raise AssertionError('Episode coverage or task IDs differ from upstream')
    for ep in actual:
        other = expected[ep.episode_id]
        checks = {'instruction': (ep.instruction, other.instruction.instruction_text),
                  'scene_id': (ep.scene_id, str(Path(other.scene_id).resolve())),
                  'start_position': (ep.start_position, other.start_position),
                  'start_rotation': (ep.start_rotation, other.start_rotation),
                  'goals': (ep.reference['goals'], [vars(g) for g in other.goals]),
                  'target_object_ids': (ep.reference['target_object_ids'], other.info['target_object_ids']),
                  'navigation_type': (ep.metadata['navigation_type'], other.info['navigation_type'])}
        for field, (ours, theirs) in checks.items():
            if ours != theirs:
                raise AssertionError(f'{ep.episode_id}: {field} differs from upstream')
    return {'status': 'passed', 'description': args.description, 'paired_tasks': len(actual),
            'scope': 'official dataset class with substituted records; no Habitat/model/scoring execution'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-loader', required=True)
    parser.add_argument('--annotations-dir', required=True)
    parser.add_argument('--scenes-root', required=True)
    parser.add_argument('--description', choices=('concise', 'detailed'), default='concise')
    args = parser.parse_args()
    print(json.dumps(compare(args), indent=2))


if __name__ == '__main__':
    main()
