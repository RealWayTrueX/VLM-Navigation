#!/usr/bin/env python3
"""Validate external LangMap annotations and inventory HM3D files without a GPU.

This does not initialize Habitat, check reachability, or produce navigation
scores. --require-assets makes missing scene files fail a server preflight.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vln_robot.datasets.langmap import LangMapDataset, NAVIGATION_TYPES


def inspect_annotations(args):
    dataset = LangMapDataset(args.annotations_dir, args.scenes_root,
                             navigation_types=args.levels, description=args.description,
                             scenes=args.scenes, episode_ids=args.episode_ids)
    episodes = dataset.load()
    assets = []
    for scene_name in sorted({ep.metadata['scene_name'] for ep in episodes}):
        scene_hash = scene_name.split('-', 1)[1]
        folder = dataset.scenes_root / scene_name
        required = [scene_hash + '.basis.glb', scene_hash + '.semantic.txt']
        assets.append({'scene': scene_name,
                       'missing_files': [name for name in required if not (folder / name).is_file()],
                       'distributed_navmesh_present': (folder / (scene_hash + '.basis.navmesh')).is_file()})
    manifest = [{'episode_id': ep.episode_id, 'instruction': ep.instruction,
                 'start_position': ep.start_position, 'start_rotation': ep.start_rotation}
                for ep in episodes]
    sources = dataset.load_report['source_files']
    lock = json.loads((ROOT / 'integrations/langmap/upstream.lock.json').read_text(encoding='utf-8'))
    known_hashes = lock['dataset']['annotation_sha256']
    release_match = all(known_hashes.get(item['name']) == item['sha256'] for item in sources)
    identity = {'files': sources, 'description': args.description, 'episodes': manifest}
    fingerprint = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True,
                                            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    missing = sum(bool(asset['missing_files']) for asset in assets)
    return {'schema_version': 1, 'benchmark': False, 'annotation_status': 'valid',
            'asset_status': 'missing' if missing else 'ready_for_runtime_check',
            'runtime_validation': 'not_run', 'navigation_metrics': None,
            'annotation_release': {'expected_revision': lock['dataset']['revision'],
                                   'selected_files_match_pinned_release': release_match},
            'scope': 'single-goal annotation validation and file presence only; sequences not loaded',
            'selection_fingerprint': fingerprint, 'load_report': dataset.load_report,
            'scene_assets': assets, 'episode_ids': [ep.episode_id for ep in episodes]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations-dir', required=True, help='Annotation directory or one per-scene .json.gz')
    parser.add_argument('--scenes-root', required=True, help='HM3D val directory; need not exist for offline validation')
    parser.add_argument('--levels', nargs='+', choices=NAVIGATION_TYPES)
    parser.add_argument('--description', choices=('concise', 'detailed'), default='concise')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--episode-ids', nargs='+')
    parser.add_argument('--require-assets', action='store_true')
    parser.add_argument('--output', help='New local report file; existing files are not overwritten')
    args = parser.parse_args(argv)
    try:
        report = inspect_annotations(args)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write('\n')
        print(json.dumps({k: report[k] for k in (
            'annotation_status', 'annotation_release', 'asset_status',
            'runtime_validation', 'selection_fingerprint')}, indent=2))
        print(json.dumps({k: report['load_report'][k] for k in ('loaded_tasks', 'tasks_by_level', 'sequence_episodes_not_loaded')}, indent=2))
        return 2 if args.require_assets and report['asset_status'] == 'missing' else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
