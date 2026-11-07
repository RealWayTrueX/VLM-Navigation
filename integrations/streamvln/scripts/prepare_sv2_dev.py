#!/usr/bin/env python3
"""Development episodes for look-back stopping (SV2 record): all of R2R-CE val-seen.

Uses the val-seen annotation that prepare_sv_dev.py extracted, keeps every episode in numeric
episode order, and writes the development manifest and the scene list for
scripts/prepare_mp3d.py. The 121 SV-dev episodes are a subset. Existing files are never
changed. val-unseen is not touched.
"""
import argparse
import gzip
import json
from pathlib import Path

from prepare_sv_dev import SPLIT, manifest, scene_name, sha256, write_fixed


def select_all(episodes):
    """(scene names, all episodes in numeric episode order)."""
    chosen = sorted(episodes, key=lambda e: int(e['episode_id']))
    return sorted({scene_name(e['scene_id']) for e in chosen}), chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Runtime root whose data/ holds the extracted val-seen annotation')
    parser.add_argument('--manifest-dir', type=Path, required=True)
    parser.add_argument('--scenes-out', type=Path, required=True)
    args = parser.parse_args(argv)
    annotation = args.data_root / f'data/datasets/r2r/{SPLIT}/{SPLIT}.json.gz'
    with gzip.open(annotation, 'rt') as stream:
        episodes = json.load(stream)['episodes']
    if len({str(e['episode_id']) for e in episodes}) != len(episodes):
        raise ValueError('val_seen episode IDs are not unique')
    scenes, chosen = select_all(episodes)
    dev = manifest(chosen, sha256(annotation), 'all val_seen episodes in numeric order (SV2 record)')
    write_fixed(args.manifest_dir / 'sv2_dev.json', json.dumps(dev, indent=2, ensure_ascii=False) + '\n')
    write_fixed(args.scenes_out, ''.join(name + '\n' for name in scenes))
    print(json.dumps({'annotation_sha256': dev['annotation_sha256'], 'episodes': len(chosen), 'scenes': len(scenes),
                      'manifest_sha256': sha256(args.manifest_dir / 'sv2_dev.json')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
