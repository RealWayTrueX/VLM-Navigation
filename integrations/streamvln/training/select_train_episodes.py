#!/usr/bin/env python3
"""R2R-CE train episodes of the DAgger round (DL record): those whose house is on disk.

Reads train/train.json.gz from the stored R2R_VLNCE_v1-3 archive, keeps the episodes whose house is in
the scene folder, and writes them in the archive's format to <output>/train/train.json.gz, with a summary
in <output>/train/selection.json (counts, houses left out, SHA256 of the archive and of the output).
Standard library only.
"""
import argparse
import collections
import gzip
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import scene_of, sha256, write_dataset  # noqa: E402

MEMBER = 'R2R_VLNCE_v1-3/train/train.json.gz'


def select(dataset, houses):
    """The dataset with only the episodes whose house is in houses, and the houses left out with their counts."""
    counts = collections.Counter(scene_of(e) for e in dataset['episodes'])
    kept = dict(dataset, episodes=[e for e in dataset['episodes'] if scene_of(e) in houses])
    missing = {h: n for h, n in sorted(counts.items()) if h not in houses}
    return kept, missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', required=True, type=Path, help='R2R_VLNCE_v1-3.zip')
    parser.add_argument('--scenes', required=True, type=Path, help='folder with one subfolder per MP3D house')
    parser.add_argument('--output', required=True, type=Path, help='data folder; train/train.json.gz is written in it')
    args = parser.parse_args(argv)
    with zipfile.ZipFile(args.archive) as z:
        dataset = json.loads(gzip.decompress(z.read(MEMBER)))
    houses = {p.name for p in args.scenes.iterdir() if p.is_dir()}
    kept, missing = select(dataset, houses)
    target = args.output / 'train' / 'train.json.gz'
    write_dataset(kept, target)
    summary = {'archive': args.archive.name, 'archive_sha256': sha256(args.archive), 'member': MEMBER,
               'episodes_in_split': len(dataset['episodes']), 'episodes_kept': len(kept['episodes']),
               'houses_kept': len({scene_of(e) for e in kept['episodes']}),
               'houses_left_out': missing, 'episodes_left_out': sum(missing.values()),
               'output_sha256': sha256(target)}
    (target.parent / 'selection.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
