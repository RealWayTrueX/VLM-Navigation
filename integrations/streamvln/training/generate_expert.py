#!/usr/bin/env python3
"""Expert trajectories of the DAgger round (DL-E) with upstream StreamVLN's generator, in resumable parts.

Part I of K of the selected train episodes (ordered by house) goes to <output>/part_III_of_KKK. Upstream's
StreamVLNHabitatRunner.generate walks the episodes that have no line yet in the part's summary.json, to
which it appends one line per finished episode. The part's annotations.json, which upstream's dataset
reads, is then written from summary.json, so that it also covers earlier jobs of the same part.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import done_ids, parse_part, part, read_dataset, remaining, write_dataset  # noqa: E402


def annotations_from_summary(path):
    """Upstream's annotation entries (id, video, instructions, actions) from its summary lines, one per video."""
    rows = {}
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[row['video']] = {k: row[k] for k in ('id', 'video', 'instructions', 'actions')}
    return sorted(rows.values(), key=lambda r: r['id'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', required=True, type=Path, help='clean StreamVLN checkout')
    parser.add_argument('--config', required=True, type=Path, help="habitat config, upstream's config/vln_r2r.yaml")
    parser.add_argument('--scenes-dir', required=True, type=Path, help='folder that holds mp3d/')
    parser.add_argument('--data', required=True, type=Path, help='train.json.gz of select_train_episodes.py')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--part', required=True, help='I/K')
    parser.add_argument('--dataset', default='r2r')
    args = parser.parse_args(argv)
    index, count = parse_part(args.part)
    out = args.output / f'part_{index:03d}_of_{count:03d}'
    out.mkdir(parents=True, exist_ok=True)
    dataset = read_dataset(args.data)
    episodes = part(dataset['episodes'], index, count)
    todo = remaining(episodes, done_ids(out / 'summary.json', 'id'))
    print(json.dumps({'part': args.part, 'episodes': len(episodes), 'to_do': len(todo)}), flush=True)
    if todo:
        shard = out / 'todo.json.gz'
        write_dataset(dict(dataset, episodes=todo), shard)
        sys.path[:0] = [str(args.upstream), str(args.upstream / 'streamvln')]
        from habitat.config import read_write
        from streamvln_trajectory_generation import StreamVLNHabitatRunner
        runner = StreamVLNHabitatRunner(dataset=args.dataset, config_path=str(args.config), output_path=str(out),
                                        data_path=str(shard))
        with read_write(runner.config):
            runner.config.habitat.dataset.scenes_dir = str(args.scenes_dir)
        runner.generate(rank=0, world_size=1)
    annotations = annotations_from_summary(out / 'summary.json')
    (out / 'annotations.json').write_text(json.dumps(annotations))
    finished = done_ids(out / 'summary.json', 'id') & {str(e['episode_id']) for e in episodes}
    print(json.dumps({'part': args.part, 'episodes': len(episodes), 'finished': len(finished),
                      'annotations': len(annotations)}), flush=True)


if __name__ == '__main__':
    main()
