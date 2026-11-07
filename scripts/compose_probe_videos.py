#!/usr/bin/env python3
"""Side-by-side MP4s of the same episode under the baseline and memory-probe runs.

Inputs are the original per-episode videos written by run_eval.sh --save-video
(``videos/<sha256 of episode key>.mp4``). Frames are only scaled to a common
height and the shorter recordings hold their last frame; nothing is re-rendered
and no policy is rerun. Outputs go to runtime storage; publishing a file still
requires the reviewed-video process in doc/demos (hash added to
scripts/check_publication.py).
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'integrations/streamvln/scripts'))
from eval_support import fingerprint  # noqa: E402


def video_path(run, key):
    return Path(run) / 'videos' / (fingerprint(key) + '.mp4')


def frame_count(path):
    output = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets',
        '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', str(path)], text=True)
    return int(output.strip().split(',')[0])


def compose(paths, output, height=540, fps=6):
    """hstack after scaling to one height; every input holds its last frame until the longest ends."""
    counts = [frame_count(path) for path in paths]
    parts = [f'[{i}:v]scale=-2:{height},setsar=1,tpad=stop_mode=clone:stop=-1[v{i}]' for i in range(len(paths))]
    graph = ';'.join(parts) + ';' + ''.join(f'[v{i}]' for i in range(len(paths))) + \
        f'hstack=inputs={len(paths)}[out]'
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n']
    for path in paths:
        command += ['-i', str(path)]
    command += ['-filter_complex', graph, '-map', '[out]', '-frames:v', str(max(counts)), '-r', str(fps),
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(output)]
    subprocess.run(command, check=True)
    return counts


def select_from_report(report_path, top):
    report = json.loads(Path(report_path).read_text())
    ranked = []
    for probe in report['probes']:
        for pair in probe['pairs']:
            flipped = pair['success_probe'] != pair['success_baseline']
            changed = pair['category_probe'] != pair['category_baseline']
            divergence = pair['first_divergence_action']
            ranked.append((not flipped, not changed, divergence if divergence is not None else 10 ** 6,
                           pair['episode_key']))
    keys = []
    for *_, key in sorted(ranked):
        if key not in keys:
            keys.append(key)
    return keys[:top]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--probe-run', required=True, type=Path, action='append')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--episode-key', action='append', default=[],
                        help='Canonical episode key (JSON list string) from the run records')
    parser.add_argument('--report', type=Path, help='Private report.json from analyze_memory_probe.py')
    parser.add_argument('--top', type=int, default=6)
    parser.add_argument('--height', type=int, default=540)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error('Refusing to overwrite an existing output directory')
    keys = list(args.episode_key)
    if args.report:
        keys += [key for key in select_from_report(args.report, 10 ** 6) if key not in keys]
    runs = [args.baseline_run] + list(args.probe_run)
    labels = [json.loads((run / 'run_metadata.json').read_text())['identity'].get('parameters', {})
              .get('memory_mode', 'uniform') for run in runs]
    available = [key for key in keys if all(video_path(run, key).is_file() for run in runs)]
    selected = available[:args.top] if args.report else available
    if not selected:
        parser.error('No requested episode has a video in every run (record with --save-video)')
    args.output_dir.mkdir(parents=True)
    manifest = []
    for index, key in enumerate(selected, 1):
        identity = json.loads(key)
        name = f'{index:02d}_{Path(identity[2]).stem}_ep{identity[3]}_' + '_vs_'.join(labels) + '.mp4'
        sources = [video_path(run, key) for run in runs]
        counts = compose(sources, args.output_dir / name, args.height)
        data = (args.output_dir / name).read_bytes()
        manifest.append({'file': name, 'episode_key': key, 'columns_left_to_right': labels,
                         'source_runs': [run.name for run in runs], 'source_frame_counts': counts,
                         'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                         'note': 'scaled to a common height; shorter recordings hold their last frame'})
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
