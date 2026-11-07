"""Pixel differences between two renderers' frames of the same scenes and poses (render_benchmark.py).

Diagnostic for a renderer change (HPC-M0): per frame pair it reports the share of RGB values that
differ, the mean and largest absolute RGB difference, PSNR, and depth differences in metres, and
optionally writes the pair side by side with an amplified difference image. It says nothing
about navigation outcomes; those need paired evaluation runs.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def compare(reference_rgb, other_rgb, reference_depth, other_depth, max_depth):
    a, b = reference_rgb.astype(np.int16), other_rgb.astype(np.int16)
    difference = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    depth = np.abs(reference_depth.astype(np.float64) - other_depth.astype(np.float64)) * max_depth
    return {'rgb_values_differing': float(np.mean(difference > 0)),
            'rgb_values_differing_over_8': float(np.mean(difference > 8)),
            'rgb_mean_absolute': float(difference.mean()), 'rgb_max_absolute': int(difference.max()),
            'rgb_psnr_db': math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse),
            'depth_mean_absolute_m': float(depth.mean()), 'depth_p99_absolute_m': float(np.percentile(depth, 99)),
            'depth_max_absolute_m': float(depth.max())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('reference', type=Path, help='Directory of frames from the reference renderer')
    parser.add_argument('other', type=Path, help='Directory of frames from the other renderer')
    parser.add_argument('--max-depth', type=float, default=10.0, help='Depth sensor range used to normalize depth')
    parser.add_argument('--side-by-side', type=Path, help='Write reference | other | 8x difference images here')
    args = parser.parse_args(argv)
    report = {}
    for rgb_path in sorted(args.reference.glob('*_rgb.png')):
        other_path = args.other / rgb_path.name
        if not other_path.is_file():
            report[rgb_path.stem] = {'missing': str(other_path)}
            continue
        stem = rgb_path.name[:-len('_rgb.png')]
        reference_rgb, other_rgb = np.asarray(Image.open(rgb_path)), np.asarray(Image.open(other_path))
        report[stem] = compare(reference_rgb, other_rgb, np.load(args.reference / f'{stem}_depth.npy'),
                               np.load(args.other / f'{stem}_depth.npy'), args.max_depth)
        if args.side_by_side:
            args.side_by_side.mkdir(parents=True, exist_ok=True)
            amplified = np.clip(np.abs(reference_rgb.astype(np.int16) - other_rgb.astype(np.int16)) * 8, 0, 255)
            Image.fromarray(np.concatenate([reference_rgb, other_rgb, amplified.astype(np.uint8)], axis=1)).save(
                args.side_by_side / f'{stem}.png')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
