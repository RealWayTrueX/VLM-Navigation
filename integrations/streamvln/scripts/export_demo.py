#!/usr/bin/env python3
"""Bounded-memory encoding of real observation frames and MP4 verification.

The helpers are also used by render_smoke.py. The CLI labels an existing real
episode MP4 using its JSON record; it never generates replacement observations.
"""
import argparse
import json
from pathlib import Path
import subprocess
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size=18):
    path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def label_frame(rgb, lines):
    canvas = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3]).copy()
    draw = ImageDraw.Draw(canvas)
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(str(line), width=max(32, canvas.width // 10)) or [''])
    draw.rectangle((0, 0, canvas.width, len(wrapped) * 23 + 10), fill=(12, 15, 20))
    for index, line in enumerate(wrapped):
        draw.text((8, 5 + index * 23), line, font=font(), fill=(255, 235, 170))
    return np.asarray(canvas)


class StreamVideoWriter:
    def __init__(self, path, width, height, fps=6):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.shape = (height, width, 3)
        self.log = self.path.with_suffix('.ffmpeg.log').open('wb')
        self.proc = subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
            '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-threads', '2', '-preset', 'fast', '-crf', '20',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.path),
        ], stdin=subprocess.PIPE, stderr=self.log)
        self.count = 0

    def write(self, rgb):
        frame = np.asarray(rgb, dtype=np.uint8)
        if frame.shape != self.shape:
            raise ValueError(f'Expected {self.shape}, received {frame.shape}')
        self.proc.stdin.write(frame.tobytes())
        self.count += 1

    def close(self):
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        code = self.proc.wait()
        self.log.close()
        if code:
            raise RuntimeError(f'FFmpeg exited {code}: {self.path.with_suffix(".ffmpeg.log")}')

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def verify_video(path, output_dir=None):
    path = Path(path)
    target = Path(output_dir) if output_dir else path.parent / (path.stem + '_frames')
    target.mkdir(parents=True, exist_ok=True)
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,nb_read_frames,r_frame_rate,duration:format=duration,size',
        '-of', 'json', str(path),
    ]))
    stream = info['streams'][0]
    count = int(stream['nb_read_frames'])
    if count < 1:
        raise RuntimeError('Video contains no decodable observation frames')
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True)
    sampled = {}
    for label, index in [('first', 0), ('middle', count // 2), ('last', count - 1)]:
        frame_path = target / f'{label}.png'
        subprocess.run([
            'ffmpeg', '-v', 'error', '-y', '-i', str(path),
            '-vf', f'select=eq(n\\,{index})', '-frames:v', '1', str(frame_path),
        ], check=True)
        arr = np.asarray(Image.open(frame_path).convert('RGB'))
        sampled[label] = {'path': str(frame_path), 'index': index, 'pixel_std': float(arr.std())}
    info.update({'decode_ok': True, 'inspection_frames': sampled})
    (target / 'ffprobe.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--episode-record', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_video(args.input), indent=2))
        return
    if not args.output or not args.episode_record:
        parser.error('--output and --episode-record are required when exporting')
    if args.output.resolve() == args.input.resolve():
        parser.error('Input and output must differ')
    record = json.loads(args.episode_record.read_text())
    if record.get('status') != 'completed':
        raise ValueError('Episode record must be completed and correspond to the input video')
    recorded_video = record.get('video_path') or record.get('video')
    if not isinstance(recorded_video, str):
        raise ValueError('Episode record must name its original video_path or video to verify correspondence')
    recorded_path = Path(recorded_video)
    if not recorded_path.is_absolute():
        recorded_path = args.episode_record.parent / recorded_path
    if recorded_path.resolve() != args.input.resolve():
        raise ValueError('Input video does not match the completed episode record')
    success = record.get('metrics', {}).get('success', record.get('success', 'unscored'))
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-of', 'json', str(args.input),
    ]))['streams'][0]
    width, height = int(probe['width']), int(probe['height'])
    num, den = map(int, probe['r_frame_rate'].split('/'))
    decoder = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-i', str(args.input), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ], stdout=subprocess.PIPE)
    frame_bytes = width * height * 3
    try:
        with StreamVideoWriter(args.output, width, height, num / den) as writer:
            while True:
                raw = decoder.stdout.read(frame_bytes)
                if not raw:
                    break
                if len(raw) != frame_bytes:
                    raise RuntimeError('Truncated decoded frame')
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
                rgb = label_frame(rgb, [
                    f"Episode {record.get('episode_id')} | success={success}",
                    f"Termination: {record.get('termination_reason', record.get('task_termination_reason', 'unspecified'))}",
                ])
                writer.write(rgb)
        if decoder.wait():
            raise RuntimeError('Input video decode failed')
    finally:
        if decoder.poll() is None:
            decoder.terminate()
            decoder.wait()
    print(json.dumps(verify_video(args.output), indent=2))


if __name__ == '__main__':
    main()
