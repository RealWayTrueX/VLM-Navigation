#!/usr/bin/env python3
"""SigLIP 2 embeddings of the rendered look-back views and of the instructions (SV2 record, extension 2).

For a render_lookback_views.py output folder, embeds every frame (shardable) and, in shard 0, the full
instruction and its last sentence of every indexed episode. Vectors are L2-normalised, so a dot product
is the cosine. Writes embeddings_<shard>of<N>.npz next to the index.

Usage: embed_lookback_views.py --index-dir DIR --model-dir DIR [--shard I/N] [--threads T]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


def last_sentence(text):
    parts = [p.strip() for p in re.split(r'(?<=[.!?])\s+', text.strip()) if p.strip()]
    return parts[-1] if parts else text.strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index-dir', required=True, type=Path)
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args(argv)
    shard, shards = (int(v) for v in args.shard.split('/'))
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    if args.threads:
        torch.set_num_threads(args.threads)
    processor = AutoProcessor.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, dtype=torch.float32).eval()

    def unit(x):
        x = getattr(x, 'pooler_output', x)  # a tensor, or a model output in newer Transformers
        x = x.float().numpy()
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    frames = sorted(p.name for p in (args.index_dir / 'frames').glob('*.png'))
    mine = frames[shard::shards]
    image_vectors = []
    with torch.inference_mode():
        for start in range(0, len(mine), args.batch):
            images = [Image.open(args.index_dir / 'frames' / n).convert('RGB') for n in mine[start:start + args.batch]]
            inputs = processor(images=images, return_tensors='pt')
            image_vectors.append(unit(model.get_image_features(**inputs)))
            print(f'images {start + len(images)}/{len(mine)}', flush=True)
        out = {'frame_names': np.array(mine), 'frame_vectors': np.concatenate(image_vectors) if image_vectors
               else np.zeros((0, 0), dtype=np.float32)}
        if shard == 0:
            index = [e for part in sorted(args.index_dir.glob('index_*of*.json')) for e in json.loads(part.read_text())['episodes']]
            keys = [e['episode_key'] for e in index]
            texts = {'full': [e['instruction'].strip() for e in index], 'last': [last_sentence(e['instruction']) for e in index]}
            for name, values in texts.items():
                vectors = []
                for start in range(0, len(values), 64):
                    inputs = processor(text=values[start:start + 64], padding='max_length', max_length=64,
                                       truncation=True, return_tensors='pt')
                    vectors.append(unit(model.get_text_features(**inputs)))
                out[f'text_{name}'] = np.concatenate(vectors)
            out['text_keys'] = np.array(keys)
    np.savez(args.index_dir / f'embeddings_{shard}of{shards}.npz', **out)
    print('saved', args.index_dir / f'embeddings_{shard}of{shards}.npz', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
