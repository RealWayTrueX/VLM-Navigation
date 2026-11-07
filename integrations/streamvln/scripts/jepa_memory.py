#!/usr/bin/env python3
"""V-JEPA 2.1 keyframe memory and evidence selection for the stop verifier (SV record).

Embedding: ViT-L/16 distilled from ViT-G (checkpoint vjepa2_1_vitl_dist_vitG_384.pt,
key ema_encoder, code facebookresearch/vjepa2@204698b) through its image path, i.e. one
frame with a time dimension of 1 ([B, 3, 1, 384, 384]); centre crop to the shorter
side, resize to 384x384, ImageNet normalisation, mean of the final-layer tokens,
L2-normalised. The selection functions use NumPy only, so they are unit-tested
without the model.
"""
import sys

import numpy as np

IMAGE_SIZE = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ENCODER_KWARGS = dict(patch_size=16, img_size=(IMAGE_SIZE, IMAGE_SIZE), num_frames=64, tubelet_size=2,
                      use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
                      img_temporal_dim_size=1, interpolate_rope=True)


def select_recent(steps, current_step, k=2):
    """Indices of the k latest keyframes taken before ``current_step``, newest first."""
    earlier = [index for index, step in enumerate(steps) if step < current_step]
    return sorted(earlier, key=lambda index: steps[index], reverse=True)[:k]


def select_retrieved(embeddings, steps, current_embedding, current_step, k=2, exclude_recent=2, tau=0.95):
    """Indices of the k keyframes most similar to the current view.

    The ``exclude_recent`` latest keyframes before the current step are skipped (they
    repeat the current view), and so is any keyframe whose cosine similarity to an
    already chosen one exceeds ``tau``. Embeddings are L2-normalised rows.
    """
    recent = set(select_recent(steps, current_step, exclude_recent))
    candidates = [index for index, step in enumerate(steps) if step < current_step and index not in recent]
    if not candidates:
        return []
    bank = np.asarray(embeddings, dtype=np.float32)
    scores = bank[candidates] @ np.asarray(current_embedding, dtype=np.float32)
    chosen = []
    for position in np.argsort(-scores, kind='stable'):
        index = candidates[int(position)]
        if all(float(bank[index] @ bank[other]) <= tau for other in chosen):
            chosen.append(index)
        if len(chosen) == k:
            break
    return chosen


def preprocess(image):
    """PIL RGB image -> float32 array [3, 384, 384] (centre crop, resize, ImageNet normalisation)."""
    from PIL import Image
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))


class JepaEncoder:
    """Frozen V-JEPA 2.1 ViT-L/16 image encoder."""

    def __init__(self, checkpoint, code_dir, device='cuda:0'):
        import torch
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        from app.vjepa_2_1.models import vision_transformer
        encoder = vision_transformer.vit_large(**ENCODER_KWARGS)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)['ema_encoder']
        state = {key.replace('module.', '').replace('backbone.', ''): value for key, value in state.items()}
        encoder.load_state_dict(state, strict=True)
        self.torch, self.device = torch, device
        # fp32 weights with bf16 autocast on CUDA: the RoPE attention upcasts queries and keys itself.
        self.encoder = encoder.to(device).eval()

    def embed(self, images):
        """List of PIL images -> L2-normalised float32 embeddings [N, 1024]."""
        torch = self.torch
        batch = torch.from_numpy(np.stack([preprocess(image) for image in images]))
        batch = batch.unsqueeze(2).to(self.device)  # [N, 3, 1, H, W]: the image path
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16,
                                                    enabled=str(self.device).startswith('cuda')):
            tokens = self.encoder(batch)
        pooled = tokens.float().mean(dim=1)
        return torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
