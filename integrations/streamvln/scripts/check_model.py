#!/usr/bin/env python3
"""Exercise the official BF16 model on real public-scene sensor recordings.

This is offline replay / tensor-shape acceptance, not closed-loop R2R scoring.
The history probe repeats recorded observations solely to exercise 8-frame memory.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
sys.path[:0] = [str(ROOT / 'src/StreamVLN'), str(ROOT / 'src/StreamVLN/streamvln'), str(Path(__file__).resolve().parent)]
# Model preparation pins the external vision tower in the local HF cache.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation-dir', type=Path, default=ROOT / 'outputs/demos/public_render_gpu1')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'weights/streamvln_v1_3')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/model_smoke_gpu1')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'test': 'public_scene_offline_model_replay', 'r2r_benchmark': False,
              'model_dir': str(args.model_dir), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'observations': [], 'probes': [], 'errors': []}
    try:
        import numpy as np
        import torch
        import transformers
        from PIL import Image
        from depth_camera_filtering import filter_depth
        from model.stream_video_vln import StreamVLNForCausalLM
        from streamvln_eval import VLNEvaluator
        from utils.utils import DEFAULT_MEMORY_TOKEN, DEFAULT_VIDEO_TOKEN

        random.seed(20260915)
        np.random.seed(20260915)
        torch.manual_seed(20260915)
        torch.cuda.manual_seed_all(20260915)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(args.model_dir), model_max_length=4096, padding_side='right', local_files_only=True)
        config = transformers.AutoConfig.from_pretrained(str(args.model_dir), local_files_only=True)
        model, loading_info = StreamVLNForCausalLM.from_pretrained(
            str(args.model_dir), config=config, attn_implementation='flash_attention_2',
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=False,
            local_files_only=True, output_loading_info=True)
        report['loading_info'] = loading_info
        if any(loading_info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError('Checkpoint loading reported missing/unexpected/mismatched keys; inspect report')
        model.model.num_history = 8
        model.requires_grad_(False)
        model.to(device).eval()
        model.reset(1)
        torch.cuda.synchronize()
        report['load_seconds'] = time.perf_counter() - started
        report['gpu_name'] = torch.cuda.get_device_name(device)
        report['model_parameter_count'] = sum(p.numel() for p in model.parameters())
        report['embedding_shape'] = list(model.get_input_embeddings().weight.shape)
        report['tokenizer_length'] = len(tokenizer)
        report['attention_implementation'] = model.config._attn_implementation
        assert len(tokenizer) <= model.get_input_embeddings().num_embeddings
        evaluator = VLNEvaluator(
            config_path=str(ROOT / 'configs/vln_r2r.yaml'), split='val_unseen', env_num=1,
            output_path=str(args.output_dir), model=model, tokenizer=tokenizer,
            args=SimpleNamespace(local_rank=0, sim_gpu_id=0, save_video=False,
                                 num_frames=32, num_future_steps=4, num_history=8))
        samples = sorted(args.observation_dir.glob('observation_step_*.npz'))
        if len(samples) < 2:
            raise FileNotFoundError('At least two real public-scene observations are required')
        tensors = []
        for path in samples:
            with np.load(path, allow_pickle=False) as sample:
                rgb = Image.fromarray(sample['rgb']).convert('RGB')
                image = evaluator.image_processor.preprocess(images=rgb, return_tensors='pt')['pixel_values'][0]
                depth = sample['depth_normalized']
                depth = filter_depth(depth.reshape(depth.shape[:2]), blur_type=None)
                depth = (depth * (evaluator._max_depth - evaluator._min_depth) + evaluator._min_depth) * 1000
                depth, resize_shape = evaluator.preprocess_depth_image(Image.fromarray(depth.astype(np.uint16), mode='I;16'), do_depth_scale=True)
                intrinsic = evaluator.preprocess_instrinsic(sample['intrinsic'], rgb.size, resize_shape)
                tensors.append((image, torch.from_numpy(depth).float(), torch.from_numpy(sample['streamvln_pose']).float(), torch.from_numpy(intrinsic).float()))
            report['observations'].append({'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})

        past, output_ids = None, None
        instruction = 'Move forward along the hallway and stop.'
        # Probe 1: actual RGBD at start. Probe 2: another recorded pose, preserving
        # conversational KV cache. Probe 3: the official memory-reset tensor path.
        for kind, indices, time_ids in [('first_observation', [0], [0]),
                                        ('kv_cache_continuation', [1], [0, 1]),
                                        ('eight_history_reset_tensor_probe', [i % len(tensors) for i in range(9)], [32])]:
            memory = kind == 'eight_history_reset_tensor_probe'
            if memory:
                model.reset_for_env(0)
                past, output_ids = None, None
            if output_ids is None:
                sources = copy.deepcopy(evaluator.conversation)
                if memory:
                    sources[0]['value'] += f' These are your historical observations {DEFAULT_MEMORY_TOKEN}.'
                sources[0]['value'] = sources[0]['value'].replace(DEFAULT_VIDEO_TOKEN + '\n', '')
                sources[0]['value'] = sources[0]['value'].replace('<instruction>.', instruction)
                add_system = True
            else:
                sources = [{'from': 'human', 'value': ''}, {'from': 'gpt', 'value': ''}]
                add_system = False
            input_ids, _ = evaluator.preprocess_qwen([sources], tokenizer, True, add_system=add_system)
            if output_ids is not None:
                input_ids = torch.cat([output_ids, input_ids.to(device)], dim=1)
            inputs = {'inputs': input_ids.to(device), 'env_id': 0, 'time_ids': [time_ids], 'task_type': [0]}
            for col, name in enumerate(('images', 'depths', 'poses', 'intrinsics')):
                inputs[name] = torch.stack([tensors[i][col] for i in indices]).unsqueeze(0).to(device, dtype=torch.bfloat16)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                outputs = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=10000,
                                         use_cache=True, return_dict_in_generate=True, past_key_values=past)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            output_ids, past = outputs.sequences, outputs.past_key_values
            raw = tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0].strip()
            actions = evaluator.parse_actions(raw)
            row = {'kind': kind, 'raw_output': raw, 'parsed_actions': actions,
                   'official_actions_if_no_parse': actions if actions else [0],
                   'input_shapes': {k: list(v.shape) for k, v in inputs.items() if hasattr(v, 'shape')},
                   'synchronized_generate_seconds_no_warmup_exclusion': elapsed,
                   'kv_cache_present': past is not None,
                   'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
            report['probes'].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        report['passed'] = True
    except Exception:
        report['passed'] = False
        report['errors'].append(traceback.format_exc())
        traceback.print_exc()
    report['host_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    (args.output_dir / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'passed': report['passed'], 'report': str(args.output_dir / 'summary.json')}))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
