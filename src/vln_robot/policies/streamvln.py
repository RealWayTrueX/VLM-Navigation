"""Optional adapter for the locked StreamVLN inference implementation.

This module has no import-time Habitat/Torch dependency. Constructing the policy
requires the separately installed StreamVLN runtime and an explicit upstream
checkout. Small preprocessing/parser helpers are called on an uninitialized
VLNEvaluator object; its constructor and environment/evaluation entrypoints are
never called. The policy receives Task and Observation only, never an Episode.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import importlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from vln_robot.contracts import Action
from vln_robot.provenance import model_directory_identity


def _model_assets(source):
    """Record available on-disk assets without initiating another download."""
    root = Path(str(source)).expanduser()
    if not root.is_dir():
        from huggingface_hub import snapshot_download
        try:
            root = Path(snapshot_download(repo_id=str(source), local_files_only=True))
        except (OSError, ValueError) as exc:
            return {'status': 'unresolved', 'source': str(source),
                    'error_type': type(exc).__name__,
                    'scope': 'no local cache snapshot could be identified'}
    return {'status': 'recorded', 'source': str(source),
            **model_directory_identity(root)}


class StreamVLNPolicy:
    def __init__(self, *, model_path, upstream_root=None, upstream_support_root=None,
                 device='cuda:0', num_frames=32, num_history=8,
                 num_future_steps=4, model_max_length=4096, local_files_only=True):
        location = upstream_root or os.environ.get('VLN_STREAMVLN_ROOT')
        if not location:
            raise ValueError('Set upstream_root or VLN_STREAMVLN_ROOT to an explicit StreamVLN checkout')
        root = Path(location).expanduser().resolve()
        source = root / 'streamvln/streamvln_eval.py'
        if not source.is_file():
            raise FileNotFoundError(f'StreamVLN evaluator source not found: {source}')
        if num_frames < 1 or num_future_steps < 1 or (num_history is not None and not 1 <= num_history <= num_frames):
            raise ValueError('Invalid history/window parameters')
        paths = [root, root / 'streamvln']
        if upstream_support_root:
            support = Path(upstream_support_root).expanduser().resolve()
            if not support.is_dir():
                raise FileNotFoundError(f'Explicit upstream support directory is missing: {support}')
            paths.append(support)
        sys.path[:0] = [str(p) for p in paths]
        if local_files_only:
            os.environ['HF_HUB_OFFLINE'] = '1'
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
        try:
            import numpy as np
            import torch
            import transformers
            from PIL import Image
            from depth_camera_filtering import filter_depth
            evaluator_module = importlib.import_module('streamvln_eval')
            model_module = importlib.import_module('model.stream_video_vln')
            utils = importlib.import_module('utils.utils')
        except ImportError as exc:
            raise ImportError('StreamVLNPolicy requires the documented optional runtime. A patched evaluator may additionally need upstream_support_root.') from exc
        for module in [evaluator_module, model_module, utils]:
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise ImportError(f'Conflicting upstream module already imported from {module.__file__}')
        self._np, self._torch, self._Image = np, torch, Image
        self._filter_depth, self._utils = filter_depth, utils
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('The verified StreamVLN adapter requires a CUDA device')
        torch.cuda.set_device(self.device)
        self.num_frames, self.num_history = int(num_frames), num_history
        self.num_future_steps = int(num_future_steps)
        started = time.perf_counter()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_path, model_max_length=model_max_length, padding_side='right', local_files_only=local_files_only)
        config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=local_files_only)
        self.model = model_module.StreamVLNForCausalLM.from_pretrained(
            model_path, attn_implementation='flash_attention_2', torch_dtype=torch.bfloat16,
            config=config, low_cpu_mem_usage=False, local_files_only=local_files_only)
        self.model.model.num_history = self.num_history
        self.model.requires_grad_(False)
        self.model.to(self.device)
        self.model.eval()
        self.model.reset(1)
        self.helper = evaluator_module.VLNEvaluator.__new__(evaluator_module.VLNEvaluator)
        self.helper.image_processor = self.model.get_vision_tower().image_processor
        self.helper.actions2idx = OrderedDict({'STOP': [0], '↑': [1], '←': [2], '→': [3]})
        self.helper.conjunctions = ['you can see ', 'in front of you is ', 'there is ',
                                    'you can spot ', 'you are toward the ', 'ahead of you is ', 'in your sight is ']
        # Preserve the upstream instruction template verbatim.
        prompt = '<video>\nYou are an autonomous navigation assistant. Your task is to <instruction>. Devise an action sequence to follow the instruction using the four actions: TURN LEFT (←) or TURN RIGHT (→) by 15 degrees, MOVE FORWARD (↑) by 25 centimeters, or STOP.'
        self._conversation = [{'from': 'human', 'value': prompt}, {'from': 'gpt', 'value': ''}]
        commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        self.provenance = {'upstream_commit': commit.stdout.strip() if commit.returncode == 0 else None,
                           'evaluator_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                           'model_path': str(model_path), 'device': str(self.device),
                           'model_load_seconds': time.perf_counter() - started,
                           'num_frames': self.num_frames, 'num_history': self.num_history,
                           'num_future_steps': self.num_future_steps,
                           'generation': {'do_sample': False, 'num_beams': 1, 'max_new_tokens': 10000,
                                          'use_cache': True, 'return_dict_in_generate': True}}
        tower = self.model.get_vision_tower()
        vision_source = getattr(tower, 'vision_tower_name', None)
        self.asset_provenance = {
            'scope': 'on-disk checkpoint and vision cache identities after model load; assets must remain immutable during a run',
            'checkpoint': _model_assets(model_path),
            'vision': (_model_assets(vision_source) if vision_source else
                       {'status': 'unresolved', 'scope': 'vision asset source was not exposed'})}
        self._active = False
        self.last_diagnostics = {}
        self._stats = {}

    def reset(self, task, seed):
        np, torch = self._np, self._torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model.reset_for_env(0)
        torch.cuda.reset_peak_memory_stats(self.device)
        self._task = task
        self._step = 0
        self._rgb, self._depth, self._pose, self._intrinsic = [], [], [], []
        self._time_ids, self._actions = [], []
        self._output_ids, self._past = None, None
        self._active = True
        self.last_diagnostics = {}
        self._stats = {'inference_calls': 0, 'inference_seconds': 0.0,
                       'invalid_output_count': 0, 'history_generation_steps': [],
                       'maximum_input_frames': 0, 'provenance': self.provenance}

    def act(self, observation):
        if not self._active:
            raise RuntimeError('reset(task, seed) is required before act()')
        if observation.step != self._step:
            raise ValueError(f'Expected observation step {self._step}, got {observation.step}')
        np, torch = self._np, self._torch
        s = observation.sensors
        required = {'rgb', 'depth_m', 'gps', 'compass', 'height', 'camera_height', 'intrinsic',
                    'depth_min_m', 'depth_max_m', 'forward_step_m', 'turn_angle_deg'}
        if not required.issubset(s):
            raise ValueError(f'Missing StreamVLN observation fields: {sorted(required - set(s))}')
        if not np.isclose(s['forward_step_m'], 0.25, rtol=0, atol=1e-6) or not np.isclose(s['turn_angle_deg'], 15, rtol=0, atol=1e-6):
            raise ValueError('StreamVLN prompt requires 0.25-m forward and 15-degree turns; this backend advertises different action semantics')
        self.model.eval()
        step = self._step
        self._time_ids.append(step)
        rgb = np.asarray(s['rgb'])
        depth_min, depth_max = float(s['depth_min_m']), float(s['depth_max_m'])
        if depth_max <= depth_min:
            raise ValueError('Invalid observation depth calibration')
        # Habitat-Lab normalizes before upstream filter_depth; preserve that
        # order exactly even though the public sensor contract exposes metres.
        depth = np.clip(np.asarray(s['depth_m'], dtype=np.float32), depth_min, depth_max)
        depth = (depth - depth_min) / (depth_max - depth_min)
        depth = self._filter_depth(depth.reshape(depth.shape[:2]), blur_type=None)
        depth = (depth * (depth_max - depth_min) + depth_min) * 1000
        x, y = np.asarray(s['gps'], dtype=np.float32)
        yaw = np.asarray(s['compass'], dtype=np.float32).reshape(-1)[0]
        camera_position = np.array([x, -y, float(s['camera_height']) + s['height']])
        transform = self.helper.xyz_yaw_to_tf_matrix(camera_position, yaw)
        image = self._Image.fromarray(rgb).convert('RGB')
        image_size = image.size
        pixels = self.helper.image_processor.preprocess(images=image, return_tensors='pt')['pixel_values'][0]
        depth_pixels, resize = self.helper.preprocess_depth_image(
            self._Image.fromarray(depth.astype(np.uint16), mode='I;16'), do_depth_scale=True)
        intrinsic = self.helper.preprocess_instrinsic(np.asarray(s['intrinsic']), image_size, resize)
        self._rgb.append(pixels)
        self._depth.append(torch.from_numpy(depth_pixels).float())
        self._pose.append(torch.from_numpy(transform) @ self.helper.get_axis_align_matrix())
        self._intrinsic.append(torch.from_numpy(intrinsic).float())
        diagnostics = {'step': step, 'generated': False, 'queued_before': len(self._actions)}
        if not self._actions:
            if self._output_ids is None:
                sources = copy.deepcopy(self._conversation)
                sources[0]['value'] = sources[0]['value'].replace(' Where should you go next to stay on track?', ' Please devise an action sequence to follow the instruction which may include turning left or right by a certain degree, moving forward by a certain distance or stopping once the task is complete.')
                if step != 0:
                    sources[0]['value'] += f' These are your historical observations {self._utils.DEFAULT_MEMORY_TOKEN}.'
                sources[0]['value'] = sources[0]['value'].replace(self._utils.DEFAULT_VIDEO_TOKEN + '\n', '')
                sources[0]['value'] = sources[0]['value'].replace('<instruction>.', self._task.instruction)
                add_system = True
            else:
                sources = [{'from': 'human', 'value': ''}, {'from': 'gpt', 'value': ''}]
                add_system = False
            inputs, conversations = self.helper.preprocess_qwen([sources], self.tokenizer, True, add_system=add_system)
            if self._output_ids is not None:
                inputs = torch.cat([self._output_ids, inputs.to(self._output_ids.device)], dim=1)
            images, depths, poses, intrinsics = self._rgb[-1:], self._depth[-1:], self._pose[-1:], self._intrinsic[-1:]
            if step != 0 and step % self.num_frames == 0:
                stride = self.num_future_steps if self.num_history is None else self._time_ids[0] // self.num_history
                history = slice(0, self._time_ids[0], stride)
                images, depths = self._rgb[history] + images, self._depth[history] + depths
                poses, intrinsics = self._pose[history] + poses, self._intrinsic[history] + intrinsics
                self._stats['history_generation_steps'].append(step)
            data = {'images': torch.stack(images).unsqueeze(0), 'depths': torch.stack(depths).unsqueeze(0),
                    'poses': torch.stack(poses).unsqueeze(0), 'intrinsics': torch.stack(intrinsics).unsqueeze(0),
                    'inputs': inputs, 'env_id': 0, 'time_ids': [self._time_ids], 'task_type': [0]}
            data = self._utils.dict_to_cuda(data, self.device)
            for key in ['images', 'depths', 'poses', 'intrinsics']:
                data[key] = data[key].to(torch.bfloat16)
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(**data, do_sample=False, num_beams=1, max_new_tokens=10000,
                                             use_cache=True, return_dict_in_generate=True, past_key_values=self._past)
            torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - started
            self._output_ids, self._past = output.sequences, output.past_key_values
            raw = self.tokenizer.batch_decode(self._output_ids, skip_special_tokens=False)[0].strip()
            self._actions = self.helper.parse_actions(raw)
            invalid = not self._actions
            diagnostics.update(generated=True, raw_text=raw, parsed_actions=list(self._actions),
                               input_conversations=conversations, input_frames=len(images),
                               time_ids=list(self._time_ids), inference_seconds=elapsed, invalid_output=invalid)
            self._stats['inference_calls'] += 1
            self._stats['inference_seconds'] += elapsed
            self._stats['maximum_input_frames'] = max(self._stats['maximum_input_frames'], len(images))
            if invalid:
                self._stats['invalid_output_count'] += 1
                self._actions = [0]  # Preserve the upstream invalid-output STOP fallback.
        code = self._actions.pop(0)
        action = {0: Action.STOP, 1: Action.FORWARD, 2: Action.LEFT, 3: Action.RIGHT}[code]
        self._step += 1
        if self._step % self.num_frames == 0:
            self.model.reset_for_env(0)
            self._output_ids, self._past, self._time_ids = None, None, []
        self.last_diagnostics = dict(diagnostics, action=action.value, queued_after=len(self._actions))
        if action == Action.STOP:
            self._active = False
        return action

    @property
    def stats(self):
        stats = dict(self._stats)
        if getattr(self, 'model', None) is not None:
            stats['peak_gpu_allocated_bytes'] = self._torch.cuda.max_memory_allocated(self.device)
            stats['peak_gpu_reserved_bytes'] = self._torch.cuda.max_memory_reserved(self.device)
        return stats

    def close(self):
        self._active = False
        if hasattr(self, '_rgb'):
            self._rgb, self._depth, self._pose, self._intrinsic = [], [], [], []
            self._actions, self._time_ids = [], []
            self._output_ids, self._past = None, None
        if getattr(self, 'helper', None) is not None:
            self.helper = None
        if getattr(self, 'model', None) is not None:
            self.model = None
        if hasattr(self, '_torch'):
            self._torch.cuda.empty_cache()
