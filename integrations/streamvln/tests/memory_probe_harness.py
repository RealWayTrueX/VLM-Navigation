#!/usr/bin/env python3
"""CPU replay harness for the memory-probe, stop-gate, look-back, collision-recovery, warm-up and mirror-ensemble
changes in the patched StreamVLN evaluator.

Builds the evaluator twice from a pristine upstream checkout (the pinned commit
in upstream.lock.json): once with the previous patch and once with the current
patch from this repository. Both run ``VLNEvaluator._eval_episode`` against a
synthetic environment and a scripted fake model. No simulator, GPU, weights,
dataset, or R2R episode is involved, so this checks control flow and the exact
model inputs only. It is not a navigation result.

Usage on the server or a development machine with numpy and Pillow:

    python integrations/streamvln/tests/memory_probe_harness.py \
        --upstream "$VLN_STREAMVLN_ROOT"
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / 'scripts'))
import memory_probe  # noqa: E402
import prompt_arms  # noqa: E402
import stop_gate  # noqa: E402
import lookback  # noqa: E402
import collision_recovery  # noqa: E402
import warmup  # noqa: E402
import mirror_ensemble  # noqa: E402
from eval_support import valid_completed  # noqa: E402

UPSTREAM = None  # set by main() or the VLN_STREAMVLN_ROOT environment variable
EVAL_PATH = 'streamvln/streamvln_eval.py'
# Upstream's phrases that name a call's image (VLNEvaluator.conjunctions).
CONJUNCTIONS = ['you can see ', 'in front of you is ', 'there is ', 'you can spot ', 'you are toward the ',
                'ahead of you is ', 'in your sight is ']


# --------------------------------------------------------------------------- stubs
class FakeTensor(np.ndarray):
    def float(self):
        return np.asarray(self, dtype=np.float32).view(FakeTensor)

    def double(self):
        return np.asarray(self, dtype=np.float64).view(FakeTensor)

    def to(self, *args, **kwargs):
        return self

    def unsqueeze(self, dim):
        return np.expand_dims(np.asarray(self), dim).view(FakeTensor)

    @property
    def device(self):
        return 'cpu'


def _tensor(value):
    return np.asarray(value).view(FakeTensor)


def _log_softmax(value, dim=-1):
    value = np.asarray(value, dtype=np.float64)
    shifted = value - value.max(axis=dim, keepdims=True)
    return (shifted - np.log(np.exp(shifted).sum(axis=dim, keepdims=True))).view(FakeTensor)


def _topk(value, k):
    value = np.asarray(value)
    order = np.argsort(-value, kind='stable')[:k]
    return types.SimpleNamespace(values=value[order], indices=order)


class FakeQuaternion:
    def __init__(self, w, x, y, z):
        self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def stub_modules():
    torch = _module('torch', Tensor=FakeTensor, bfloat16='bfloat16', float32='float32',
                    stack=lambda xs, dim=0: np.stack([np.asarray(x) for x in xs], axis=dim).view(FakeTensor),
                    cat=lambda xs, dim=0: np.concatenate([np.asarray(x) for x in xs], axis=dim).view(FakeTensor),
                    from_numpy=_tensor, tensor=lambda data, **kw: _tensor(np.array(data)),
                    device=lambda *args: ('device',) + args, inference_mode=contextlib.nullcontext,
                    manual_seed=lambda seed: None, log_softmax=_log_softmax, topk=_topk,
                    flip=lambda x, dims: np.flip(np.asarray(x), axis=tuple(dims)).copy().view(FakeTensor))
    torch.cuda = types.SimpleNamespace(synchronize=lambda *a: None, max_memory_allocated=lambda *a: 0,
                                       max_memory_reserved=lambda *a: 0, reset_peak_memory_stats=lambda *a: None,
                                       manual_seed_all=lambda seed: None, is_available=lambda: True)
    rnn = _module('torch.nn.utils.rnn', pad_sequence=lambda *a, **k: None)
    utils_nn = _module('torch.nn.utils', rnn=rnn)
    nn = _module('torch.nn', utils=utils_nn)
    torch.nn = nn
    torch_dist = _module('torch.distributed', is_available=lambda: False, is_initialized=lambda: False)
    torch.distributed = torch_dist
    try:
        import quaternion as real_quaternion  # noqa: F401
        quaternion_module = None
    except ImportError:
        def as_float_array(q):
            return np.array([q.w, q.x, q.y, q.z], dtype=np.float64)

        def from_rotation_vector(vector):
            vector = np.asarray(vector, dtype=np.float64)
            angle = float(np.linalg.norm(vector))
            if angle == 0:
                return FakeQuaternion(1, 0, 0, 0)
            axis = vector / angle
            s = math.sin(angle / 2)
            return FakeQuaternion(math.cos(angle / 2), *(axis * s))

        def as_rotation_matrix(q):
            w, x, y, z = as_float_array(q)
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        quaternion_module = _module('quaternion', quaternion=FakeQuaternion, as_float_array=as_float_array,
                                    from_rotation_vector=from_rotation_vector,
                                    as_rotation_matrix=as_rotation_matrix)
    modules = {
        'torch': torch, 'torch.nn': nn, 'torch.nn.utils': utils_nn, 'torch.nn.utils.rnn': rnn,
        'torch.distributed': torch_dist,
        'tqdm': _module('tqdm', tqdm=lambda iterable, **k: iterable),
        'imageio': _module('imageio'), 'imageio.v2': _module('imageio.v2', get_writer=FakeWriter),
        'transformers': _module('transformers', PreTrainedTokenizer=object),
        'transformers.image_utils': _module('transformers.image_utils', to_numpy_array=np.asarray),
        'omegaconf': _module('omegaconf', OmegaConf=types.SimpleNamespace(to_container=lambda c, **k: {},
                                                                          to_yaml=lambda c: '')),
        'depth_camera_filtering': _module('depth_camera_filtering', filter_depth=lambda depth, blur_type=None: depth),
        'habitat': _module('habitat', logger=None, Env=object),
        'habitat_extensions': _module('habitat_extensions', measures=None),
        'habitat.config': _module('habitat.config'),
        'habitat.config.default': _module('habitat.config.default', get_agent_config=lambda c: None),
        'habitat.config.default_structured_configs': _module(
            'habitat.config.default_structured_configs', CollisionsMeasurementConfig=dict,
            FogOfWarConfig=dict, TopDownMapMeasurementConfig=dict),
        'habitat.utils': _module('habitat.utils'),
        'habitat.utils.visualizations': _module('habitat.utils.visualizations', maps=None),
        'habitat.utils.visualizations.utils': _module(
            'habitat.utils.visualizations.utils', images_to_video=lambda *a, **k: None,
            observations_to_image=lambda obs, info: np.zeros((96, 256, 3), np.uint8)),
        'habitat_baselines': _module('habitat_baselines'),
        'habitat_baselines.config': _module('habitat_baselines.config'),
        'habitat_baselines.config.default': _module('habitat_baselines.config.default', get_config=None),
        'model': _module('model'),
        'model.stream_video_vln': _module('model.stream_video_vln', StreamVLNForCausalLM=object),
        'utils': _module('utils'),
        'utils.utils': _module('utils.utils', dict_to_cuda=lambda d, device: d, IMAGE_TOKEN_INDEX=-200,
                               DEFAULT_IMAGE_TOKEN='<image>', DEFAULT_VIDEO_TOKEN='<video>',
                               MEMORY_TOKEN_INDEX=-300, DEFAULT_MEMORY_TOKEN='<memory>'),
        'utils.dist': _module('utils.dist', get_rank=lambda: 0, get_world_size=lambda: 1,
                              init_distributed_mode=lambda args: None),
    }
    if quaternion_module is not None:
        modules['quaternion'] = quaternion_module
    return modules


class FakeWriter:
    instances = []

    def __init__(self, path, **kwargs):
        self.path, self.frames, self.closed = path, [], False
        FakeWriter.instances.append(self)

    def append_data(self, frame):
        self.frames.append(np.asarray(frame).copy())

    def close(self):
        self.closed = True


def load_evaluator(source, name):
    stubs = stub_modules()
    saved = {key: sys.modules.get(key) for key in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return module


def build_sources(upstream, workdir):
    """Pristine upstream evaluator + previous patch, and + current patch."""
    lock = json.loads((BUNDLE / 'upstream.lock.json').read_text())['StreamVLN']
    pristine = subprocess.check_output(['git', '-C', str(upstream), 'show', f"{lock['commit']}:{EVAL_PATH}"])
    sources = {}
    patches = {'previous': BUNDLE / lock['previous_patches'][-1], 'current': BUNDLE / lock['patch']}
    for label, patch in patches.items():
        root = Path(workdir) / label
        (root / 'streamvln').mkdir(parents=True)
        (root / EVAL_PATH).write_bytes(pristine)
        subprocess.run(['git', 'apply', str(patch)], cwd=root, check=True, capture_output=True)
        sources[label] = root / EVAL_PATH
    return sources


# ---------------------------------------------------------------------- simulator
class AgentState:
    def __init__(self, position, rotation):
        self.position, self.rotation = position, rotation


def render(x, z, yaw, size=(12, 16)):
    digest = hashlib.sha256(f'{x:.4f},{z:.4f},{yaw:.4f}'.encode()).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], 'big'))
    return rng.randint(0, 256, size=size + (3,), dtype=np.uint8)


class FakeSim:
    def __init__(self, quaternion, break_restore=False):
        self.q, self.x, self.z, self.yaw = quaternion, 0.0, 0.0, 0.0
        self.break_restore = break_restore
        self.render_calls = []

    def rotation(self, yaw):
        return self.q.from_rotation_vector([0.0, yaw, 0.0])

    def get_agent_state(self):
        return AgentState(np.array([self.x, 0.0, self.z], dtype=np.float32), self.rotation(self.yaw))

    def get_observations_at(self, position, rotation, keep_agent_at_new_pose=False):
        saved = (self.x, self.z, self.yaw)
        yaw = memory_probe.yaw_from_rotation_wxyz(self.q.as_float_array(rotation))
        self.x, self.z, self.yaw = float(position[0]), float(position[2]), yaw
        self.render_calls.append((self.x, self.z, yaw))
        rgb = render(self.x, self.z, yaw)
        if not keep_agent_at_new_pose:
            self.x, self.z, self.yaw = saved
            if self.break_restore:
                self.x += 0.01
        return {'rgb': rgb, 'depth': np.full(rgb.shape[:2] + (1,), 0.5, np.float32)}


class FakeEnv:
    """wall_z: a wall along x; a forward move that would end beyond it leaves the agent in place (no sliding)."""
    def __init__(self, quaternion, max_steps=500, wall_z=None, **kwargs):
        self.sim = FakeSim(quaternion, **kwargs)
        self.max_steps, self.steps, self.episode_over = max_steps, 0, False
        self.wall_z = wall_z

    def observations(self):
        s = self.sim
        return {'rgb': render(s.x, s.z, s.yaw), 'depth': np.full((12, 16, 1), 0.5, np.float32),
                'gps': np.array([-s.z, s.x], np.float32), 'compass': np.array([s.yaw], np.float32)}

    def step(self, action):
        s = self.sim
        if action == 1:
            x, z = s.x - 0.25 * math.sin(s.yaw), s.z - 0.25 * math.cos(s.yaw)
            if self.wall_z is None or z >= self.wall_z - 1e-9:
                s.x, s.z = x, z
        elif action == 2:
            s.yaw += math.radians(15)
        elif action == 3:
            s.yaw -= math.radians(15)
        self.steps += 1
        self.episode_over = action == 0 or self.steps >= self.max_steps
        return self.observations()

    def get_metrics(self):
        distance = math.hypot(self.sim.x - 2.0, self.sim.z + 6.0)
        return {'success': float(distance < 3 and self.episode_over), 'spl': 0.0,
                'oracle_success': float(distance < 3), 'distance_to_goal': distance, 'top_down_map': None}


# -------------------------------------------------------------------------- model
# Small token ids: the reply is '<|im_start|>assistant\n' (three tokens), the actions, '<|im_end|>'.
HEADER, IM_END, VOCAB = [1, 2, 3], 4, 10
ACTION_TOKENS = {'STOP': [5], '↑': [6], '←': [7], '→': [8]}
STOP_ALTERNATIVE_LOGITS = {'↑': 1.0, '←': 2.0, '→': 0.5}  # at a generated STOP: TURN LEFT is the best move


class FakeOutputs:
    def __init__(self, sequences, logits=None, past_key_values=None):
        self.sequences = sequences
        self.past_key_values = object() if past_key_values is None else past_key_values
        if logits is not None:
            self.logits = logits


class FakeCache:
    """A generation cache: the conversation positions the model has processed, in order."""
    def __init__(self, positions):
        self.positions = list(positions)

    def get_seq_length(self):
        return len(self.positions)

    def crop(self, length):
        del self.positions[length:]


def legacy_cache(positions, layers=3, empty=2):
    """The cache generate returns at a session's first call (Transformers 4.45.1): a (key, value) pair per
    decoder layer of the configuration, positions along the sequence axis. Layers that never ran keep empty
    lists, as StreamVLN's do: its config.json names 32 layers in a leftover text_config, its model has 28."""
    key = np.asarray(positions, dtype=np.int64).reshape(1, 1, -1, 1)
    return tuple((_tensor(key), _tensor(key.copy())) for _ in range(layers)) + tuple(([], []) for _ in range(empty))


def cached_positions(past):
    """The conversation positions a cache passed back to generate holds; checks a legacy tuple's layout."""
    if isinstance(past, FakeCache):
        return past.positions
    if not isinstance(past, tuple):
        return []
    filled = [pair for pair in past if not isinstance(pair[0], list)]
    empty = [pair for pair in past[3:] if all(isinstance(t, list) and not t for t in pair)]
    if len(past) != 5 or len(filled) != 3 or len(empty) != 2:
        raise AssertionError('a legacy cache lost its layout')
    if len({tensor.shape[-2] for pair in filled for tensor in pair}) != 1:
        raise AssertionError('the layers of a legacy cache differ in length')
    return [int(p) for p in np.asarray(past[0][0]).reshape(-1)]


class FakeModel:
    """Deterministic policy whose actions depend on every input image's content.

    From ``stop_step`` on it proposes STOP unless STOP is among ``bad_words_ids``; then it
    moves as before, or replies without any action if ``invalid_when_masked``. ``stop_logits``
    ({step: logit}) raises STOP's logit at the first action of that call without changing the reply.
    ``forward_only`` replies with four forward moves at every call before ``stop_step``. ``confidence``
    gives, cycling over calls, the logit of each generated token (the other tokens get -5).
    ``stop_only_mirrored`` proposes STOP only at every second call: the mirrored world's, when the ensemble
    asks twice.

    Like StreamVLN, the model keeps each env's conversation (``curr_t``, ``cache``): one position per input
    token id and one per image. A generation cache passed back must hold a prefix of that conversation.
    """
    def __init__(self, stop_step=72, short_chunk_step=None, invalid_when_masked=False, stop_logits=None,
                 forward_only=False, confidence=(5.0,), stop_only_mirrored=False):
        self.calls, self.stop_step, self.short_chunk_step = [], stop_step, short_chunk_step
        self.invalid_when_masked = invalid_when_masked
        self.forward_only = forward_only
        self.stop_only_mirrored = stop_only_mirrored
        self.stop_logits = stop_logits or {}
        self.confidence = confidence
        self.text = ''
        self.curr_t, self.cache = [0], [{}]

    def eval(self):
        return self

    def reset_for_env(self, idx):
        self.curr_t[idx], self.cache[idx] = 0, {}

    def generate(self, images, inputs, time_ids, **kwargs):
        images = np.asarray(images)
        step = time_ids[0][-1]
        banned = [ids[0] for ids in kwargs.get('bad_words_ids') or []]
        env = kwargs.get('env_id', 0)
        new = [int(token) for token in np.asarray(inputs).reshape(-1)] + [-1] * images.shape[1]
        before = [int(p) for p in self.cache[env]['inputs_embeds'][0]] if self.curr_t[env] else []
        conversation = before + new
        self.cache[env]['inputs_embeds'] = _tensor(np.array([conversation], dtype=np.int64))
        self.curr_t[env] += 1
        past = kwargs.get('past_key_values')
        cached = cached_positions(past)
        if conversation[:len(cached)] != cached:
            raise AssertionError(f'the generation cache at step {step} is not a prefix of the conversation')
        self.calls.append({'step': step, 'images': images.copy(), 'num_views': images.shape[1],
                           'bad_words_ids': kwargs.get('bad_words_ids'), 'inputs': np.asarray(inputs).copy(),
                           'cached': len(cached), 'conversation': len(conversation)})
        stops = not self.stop_only_mirrored or len(self.calls) % 2 == 0
        if step >= self.stop_step and stops and ACTION_TOKENS['STOP'][0] not in banned:
            self.text = 'STOP'
        elif step >= self.stop_step and stops and self.invalid_when_masked:
            self.text = ''
        elif self.forward_only:
            self.text = '↑↑↑↑'
        else:
            digest = hashlib.sha256(images.tobytes()).digest()
            count = 3 if self.short_chunk_step is not None and step >= self.short_chunk_step else 4
            self.text = ''.join('↑↑←→'[b % 4] for b in digest[:count])
        if not kwargs.get('output_logits'):
            return FakeOutputs(_tensor(np.asarray(inputs)))
        actions = ['STOP'] if self.text == 'STOP' else list(self.text)
        tokens = HEADER + [ACTION_TOKENS[action][0] for action in actions] + [IM_END]
        margin = self.confidence[(len(self.calls) - 1) % len(self.confidence)]
        logits = []
        for position, token in enumerate(tokens):
            row = np.full((1, VOCAB), -5.0, dtype=np.float32)
            row[0, token] = margin
            if position == len(HEADER) and step in self.stop_logits:
                row[0, ACTION_TOKENS['STOP'][0]] = self.stop_logits[step]
            if token == ACTION_TOKENS['STOP'][0]:
                for action, value in STOP_ALTERNATIVE_LOGITS.items():
                    row[0, ACTION_TOKENS[action][0]] = value
            logits.append(_tensor(row))
        # The cache holds every input position and every generated token but the last: a legacy tuple at a
        # session's first call, a Cache object when a cache was passed in.
        positions = conversation + tokens[:-1]
        return FakeOutputs(_tensor(np.asarray([tokens], dtype=np.int64)), logits=tuple(logits),
                           past_key_values=legacy_cache(positions) if past is None else FakeCache(positions))


class FakeTokenizer:
    def __init__(self, model):
        self.model = model

    def batch_decode(self, ids, skip_special_tokens=False):
        return [self.model.text]


class FakeProcessor:
    crop_size = {'height': 8, 'width': 8}

    def __init__(self):
        self.outputs = []  # every preprocessed RGB, in call order

    def preprocess(self, images, return_tensors=None):
        array = np.asarray(images.resize((8, 8)), dtype=np.float32) / 255.0
        self.outputs.append(_tensor(array.transpose(2, 0, 1)))
        return {'pixel_values': [self.outputs[-1]]}


def make_evaluator(module, workdir, mode, model, save_video=False, donors=None, memory_seed=0):
    cls = module.VLNEvaluator
    ev = cls.__new__(cls)
    ev.args = types.SimpleNamespace(memory_mode=mode, seed=1, memory_seed=memory_seed)
    ev.device = 'cpu'
    ev.image_processor = FakeProcessor()
    ev.model, ev.tokenizer = model, FakeTokenizer(model)
    ev.conversation = [{'from': 'human', 'value': '<video>\nYou are an autonomous navigation assistant. '
                        'Your task is to <instruction>. Devise an action sequence.'},
                       {'from': 'gpt', 'value': ''}]
    from collections import OrderedDict
    ev.actions2idx = OrderedDict({'STOP': [0], '↑': [1], '←': [2], '→': [3]})
    ev.num_frames, ev.num_history, ev.num_future_steps = 32, 8, 4
    ev._camera_height, ev._min_depth, ev._max_depth = 1.25, 0.0, 10.0
    ev.save_video, ev.output_path = save_video, str(workdir)
    ev.video_writer, ev.memory_display = None, None
    ev.trace_path = Path(workdir) / f'trace_{mode}.jsonl'
    ev.config = types.SimpleNamespace(habitat=types.SimpleNamespace(
        environment=types.SimpleNamespace(max_episode_steps=500)))
    ev.memory_donors = donors or {}
    ev.prompts, ev.phrases = [], []
    ev.stop_gate = stop_gate.StopGate()  # off, as eval_action builds it for --stop_gate none
    ev.lookback = lookback.Lookback()  # off, as for --lookback none
    ev.action_token_ids = dict(ACTION_TOKENS)

    def preprocess_qwen(sources, tokenizer, has_image, add_system=False):
        # As upstream: one draw from the global random stream names the image, appended to the human turn.
        ev.prompts.append(sources[0][0]['value'])
        phrase = random.choice(CONJUNCTIONS) + '<image>'
        ev.phrases.append(phrase)
        value = sources[0][0]['value']
        sources[0][0]['value'] = f'{value} {phrase}.' if value else f'{phrase}.'
        return _tensor(np.zeros((1, 2), np.int64)), [sources[0][0]['value']]
    ev.preprocess_qwen = preprocess_qwen
    key = '["R2R_VLNCE_v1-3","val_unseen","mp3d/s/s.glb","1","9"]'
    ev.active_episode = {'run_id': 'harness', 'config_fingerprint': 'harness', 'episode_key': key,
                         'scene_id': 'mp3d/s/s.glb', 'episode_id': '1', 'instruction_id': '9',
                         'seed': 1, 'rank': 0, 'dataset': 'R2R_VLNCE_v1-3', 'split': 'val_unseen',
                         'episode_instruction': 'walk forward', 'steps': 0, 'actions': [], 'trajectory': []}
    return ev


EPISODE = types.SimpleNamespace(
    instruction=types.SimpleNamespace(instruction_text='walk forward', instruction_id='9'),
    reference_path=[[0.0, 0.0, 0.0], [0.0, 0.0, -2.0], [1.0, 0.0, -4.0], [2.0, 0.0, -6.0]],
    goals=[types.SimpleNamespace(position=[2.0, 0.0, -6.0])], scene_id='mp3d/s/s.glb', episode_id='1')
TURNING_EPISODE = types.SimpleNamespace(
    instruction=types.SimpleNamespace(instruction_text='Turn left at the sofa and stop right there.', instruction_id='9'),
    reference_path=EPISODE.reference_path, goals=EPISODE.goals, scene_id='mp3d/s/s.glb', episode_id='1')
DONOR_PATH = [[5.0, 0.0, 5.0], [7.0, 0.0, 5.0], [9.0, 0.0, 7.0]]
SYMBOLS = {0: 'STOP', 1: '↑', 2: '←', 3: '→'}


def run_episode(module, workdir, mode, quaternion, model=None, **kwargs):
    model = model or FakeModel()
    donors = {'["R2R_VLNCE_v1-3","val_unseen","mp3d/s/s.glb","1","9"]':
              {'donor_key': 'donor-key', 'reference_path': DONOR_PATH}}
    save_video = kwargs.pop('save_video', False)
    memory_seed = kwargs.pop('memory_seed', 0)
    prompt_arm = kwargs.pop('prompt_arm', None)
    gate = kwargs.pop('gate', None)
    look = kwargs.pop('look', None)
    recovery = kwargs.pop('recovery', None)
    warm = kwargs.pop('warm', None)
    ensemble = kwargs.pop('ensemble', None)
    episode = kwargs.pop('episode', EPISODE)
    ev = make_evaluator(module, workdir, mode, model, save_video=save_video, donors=donors, memory_seed=memory_seed)
    if prompt_arm is not None:
        ev.args.prompt_arm = prompt_arm
    if gate is not None:
        ev.stop_gate, ev.decision_logprobs = gate, True  # eval_action turns logits on with the gate
    if look is not None:
        ev.lookback, ev.decision_logprobs = look, True  # and with look-back
    if recovery is not None:
        ev.recovery, ev.decision_logprobs = recovery, True  # and with collision recovery
    if warm is not None:
        ev.warmup = warm
    if ensemble is not None:
        ev.ensemble, ev.decision_logprobs = ensemble, True  # eval_action turns logits on with the ensemble
    env = FakeEnv(quaternion, **kwargs)
    FakeWriter.instances.clear()
    with contextlib.redirect_stdout(io.StringIO()):  # upstream prints prompts and actions
        result = ev._eval_episode(env, episode, 0, env.observations(), np.eye(4))
    writer = FakeWriter.instances[-1] if FakeWriter.instances else None
    return ev, env, model, result, writer


class EvaluatorMemoryProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if UPSTREAM is None:
            raise unittest.SkipTest('Pass --upstream or set VLN_STREAMVLN_ROOT to a pinned StreamVLN checkout')
        cls.temporary = tempfile.TemporaryDirectory(prefix='memory_probe_harness_')
        sources = build_sources(UPSTREAM, cls.temporary.name)
        cls.previous = load_evaluator(sources['previous'], 'streamvln_eval_previous')
        cls.current = load_evaluator(sources['current'], 'streamvln_eval_current')
        cls.quaternion = cls.current.quaternion

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def workdir(self, name):
        path = Path(self.temporary.name) / name
        path.mkdir(exist_ok=True)
        return path

    def test_uniform_mode_reproduces_previous_inputs_and_actions_exactly(self):
        _, _, old_model, old, _ = run_episode(self.previous, self.workdir('old'), 'uniform', self.quaternion)
        ev, _, new_model, new, _ = run_episode(self.current, self.workdir('new'), 'uniform', self.quaternion)
        self.assertEqual(old['actions'], new['actions'])
        self.assertEqual(old['trajectory'], new['trajectory'])
        self.assertEqual(len(old_model.calls), len(new_model.calls))
        for a, b in zip(old_model.calls, new_model.calls):
            self.assertEqual(a['step'], b['step'])
            np.testing.assert_array_equal(a['images'], b['images'])
        sessions = new['memory_probe']['sessions']
        self.assertEqual([s['step'] for s in sessions], [32, 64])
        self.assertEqual(sessions[0]['frame_steps'], list(range(0, 32, 4)))
        self.assertEqual(sessions[1]['frame_steps'], list(range(0, 64, 8)))
        self.assertGreater(new['steps'], 64)
        self.assertTrue(valid_completed(new, 'harness'))

    def test_none_removes_frames_and_memory_sentence(self):
        ev, _, model, result, _ = run_episode(self.current, self.workdir('none'), 'none', self.quaternion)
        session_calls = [c for c in model.calls if c['step'] in (32, 64)]
        self.assertTrue(session_calls)
        self.assertTrue(all(c['num_views'] == 1 for c in model.calls))
        self.assertFalse(any('historical observations' in p for p in ev.prompts))
        self.assertTrue(all(s['injected'] is False for s in result['memory_probe']['sessions']))

    def test_recent_and_oracle_feed_the_selected_own_frames(self):
        uniform_ev, _, uniform_model, uniform, _ = run_episode(
            self.current, self.workdir('u2'), 'uniform', self.quaternion)
        for mode in ('recent', 'oracle'):
            ev, _, model, result, _ = run_episode(self.current, self.workdir(mode), mode, self.quaternion)
            first = result['memory_probe']['sessions'][0]
            self.assertEqual(first['step'], 32)
            self.assertEqual(len(first['frame_steps']), 8)
            if mode == 'recent':
                self.assertEqual(first['frame_steps'], list(range(24, 32)))
            else:
                self.assertIn('anchor_steps', first)
                self.assertTrue(set(first['anchor_steps']) <= set(first['frame_steps']))
            # Before step 32 nothing differs: same prefix of actions and identical first inputs.
            self.assertEqual(result['actions'][:32], uniform['actions'][:32])
            call = next(c for c in model.calls if c['step'] == 32)
            self.assertEqual(call['num_views'], 9)
            # Memory views are exactly the observations processed at the selected steps.
            for slot, step in enumerate(first['frame_steps']):
                np.testing.assert_array_equal(call['images'][0, slot], ev.image_processor.outputs[step])
            np.testing.assert_array_equal(call['images'][0, 8], ev.image_processor.outputs[32])

    def test_foreign_renders_donor_route_and_restores_pose(self):
        ev, env, model, result, _ = run_episode(self.current, self.workdir('foreign'), 'foreign', self.quaternion)
        record = result['memory_probe']
        self.assertEqual(record['donor_key'], 'donor-key')
        self.assertEqual(record['pose_restore_max_abs_error'], 0.0)
        self.assertEqual(len(env.sim.render_calls), 8)
        call = next(c for c in model.calls if c['step'] == 32)
        expected = [FakeProcessor().preprocess(images=Image.fromarray(render(x, z, yaw)))['pixel_values'][0]
                    for x, z, yaw in env.sim.render_calls]
        for slot in range(8):
            np.testing.assert_array_equal(call['images'][0, slot], expected[slot])
            np.testing.assert_array_equal(call['images'][0, slot], ev.image_processor.outputs[slot])
        # Donor views follow the donor route: first sample is the donor start pose.
        self.assertEqual(env.sim.render_calls[0][:2], (5.0, 5.0))
        self.assertEqual(result['trajectory'][0]['position'], [0.0, 0.0, 0.0])
        _, _, _, uniform, _ = run_episode(self.current, self.workdir('u3'), 'uniform', self.quaternion)
        self.assertEqual(result['actions'][:32], uniform['actions'][:32])

    def test_format_preserving_controls_keep_format_and_change_only_slot_content(self):
        _, _, _, uniform, _ = run_episode(self.current, self.workdir('u4'), 'uniform', self.quaternion)
        uniform_first = uniform['memory_probe']['sessions'][0]['frame_steps']
        for mode in ('current', 'shuffle', 'reverse', 'black'):
            ev, _, model, result, _ = run_episode(self.current, self.workdir(mode), mode, self.quaternion)
            self.assertTrue(any('historical observations' in p for p in ev.prompts), mode)
            first = result['memory_probe']['sessions'][0]
            self.assertEqual(first['step'], 32)
            call = next(c for c in model.calls if c['step'] == 32)
            self.assertEqual(call['num_views'], 9, mode)
            self.assertEqual(result['actions'][:32], uniform['actions'][:32], mode)
            if mode == 'current':
                self.assertEqual(first['frame_steps'], [32] * 8)
                for slot in range(8):
                    np.testing.assert_array_equal(call['images'][0, slot], ev.image_processor.outputs[32])
            elif mode == 'reverse':
                self.assertEqual(first['frame_steps'], uniform_first[::-1])
            elif mode == 'shuffle':
                self.assertEqual(sorted(first['frame_steps']), uniform_first)
                self.assertNotEqual(first['frame_steps'], uniform_first)
                self.assertEqual(first['memory_seed'], 0)
                for slot, step in enumerate(first['frame_steps']):
                    np.testing.assert_array_equal(call['images'][0, slot], ev.image_processor.outputs[step])
            elif mode == 'black':
                self.assertIsNone(first['frame_steps'])
                self.assertEqual(first['geometry_steps'], uniform_first)
                for slot in range(8):
                    self.assertTrue(np.all(np.asarray(call['images'][0, slot]) == np.asarray(call['images'][0, 0])))
                    self.assertFalse(np.array_equal(call['images'][0, slot], ev.image_processor.outputs[32]))
        # A different memory seed gives a different, still valid, shuffle.
        _, _, _, other, _ = run_episode(self.current, self.workdir('shuffle2'), 'shuffle', self.quaternion, memory_seed=1)
        first_other = other['memory_probe']['sessions'][0]['frame_steps']
        self.assertEqual(sorted(first_other), uniform_first)
        self.assertEqual(other['memory_probe']['sessions'][0]['memory_seed'], 1)

    def test_foreign_render_that_moves_agent_is_a_technical_error(self):
        with self.assertRaisesRegex(RuntimeError, 'memory_probe_render_moved_agent'):
            run_episode(self.current, self.workdir('broken'), 'foreign', self.quaternion, break_restore=True)

    def test_misaligned_session_raises_clear_error(self):
        model = FakeModel(stop_step=200, short_chunk_step=20)
        with self.assertRaisesRegex(ValueError, 'memory_session_misaligned'):
            run_episode(self.current, self.workdir('misaligned'), 'uniform', self.quaternion, model=model)

    def test_video_strip_shows_memory_frames_with_constant_frame_size(self):
        _, _, _, result, writer = run_episode(self.current, self.workdir('video'), 'uniform',
                                              self.quaternion, save_video=True)
        shapes = {frame.shape for frame in writer.frames}
        self.assertEqual(len(shapes), 1)
        self.assertEqual(len(writer.frames), result['steps'] + 1)

    def test_text_arm_injects_only_at_scheduled_calls(self):
        base_ev, _, _, base, _ = run_episode(self.current, self.workdir('arm_none'), 'uniform', self.quaternion)
        arm_ev, _, _, arm, _ = run_episode(self.current, self.workdir('arm_reins'), 'uniform', self.quaternion,
                                           prompt_arm='reins_reminder_v1')
        reminder = prompt_arms.injected_text('reins_reminder_v1', 2, EPISODE.instruction.instruction_text)
        self.assertTrue(reminder.endswith('The instruction is: walk forward'))
        self.assertGreater(len(base_ev.prompts), 13)
        self.assertEqual(len(base_ev.prompts), len(arm_ev.prompts))
        for call, (before, after) in enumerate(zip(base_ev.prompts, arm_ev.prompts), 1):
            if call in (2, 13):
                self.assertEqual((before, after), ('', reminder))
            else:
                self.assertEqual(before, after)
        self.assertEqual(base['prompt_arm'], {'arm': 'none', 'injected_calls': []})
        self.assertEqual(arm['prompt_arm'], {'arm': 'reins_reminder_v1', 'injected_calls': [2, 13]})
        self.assertEqual(base['actions'], arm['actions'])  # the fake policy reads images only
        rows = [json.loads(line) for line in Path(arm_ev.trace_path).read_text().splitlines()]
        injected = [row['prompt_arm_text'] for row in rows if row['status'] == 'generation' and row['prompt_arm_text']]
        self.assertEqual(injected, [reminder, reminder])

    def test_text_arm_at_a_session_start_follows_the_memory_sentence(self):
        prompt_arms.ARMS['harness_session_start'] = {'calls': (9,), 'text': 'Check {instruction}',
                                                     'description': 'harness only'}
        try:
            ev, _, _, result, _ = run_episode(self.current, self.workdir('arm_session'), 'uniform', self.quaternion,
                                              prompt_arm='harness_session_start')
        finally:
            del prompt_arms.ARMS['harness_session_start']
        self.assertEqual(result['prompt_arm']['injected_calls'], [9])
        self.assertIn('historical observations', ev.prompts[8])
        self.assertTrue(ev.prompts[8].endswith('. Check walk forward'))

    def test_trace_rows_carry_memory_sessions(self):
        workdir = self.workdir('trace')
        run_episode(self.current, workdir, 'oracle', self.quaternion)
        rows = [json.loads(line) for line in (workdir / 'trace_oracle.jsonl').read_text().splitlines()]
        generations = [row for row in rows if row['status'] == 'generation']
        sessions = [row for row in generations if row['memory_session']]
        self.assertEqual([row['step'] for row in sessions], [32, 64])
        self.assertTrue(all(row['memory_mode'] == 'oracle' for row in generations))
        self.assertEqual(sessions[0]['input_frames'], 9)

    # ------------------------------------------------------------------ stop gate (patch v6+)
    def needs_gate(self):
        if not hasattr(self.current.VLNEvaluator, '_stop_alternatives'):
            self.skipTest('the current patch has no stop gate')

    def test_gate_off_matches_previous_patch_at_a_stop(self):
        self.needs_gate()
        _, _, old_model, old, _ = run_episode(self.previous, self.workdir('stop_old'), 'uniform', self.quaternion,
                                              model=FakeModel(stop_step=40))
        _, _, new_model, new, _ = run_episode(self.current, self.workdir('stop_new'), 'uniform', self.quaternion,
                                              model=FakeModel(stop_step=40))
        self.assertEqual((old['actions'], old['trajectory']), (new['actions'], new['trajectory']))
        self.assertEqual((new['steps'], new['actions'][-1], new['stop_gate']), (41, 0, None))
        self.assertEqual([c['step'] for c in old_model.calls], [c['step'] for c in new_model.calls])
        self.assertTrue(all(c['bad_words_ids'] is None for c in new_model.calls))

    def test_rejected_stop_takes_best_move_masks_stop_and_realigns_calls(self):
        self.needs_gate()
        _, _, _, plain, _ = run_episode(self.current, self.workdir('gate_off'), 'uniform', self.quaternion,
                                        model=FakeModel(stop_step=40))
        client = StubVerifier(['reject', 'accept'])
        gate = stop_gate.StopGate('recent', client, suppress_steps=8, max_rejections=2)
        workdir = self.workdir('gate_reject')
        ev, env, model, result, _ = run_episode(self.current, workdir, 'uniform', self.quaternion,
                                                model=FakeModel(stop_step=40), gate=gate)
        self.assertEqual(result['actions'][:40], plain['actions'][:40])  # identical before the first stop
        self.assertEqual(result['actions'][40], 2)  # TURN LEFT, the best movement at the rejected STOP
        calls = [c['step'] for c in model.calls]
        self.assertEqual(calls[calls.index(40):], [40, 41, 44, 48, 52])  # 41 executes 3 actions, then the grid
        self.assertEqual([c['step'] for c in model.calls if c['bad_words_ids']], [41, 44, 48])
        self.assertTrue(all(c['bad_words_ids'] == [ACTION_TOKENS['STOP']] for c in model.calls if c['bad_words_ids']))
        self.assertEqual((result['steps'], result['actions'][-1], result['termination_reason']), (53, 0, 'stop'))
        summary = result['stop_gate']
        self.assertEqual({key: summary[key] for key in ('proposed_stops', 'rejected', 'accepted', 'masked')},
                         {'proposed_stops': 2, 'rejected': 1, 'accepted': 1, 'masked': 0})
        first = summary['events'][0]
        self.assertEqual((first['step'], first['fallback_action'], first['masked_until_step']), (40, 2, 49))
        self.assertEqual(max(first['move_logprobs'], key=first['move_logprobs'].get), 2)
        ops = [op for op, _ in client.requests]
        self.assertEqual((ops[0], ops[-1], ops.count('verify')), ('begin_episode', 'end_episode', 2))
        self.assertEqual([fields['step'] for op, fields in client.requests if op == 'add_keyframe'], calls)
        self.assertFalse(any('distance' in name for _, fields in client.requests for name in fields))
        rows = [json.loads(line) for line in (workdir / 'trace_uniform.jsonl').read_text().splitlines()]
        generations = {row['step']: row for row in rows if row['status'] == 'generation'}
        self.assertEqual((generations[41]['chunk_limit'], generations[44]['chunk_limit']), (3, None))
        self.assertEqual([step for step, row in generations.items() if row['stop_masked']], [41, 44, 48])
        self.assertEqual(generations[40]['decision_logprobs']['first_action_position'], 3)
        self.assertEqual([row['decision'] for row in rows if row['status'] == 'stop_gate'], ['reject', 'accept'])
        self.assertTrue(valid_completed(result, 'harness'))

    def test_rejection_before_a_session_start_keeps_memory_sessions_aligned(self):
        self.needs_gate()
        gate = stop_gate.StopGate('recent', StubVerifier(['reject', 'accept']), suppress_steps=8, max_rejections=2)
        _, _, model, result, _ = run_episode(self.current, self.workdir('gate_session'), 'uniform', self.quaternion,
                                             model=FakeModel(stop_step=60), gate=gate)
        calls = [c['step'] for c in model.calls]
        self.assertEqual(calls[calls.index(60):], [60, 61, 64, 68, 72])
        self.assertEqual([s['step'] for s in result['memory_probe']['sessions']], [32, 64])
        self.assertEqual(next(c for c in model.calls if c['step'] == 64)['num_views'], 9)
        self.assertEqual((result['steps'], result['actions'][-1]), (73, 0))

    def test_stop_while_masked_moves_forward_without_asking(self):
        self.needs_gate()
        client = StubVerifier(['reject', 'accept'])
        gate = stop_gate.StopGate('jepa', client, suppress_steps=4, max_rejections=2)
        _, _, model, result, _ = run_episode(self.current, self.workdir('gate_masked'), 'uniform', self.quaternion,
                                             model=FakeModel(stop_step=40, invalid_when_masked=True), gate=gate)
        # 41-44: masked replies without actions become STOP by the official rule; the gate moves forward
        self.assertEqual(result['actions'][40:45], [2, 1, 1, 1, 1])
        self.assertEqual((result['steps'], result['actions'][-1]), (46, 0))
        self.assertEqual(result['stop_gate']['masked'], 4)
        self.assertEqual(sum(op == 'verify' for op, _ in client.requests), 2)
        self.assertEqual(result['invalid_output_count'], 4)


    # ------------------------------------------------------------------ look-back (patch v7+)
    def needs_lookback(self):
        if 'lookback' not in self.current.__dict__:
            self.skipTest('the current patch has no look-back stopping')

    def test_lookback_off_matches_previous_patch(self):
        self.needs_lookback()
        _, _, old_model, old, _ = run_episode(self.previous, self.workdir('look_old'), 'uniform', self.quaternion,
                                              model=FakeModel(stop_step=40))
        _, _, new_model, new, _ = run_episode(self.current, self.workdir('look_new'), 'uniform', self.quaternion,
                                              model=FakeModel(stop_step=40))
        self.assertEqual((old['actions'], old['trajectory']), (new['actions'], new['trajectory']))
        self.assertEqual([c['images'].tobytes() for c in old_model.calls], [c['images'].tobytes() for c in new_model.calls])
        self.assertIsNone(new['lookback'])

    def test_retreat_returns_along_the_own_path_then_stops(self):
        self.needs_lookback()
        _, _, _, plain, _ = run_episode(self.current, self.workdir('retreat_off'), 'uniform', self.quaternion,
                                        model=FakeModel(stop_step=40))
        look = lookback.Lookback('retreat', distance=1.0)
        workdir = self.workdir('retreat')
        _, _, model, result, _ = run_episode(self.current, workdir, 'uniform', self.quaternion,
                                             model=FakeModel(stop_step=40), look=look)
        self.assertEqual(result['actions'][:40], plain['actions'][:40])
        positions = [state['position'] for state in plain['trajectory'][:41]]
        target = lookback.retreat_target(positions, 1.0)
        plan = lookback.return_actions(plain['actions'][:40], positions, target)
        self.assertEqual(result['actions'][40:], plan + [0])
        self.assertEqual([c['step'] for c in model.calls][-1], 40)  # no navigator call during the return
        event = result['lookback']['event']
        self.assertEqual((event['step'], event['target_step'], event['return_actions']), (40, target, len(plan)))
        self.assertLess(event['landing_error_m'], 1e-4)
        self.assertLess(math.dist(result['trajectory'][-1]['position'], positions[target]), 1e-4)
        self.assertEqual((result['steps'], result['termination_reason']), (41 + len(plan), 'stop'))
        rows = [json.loads(line) for line in (workdir / 'trace_uniform.jsonl').read_text().splitlines()]
        self.assertEqual([row['trigger'] for row in rows if row['status'] == 'lookback'], ['stop'])
        self.assertTrue(valid_completed(result, 'harness'))

    def test_early_stop_stops_at_the_first_confident_decision(self):
        self.needs_lookback()
        model = FakeModel(stop_step=72, stop_logits={28: 2.0, 36: 4.5})  # P(STOP) about 0.05, then about 0.38
        look = lookback.Lookback('early', threshold=0.2)
        _, _, _, plain, _ = run_episode(self.current, self.workdir('early_off'), 'uniform', self.quaternion,
                                        model=FakeModel(stop_step=72))
        _, _, model, result, _ = run_episode(self.current, self.workdir('early'), 'uniform', self.quaternion,
                                             model=model, look=look)
        self.assertEqual(result['actions'], plain['actions'][:36] + [0])
        event = result['lookback']['event']
        self.assertEqual((event['step'], event['trigger']), (36, 'early'))
        self.assertGreater(event['stop_probability'], 0.2)
        self.assertNotEqual(event['policy_action'], 0)

    def test_judge_lookback_asks_the_service_and_returns_to_its_choice(self):
        self.needs_lookback()
        _, _, _, plain, _ = run_episode(self.current, self.workdir('judge_off'), 'uniform', self.quaternion,
                                        model=FakeModel(stop_step=40))
        positions = [state['position'] for state in plain['trajectory'][:41]]
        back = lookback.path_back(positions)
        expected = [step for step in (36, 32, 28, 24, 20, 16, 12, 8, 4, 0) if back[step] <= 2.0]
        client = StubVerifier([expected[-1]])
        look = lookback.Lookback('judge', client, window=2.0)
        _, _, _, result, _ = run_episode(self.current, self.workdir('judge'), 'uniform', self.quaternion,
                                         model=FakeModel(stop_step=40), look=look)
        ops = [op for op, _ in client.requests]
        self.assertEqual((ops[0], ops[-1], ops.count('lookback')), ('begin_episode', 'end_episode', 1))
        self.assertEqual(client.requests[0][1]['variant'], 'lookback')
        self.assertEqual([fields['step'] for op, fields in client.requests if op == 'add_keyframe'],
                         list(range(0, 41, 4)))
        asked = dict(client.requests)['lookback']
        self.assertEqual(asked['candidates'], expected)
        self.assertFalse(any('distance' in name for _, fields in client.requests for name in fields))
        self.assertLess(math.dist(result['trajectory'][-1]['position'], positions[expected[-1]]), 1e-4)
        self.assertEqual(result['actions'][-1], 0)


    def needs_recovery(self):
        if 'collision_recovery' not in self.current.__dict__:
            self.skipTest('the current patch has no collision recovery')

    def test_recovery_off_matches_previous_patch_against_a_wall(self):
        self.needs_recovery()
        _, _, old_model, old, _ = run_episode(self.previous, self.workdir('wall_old'), 'uniform', self.quaternion,
                                              model=FakeModel(stop_step=40, forward_only=True), wall_z=-1.0)
        _, _, new_model, new, _ = run_episode(self.current, self.workdir('wall_new'), 'uniform', self.quaternion,
                                              model=FakeModel(stop_step=40, forward_only=True), wall_z=-1.0)
        self.assertEqual((old['actions'], old['trajectory']), (new['actions'], new['trajectory']))
        self.assertAlmostEqual(old['trajectory'][-1]['position'][2], -1.0, places=5)  # stuck at the wall
        self.assertEqual(len(old_model.calls), len(new_model.calls))
        self.assertIsNone(new['recovery'])

    def test_escape_turns_along_a_wall_and_keeps_calls_on_the_grid(self):
        self.needs_recovery()
        workdir = self.workdir('escape')
        _, _, model, result, _ = run_episode(self.current, workdir, 'uniform', self.quaternion,
                                             model=FakeModel(stop_step=40, forward_only=True), wall_z=-1.0,
                                             recovery=collision_recovery.CollisionRecovery('escape', 4))
        escape = [2, 2, 1, 1]  # the reply's left and right turns tie: left
        self.assertEqual(result['actions'][:24], [1] * 8 + escape * 3 + [1] * 4)
        events = result['recovery']['events']
        self.assertEqual([(e['step'], e['side'], e['replaced']) for e in events],
                         [(8, 'left', [1] * 4), (12, 'left', [1] * 4), (16, 'left', [1] * 4)])
        self.assertTrue(all(call['step'] % 4 == 0 for call in model.calls))
        self.assertLess(result['trajectory'][-1]['position'][0], -1.0)  # moved along the wall after 90 degrees
        rows = [json.loads(line) for line in (workdir / 'trace_uniform.jsonl').read_text().splitlines()]
        self.assertEqual([row['step'] for row in rows if row['status'] == 'recovery'], [8, 12, 16])
        self.assertTrue(valid_completed(result, 'harness'))


    def needs_warmup(self):
        if 'warmup' not in self.current.__dict__:
            self.skipTest('the current patch has no warm-up')

    def test_warmup_off_matches_previous_patch(self):
        self.needs_warmup()
        _, _, old_model, old, _ = run_episode(self.previous, self.workdir('warm_old'), 'uniform', self.quaternion)
        _, _, new_model, new, _ = run_episode(self.current, self.workdir('warm_new'), 'uniform', self.quaternion)
        self.assertEqual((old['actions'], old['trajectory']), (new['actions'], new['trajectory']))
        self.assertEqual([c['images'].tobytes() for c in old_model.calls], [c['images'].tobytes() for c in new_model.calls])
        self.assertIsNone(new['warmup'])

    def test_spin_runs_before_the_first_call_and_fills_the_first_memory(self):
        self.needs_warmup()
        ev, _, model, result, _ = run_episode(self.current, self.workdir('spin'), 'uniform', self.quaternion,
                                              warm=warmup.Warmup('spin'))
        self.assertEqual(result['actions'][:32], list(warmup.SPIN))
        self.assertEqual(model.calls[0]['step'], 32)  # the navigator is first asked after the warm-up
        first = result['memory_probe']['sessions'][0]
        self.assertEqual((first['step'], first['frame_steps']), (32, list(range(0, 32, 4))))
        call = model.calls[0]
        self.assertEqual(call['num_views'], 9)
        for slot, step in enumerate(first['frame_steps']):  # the warm-up's own views
            np.testing.assert_array_equal(call['images'][0, slot], ev.image_processor.outputs[step])
        start, back = result['trajectory'][0], result['trajectory'][32]
        self.assertEqual(start['position'], back['position'])  # turning adds no path
        np.testing.assert_allclose(np.abs(start['rotation_wxyz']), np.abs(back['rotation_wxyz']), atol=1e-6)
        self.assertEqual(result['warmup'], warmup.settings('spin'))
        self.assertTrue(valid_completed(result, 'harness'))


    def needs_ensemble(self):
        if 'mirror_ensemble' not in self.current.__dict__:
            self.skipTest('the current patch has no mirror ensemble')

    def test_ensemble_off_matches_previous_patch(self):
        self.needs_ensemble()
        _, _, old_model, old, _ = run_episode(self.previous, self.workdir('ens_old'), 'uniform', self.quaternion)
        _, _, new_model, new, _ = run_episode(self.current, self.workdir('ens_new'), 'uniform', self.quaternion)
        self.assertEqual((old['actions'], old['trajectory']), (new['actions'], new['trajectory']))
        self.assertEqual([c['images'].tobytes() for c in old_model.calls], [c['images'].tobytes() for c in new_model.calls])
        self.assertIsNone(new['ensemble'])

    def test_mirror_asks_again_with_flipped_images_and_the_mirrored_instruction(self):
        self.needs_ensemble()
        ev, _, model, result, _ = run_episode(self.current, self.workdir('mirror'), 'uniform', self.quaternion,
                                              ensemble=mirror_ensemble.MirrorEnsemble('mirror'), episode=TURNING_EPISODE)
        usual, mirrored = model.calls[0::2], model.calls[1::2]
        self.assertEqual([c['step'] for c in usual], [c['step'] for c in mirrored])
        self.assertTrue(all(call['step'] % 4 == 0 for call in model.calls))
        for a, b in zip(usual, mirrored):
            self.assertEqual(a['num_views'], b['num_views'])
            np.testing.assert_array_equal(b['images'], np.flip(a['images'], axis=-1))
        self.assertIn('Turn left at the sofa and stop right there.', ev.prompts[0])
        self.assertIn('Turn right at the sofa and stop right there.', ev.prompts[1])
        self.assertEqual(result['ensemble']['calls'], len(usual))
        self.assertEqual(result['ensemble']['mirrored_chosen'], 0)  # equal confidence: ties keep the usual reply
        self.assertGreater(result['ensemble']['differing_first_actions'], 0)
        self.assertTrue(valid_completed(result, 'harness'))

    def test_the_usual_world_sees_the_prompts_of_the_run_without_the_ensemble(self):
        # Upstream names each call's image with a phrase drawn from the random stream that the evaluator seeds
        # per episode. The mirrored call takes the usual call's phrase and no draw of its own, so with every
        # usual reply executed (equal confidence) the usual world is the run without the ensemble.
        self.needs_ensemble()
        random.seed(7)
        base_ev, _, base_model, base, _ = run_episode(self.current, self.workdir('phrase_off'), 'uniform',
                                                      self.quaternion)
        after_base = random.getstate()
        random.seed(7)
        ev, _, model, result, _ = run_episode(self.current, self.workdir('phrase_on'), 'uniform', self.quaternion,
                                              ensemble=mirror_ensemble.MirrorEnsemble('mirror'))
        self.assertEqual(result['ensemble']['mirrored_chosen'], 0)
        self.assertGreater(len(set(base_ev.phrases)), 1)
        self.assertEqual(ev.phrases[0::2], base_ev.phrases)  # the usual calls draw as without the ensemble
        self.assertEqual(ev.phrases[1::2], ev.phrases[0::2])  # each mirrored call names its image as the usual one
        self.assertEqual(ev.prompts[0::2], base_ev.prompts)
        self.assertEqual([c['images'].tobytes() for c in model.calls[0::2]],
                         [c['images'].tobytes() for c in base_model.calls])
        self.assertEqual(result['actions'], base['actions'])
        self.assertEqual(random.getstate(), after_base)  # the stream ends where it ends without the ensemble

    def test_the_more_confident_reply_is_executed_and_both_conversations_continue_from_it(self):
        self.needs_ensemble()
        workdir = self.workdir('mirror_wins')
        _, _, model, result, _ = run_episode(self.current, workdir, 'uniform', self.quaternion,
                                             model=FakeModel(confidence=(2.0, 5.0)),
                                             ensemble=mirror_ensemble.MirrorEnsemble('mirror'))
        rows = [json.loads(line) for line in (workdir / 'trace_uniform.jsonl').read_text().splitlines()]
        usual = {row['step']: row['parsed_actions'] for row in rows if row['status'] == 'generation'}
        decisions = [row for row in rows if row['status'] == 'ensemble']
        self.assertEqual(sorted(usual), [row['step'] for row in decisions])
        chosen = 0
        for index, row in enumerate(decisions):
            step = row['step']
            differ = usual[step][:1] != row['parsed_actions'][:1]
            self.assertEqual(row['executed'], 'mirrored' if differ else 'usual')  # the mirrored call is more confident
            chosen += differ
            executed = row['parsed_actions'] if differ else usual[step]
            self.assertEqual(result['actions'][step:step + len(executed)], executed)
            if index + 1 < len(decisions) and (step + 4) % 32:  # the next calls continue this session
                reply = HEADER + [ACTION_TOKENS[SYMBOLS[a]][0] for a in executed] + [IM_END]
                mirrored_reply = HEADER + [ACTION_TOKENS[SYMBOLS[mirror_ensemble.MIRROR_ACTION[a]]][0]
                                           for a in executed] + [IM_END]
                next_usual, next_mirrored = model.calls[2 * index + 2], model.calls[2 * index + 3]
                self.assertEqual(next_usual['inputs'][0][:len(reply)].tolist(), reply)
                self.assertEqual(next_mirrored['inputs'][0][:len(mirrored_reply)].tolist(), mirrored_reply)
        self.assertGreater(chosen, 0)
        self.assertEqual(result['ensemble']['mirrored_chosen'], chosen)
        self.assertTrue(valid_completed(result, 'harness'))

    def test_a_reply_is_cut_from_either_cache_format(self):
        self.needs_ensemble()
        drop = self.current.VLNEvaluator._drop_reply
        reply = np.zeros((1, 5), np.int64)  # 9 cached positions: 5 inputs and 4 of the 5 generated tokens
        cut = drop(legacy_cache(range(9)), reply, np.zeros((1, 5, 8)))  # what generate returns first
        self.assertEqual(cached_positions(cut), list(range(5)))  # also checks that the empty layers are kept
        self.assertEqual([tensor.shape[-2] for layer in cut[:3] for tensor in layer], [5] * 6)
        cache = FakeCache(range(9))
        self.assertIs(drop(cache, reply, None), cache)
        self.assertEqual(cache.get_seq_length(), 5)
        with self.assertRaises(ValueError):  # the model's own record disagrees with the cache
            drop(FakeCache(range(9)), reply, np.zeros((1, 6, 8)))

    # ------------------------------------------------------------------ all components (final system)
    def all_components(self, workdir, model, **kwargs):
        for needs in (self.needs_gate, self.needs_recovery, self.needs_warmup, self.needs_ensemble):
            needs()
        gate = stop_gate.StopGate('recent', StubVerifier(['reject', 'accept']), suppress_steps=8, max_rejections=3)
        return run_episode(self.current, self.workdir(workdir), 'uniform', self.quaternion, model=model,
                           warm=warmup.Warmup('spin'), ensemble=mirror_ensemble.MirrorEnsemble('mirror'), gate=gate,
                           recovery=collision_recovery.CollisionRecovery('escape', 4), **kwargs)

    def assert_paired_calls(self, model, result):
        usual, mirrored = model.calls[0::2], model.calls[1::2]
        self.assertEqual([c['step'] for c in usual], [c['step'] for c in mirrored])
        self.assertEqual(usual[0]['step'], 32)  # after the warm-up
        self.assertEqual(result['actions'][:32], list(warmup.SPIN))
        masked = [c['step'] for c in model.calls if c['bad_words_ids']]
        self.assertTrue(masked)
        self.assertEqual(masked[0::2], masked[1::2])  # a masked STOP is masked in both worlds
        self.assertEqual({k: result['stop_gate'][k] for k in ('rejected', 'accepted')}, {'rejected': 1, 'accepted': 1})
        self.assertTrue(valid_completed(result, 'harness'))

    def test_all_components_run_together_at_a_wall(self):
        _, _, model, result, _ = self.all_components('all_wall', FakeModel(stop_step=56, forward_only=True),
                                                     wall_z=-1.0)
        self.assert_paired_calls(model, result)
        self.assertGreater(len(result['recovery']['events']), 0)
        self.assertEqual(result['recovery']['events'][0]['step'], 40)  # four moves to the wall, four blocked

    def test_all_components_run_together_when_the_mirrored_world_stops(self):
        # With these margins the mirrored world's STOP has the higher mean probability (0.501 against at most 0.473).
        _, _, model, result, _ = self.all_components(
            'all_mirror', FakeModel(stop_step=56, confidence=(0.0, 8.0), stop_only_mirrored=True))
        self.assert_paired_calls(model, result)
        first = result['stop_gate']['events'][0]
        self.assertEqual(first['step'], 56)
        # The mirrored world's best move at its STOP is TURN LEFT, which is TURN RIGHT in the real world.
        self.assertEqual(first['fallback_action'], 3)
        self.assertEqual(result['actions'][56], 3)
        self.assertGreater(result['ensemble']['mirrored_chosen'], 0)


class StubVerifier:
    """Verifier client with scripted decisions; records every request."""
    def __init__(self, decisions):
        self.decisions, self.requests = list(decisions), []

    def request(self, op, **fields):
        self.requests.append((op, fields))
        if op == 'begin_episode':
            return {'conditions': ['at the end of the corridor']}
        if op == 'verify':
            stage = {'states': ['unknown'], 'arrival': 'unknown', 'decision': 'unresolved', 'parsed': True}
            return {'decision': self.decisions.pop(0), 'stage': 2, 'evidence_steps': [], 'stage1': stage,
                    'stage2': stage, 'seconds': 0.0}
        if op == 'lookback':
            return {'chosen_step': self.decisions.pop(0), 'shown_steps': fields['candidates'][:3], 'answers': [],
                    'seconds': 0.0}
        return {}


def main():
    global UPSTREAM
    import os
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', default=os.environ.get('VLN_STREAMVLN_ROOT'))
    args, rest = parser.parse_known_args()
    UPSTREAM = args.upstream
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)


if __name__ == '__main__':
    main()
