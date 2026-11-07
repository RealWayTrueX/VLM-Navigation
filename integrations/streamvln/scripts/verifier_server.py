#!/usr/bin/env python3
"""Stop-verifier service: goal checklist, V-JEPA 2.1 keyframe memory and two-stage stop verification.

Runs in its own environment on the evaluator's GPU and answers the StreamVLN evaluation
processes over a Unix socket (verifier_protocol); see the SV experiment record. Per
episode it keeps the checklist and a bounded first-in-first-out keyframe memory. At a
proposed stop, stage 1 shows the judge the current view; if conditions remain unknown,
stage 2 adds two earlier views (the most recent ones, or the ones retrieved by V-JEPA
similarity) under the same decision rule. For look-back stopping (SV2 record) the
'lookback' variant skips the checklist, and at the agent's stop the judge picks, in two
presentation orders, which of the current view and a few earlier keyframes (thinned by
V-JEPA similarity) best matches where the instruction ends. All model calls are serialised
on one GPU. Every request is written to an audit log and the pictures behind each
verification are saved as small JPEGs.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import socketserver
import sys
import threading
import time
from pathlib import Path

import jepa_memory
import verifier_prompts
from verifier_protocol import PROTOCOL, decode_image, receive_message, send_message

GATE_MODES = ('recent', 'jepa')
VARIANTS = ('checklist', 'arrival_only', 'current_only', 'lookback')
SERVER_FILES = ('verifier_server.py', 'verifier_protocol.py', 'verifier_prompts.py', 'jepa_memory.py',
                'qwen_judge.py')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class Verifier:
    """Protocol handlers; ``judge`` needs ``ask(prompt, images)``, ``encoder`` needs ``embed(images)``."""

    def __init__(self, judge, encoder, audit_dir=None, identity=None):
        self.judge, self.encoder = judge, encoder
        self.identity = identity or {}
        self.audit_dir = Path(audit_dir) if audit_dir else None
        self.episodes = {}
        self.saved = 0  # verify requests with audit images, numbered across all runs of the service
        self.lock = threading.Lock()
        if self.audit_dir:
            (self.audit_dir / 'images').mkdir(parents=True, exist_ok=True)

    def handle(self, request):
        handlers = {'ping': self.ping, 'begin_episode': self.begin_episode, 'add_keyframe': self.add_keyframe,
                    'verify': self.verify, 'lookback': self.lookback, 'end_episode': self.end_episode}
        op = request.get('op')
        if request.get('protocol') != PROTOCOL:
            return {'error': f"protocol mismatch: {request.get('protocol')} != {PROTOCOL}"}
        if op not in handlers:
            return {'error': f'unknown op {op!r}'}
        started = time.perf_counter()
        reply = handlers[op](request)
        reply['seconds'] = time.perf_counter() - started
        self._audit(request, reply)
        return reply

    def ping(self, request):
        return {'identity': self.identity}

    def begin_episode(self, request):
        key, variant = request['episode_key'], request.get('variant', 'checklist')
        if request.get('mode') not in GATE_MODES or variant not in VARIANTS:
            return {'error': f"unsupported mode {request.get('mode')!r} or variant {variant!r}"}
        state = {'instruction': request['instruction'], 'mode': request['mode'], 'variant': variant,
                 'capacity': int(request.get('capacity', 64)), 'steps': [], 'images': [], 'embeddings': []}
        reply_text, parsed = '', True
        if variant in ('arrival_only', 'lookback'):
            state['conditions'] = []
        else:
            with self.lock:
                reply_text = self.judge.ask(verifier_prompts.checklist_prompt(state['instruction']))
            state['conditions'], parsed = verifier_prompts.parse_checklist(reply_text)
        self.episodes[key] = state
        return {'conditions': state['conditions'], 'checklist_parsed': parsed, 'raw': reply_text}

    def add_keyframe(self, request):
        state = self.episodes[request['episode_key']]
        image = decode_image(request['image'])
        embedding = None
        if state['mode'] == 'jepa':
            with self.lock:
                embedding = self.encoder.embed([image])[0]
        state['steps'].append(int(request['step']))
        state['images'].append(image)
        state['embeddings'].append(embedding)
        while len(state['steps']) > state['capacity']:
            for field in ('steps', 'images', 'embeddings'):
                state[field].pop(0)
        return {'stored': len(state['steps'])}

    def _ask(self, state, images, steps_back):
        if state['variant'] == 'arrival_only':
            prompt = verifier_prompts.arrival_only_prompt(state['instruction'], steps_back)
        else:
            prompt = verifier_prompts.verify_prompt(state['instruction'], state['conditions'], steps_back)
        with self.lock:
            reply_text = self.judge.ask(prompt, images)
        verdict = verifier_prompts.parse_verdict(reply_text, len(state['conditions']))
        verdict['decision'] = verifier_prompts.decide(verdict['states'], verdict['arrival'])
        verdict['raw'] = reply_text
        return verdict

    def _evidence(self, state, step, current, budget, tau):
        if state['mode'] == 'recent':
            return jepa_memory.select_recent(state['steps'], step, budget)
        with self.lock:
            current_embedding = self.encoder.embed([current])[0]
        indexed = [index for index, value in enumerate(state['embeddings']) if value is not None]
        chosen = jepa_memory.select_retrieved([state['embeddings'][index] for index in indexed],
                                              [state['steps'][index] for index in indexed],
                                              current_embedding, step, k=budget, tau=tau)
        return [indexed[index] for index in chosen]

    def verify(self, request):
        state = self.episodes[request['episode_key']]
        step = int(request['step'])
        current = decode_image(request['image'])
        stage1 = self._ask(state, [current], [])
        reply = {'stage1': stage1, 'stage': 1, 'evidence_steps': [], 'decision': stage1['decision']}
        if stage1['decision'] == 'unresolved' and state['variant'] != 'current_only':
            chosen = self._evidence(state, step, current, int(request.get('budget', 2)),
                                    float(request.get('tau', 0.95)))
            if chosen:
                steps_back = [step - state['steps'][index] for index in chosen]
                stage2 = self._ask(state, [current] + [state['images'][index] for index in chosen], steps_back)
                reply.update(stage2=stage2, stage=2, decision=stage2['decision'],
                             evidence_steps=[state['steps'][index] for index in chosen])
        if reply['decision'] == 'unresolved':
            policy = request.get('unresolved', 'reject')
            reply.update(decision=policy, unresolved_policy_applied=True)
        reply['images'] = self._save_images(
            request['episode_key'], step, current,
            [state['images'][state['steps'].index(s)] for s in reply['evidence_steps']])
        return reply

    def lookback(self, request):
        """The earlier keyframe chosen in both presentation orders, or None (SV2 record).

        Candidates arrive latest first. One is dropped if it left the bounded memory or if its
        V-JEPA cosine similarity to the current view or to a kept keyframe exceeds tau; at most
        max_candidates are kept. The views are shown in time order (current last) and again in
        reverse order, with the letters reassigned.
        """
        state = self.episodes[request['episode_key']]
        step = int(request['step'])
        current = decode_image(request['image'])
        tau, limit = float(request.get('tau', 0.90)), int(request.get('max_candidates', 3))
        with self.lock:
            kept = [self.encoder.embed([current])[0]]
        shown = []
        for candidate in request['candidates']:
            if candidate not in state['steps'] or len(shown) == limit:
                continue
            embedding = state['embeddings'][state['steps'].index(candidate)]
            if max(float(embedding @ other) for other in kept) > tau:
                continue
            kept.append(embedding)
            shown.append(candidate)
        reply = {'shown_steps': shown, 'chosen_step': None, 'answers': []}
        if shown:
            images = {s: state['images'][state['steps'].index(s)] for s in shown}
            images[step] = current
            order = sorted(shown) + [step]
            for presented in (order, order[::-1]):
                prompt = verifier_prompts.lookback_prompt(state['instruction'], len(presented))
                with self.lock:
                    text = self.judge.ask(prompt, [images[s] for s in presented])
                view = verifier_prompts.parse_view(text, len(presented))
                reply['answers'].append({'order': presented, 'raw': text,
                                         'step': None if view is None else presented[view]})
            picks = [answer['step'] for answer in reply['answers']]
            if picks[0] is not None and picks[0] == picks[1] and picks[0] != step:
                reply['chosen_step'] = picks[0]
        reply['images'] = self._save_images(request['episode_key'], step, current,
                                            [state['images'][state['steps'].index(s)] for s in shown])
        return reply

    def end_episode(self, request):
        self.episodes.pop(request['episode_key'], None)
        return {'ended': True}

    def _save_images(self, key, step, current, evidence):
        """Thumbnails of the pictures the judge saw; the running number keeps later runs from
        overwriting earlier ones, and the names go into the audited reply."""
        if not self.audit_dir:
            return []
        with self.lock:
            self.saved += 1
            number = self.saved
        stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', key)[-120:]
        names = []
        for name, image in [('current', current)] + [(f'evidence{i}', im) for i, im in enumerate(evidence, 1)]:
            thumbnail = image.copy()
            thumbnail.thumbnail((320, 240))
            names.append(f'{number:06d}_{stem}_step{step:03d}_{name}.jpg')
            thumbnail.save(self.audit_dir / 'images' / names[-1], quality=85)
        return names

    def _audit(self, request, reply):
        if not self.audit_dir:
            return
        record = {key: value for key, value in request.items() if key != 'image'}
        record['reply'] = {key: value for key, value in reply.items() if key != 'identity'}
        record['time'] = time.time()
        with self.lock, open(self.audit_dir / 'requests.jsonl', 'a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        while True:
            try:
                request = receive_message(self.request)
            except (ConnectionError, OSError):
                return
            try:
                reply = self.server.verifier.handle(request)
            except Exception as error:  # report to the client, keep serving other processes
                reply = {'error': f'{type(error).__name__}: {error}'}
            send_message(self.request, reply)


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def serve(verifier, socket_path):
    path = Path(socket_path)
    if path.exists():
        path.unlink()
    server = _Server(str(path), _Handler)
    server.verifier = verifier
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--socket', required=True)
    parser.add_argument('--judge', required=True, help='Qwen2.5-VL-7B-Instruct snapshot directory')
    parser.add_argument('--judge-revision', required=True)
    parser.add_argument('--encoder-checkpoint', required=True)
    parser.add_argument('--encoder-code', required=True, help='facebookresearch/vjepa2 checkout')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--audit-dir')
    parser.add_argument('--identity-out', help='Write the identity record here as JSON')
    args = parser.parse_args(argv)
    import torch
    import transformers
    from qwen_judge import QwenJudge
    here = Path(__file__).resolve().parent
    sums = Path(args.encoder_checkpoint).with_name('SHA256SUMS')
    listed = {line.split()[1].lstrip('./'): line.split()[0] for line in sums.read_text().splitlines()} \
        if sums.is_file() else {}
    judge_sums = Path(args.judge) / 'SHA256SUMS'  # SHA256 of every weight shard, written at setup
    identity = {
        'protocol': PROTOCOL, 'prompt_version': verifier_prompts.PROMPT_VERSION,
        'prompt_sha256': verifier_prompts.prompt_sha256(),
        'lookback_prompt_version': verifier_prompts.LOOKBACK_PROMPT_VERSION,
        'lookback_prompt_sha256': verifier_prompts.lookback_prompt_sha256(),
        'judge': {'model': 'Qwen/Qwen2.5-VL-7B-Instruct', 'revision': args.judge_revision,
                  'weights_sha256sums_sha256': sha256_file(judge_sums) if judge_sums.is_file() else None},
        'encoder': {'checkpoint': Path(args.encoder_checkpoint).name,
                    'sha256': listed.get(Path(args.encoder_checkpoint).name) or sha256_file(args.encoder_checkpoint)},
        'server_code_sha256': {name: sha256_file(here / name) for name in SERVER_FILES},
        'versions': {'python': sys.version.split()[0], 'torch': torch.__version__,
                     'transformers': transformers.__version__},
        'gpu': torch.cuda.get_device_name(args.device)}
    if args.identity_out:
        Path(args.identity_out).write_text(json.dumps(identity, indent=2) + '\n')
    verifier = Verifier(QwenJudge(args.judge, args.device),
                        jepa_memory.JepaEncoder(args.encoder_checkpoint, args.encoder_code, args.device),
                        args.audit_dir, identity)
    server = serve(verifier, args.socket)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    print(f'READY {args.socket}', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if os.path.exists(args.socket):
            os.unlink(args.socket)
    return 0


if __name__ == '__main__':
    sys.exit(main())
