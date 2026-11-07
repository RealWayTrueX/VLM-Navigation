#!/usr/bin/env python3
"""Wire protocol between the StreamVLN evaluator and the stop-verifier service (SV record).

The evaluator (pinned Python 3.9 environment) and the verifier service (its own
environment with a newer Transformers for Qwen2.5-VL) run as separate processes on
the same node and talk over a Unix socket. Each message is a 4-byte big-endian
length followed by UTF-8 JSON; images travel as base64 PNG. Standard library only,
apart from Pillow and NumPy for encoding images.
"""
import base64
import io
import json
import socket
import struct
import time

PROTOCOL = 'streamvln-stop-verifier-v1'
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def send_message(sock, message):
    payload = json.dumps(message, ensure_ascii=False, allow_nan=False).encode('utf-8')
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError(f'message of {len(payload)} bytes exceeds the protocol limit')
    sock.sendall(struct.pack('>I', len(payload)) + payload)


def _receive_exact(sock, size):
    chunks = []
    while size:
        chunk = sock.recv(min(size, 1 << 20))
        if not chunk:
            raise ConnectionError('verifier connection closed')
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def receive_message(sock):
    (size,) = struct.unpack('>I', _receive_exact(sock, 4))
    if size > MAX_MESSAGE_BYTES:
        raise ValueError(f'message of {size} bytes exceeds the protocol limit')
    return json.loads(_receive_exact(sock, size).decode('utf-8'))


def encode_image(rgb):
    """HxWx3(+) uint8 array or PIL image -> base64 PNG text (lossless)."""
    from PIL import Image
    if not isinstance(rgb, Image.Image):
        import numpy as np
        rgb = Image.fromarray(np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., :3]))
    buffer = io.BytesIO()
    rgb.convert('RGB').save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def decode_image(text):
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(text))).convert('RGB')


class VerifierClient:
    """Blocking client; each evaluator process keeps one connection."""

    def __init__(self, path, timeout=900.0):
        self.path, self.timeout, self.sock = path, timeout, None

    def request(self, op, **fields):
        if self.sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect(self.path)
            self.sock = sock
        send_message(self.sock, dict(fields, op=op, protocol=PROTOCOL))
        reply = receive_message(self.sock)
        if reply.get('error'):
            raise RuntimeError(f"verifier {op} failed: {reply['error']}")
        return reply

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


def wait_until_ready(path, timeout_s, poll_s=5.0, note=None):
    """Ping the service until it answers; returns its identity record. The service's audit
    log keeps the note (the job script marks where each run starts and ends)."""
    deadline = time.monotonic() + timeout_s
    while True:
        client = VerifierClient(path, timeout=30.0)
        try:
            return client.request('ping', **({'note': note} if note else {}))['identity']
        except (OSError, ConnectionError, ValueError):
            if time.monotonic() > deadline:
                raise TimeoutError(f'verifier at {path} not ready after {timeout_s} s')
            time.sleep(poll_s)
        finally:
            client.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Wait until the stop-verifier service answers.')
    parser.add_argument('--socket', required=True)
    parser.add_argument('--timeout', type=float, default=1200.0)
    parser.add_argument('--note', help='Text kept in the service audit log')
    args = parser.parse_args()
    print(json.dumps(wait_until_ready(args.socket, args.timeout, note=args.note), indent=2))
