"""Content identities for optional adapters, without ML runtime dependencies."""
import hashlib
import json
from pathlib import Path


def file_identity(path):
    """Hash a regular file and reject detectable changes during the read.

    This identifies bytes on disk, not loaded tensors. Assets must remain
    immutable throughout a run; no mtime-only digest cache is used.
    """
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError('Asset must be a regular file: ' + str(path))
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    after = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if any(getattr(before, name) != getattr(after, name) for name in fields):
        raise RuntimeError('Asset changed while hashing: ' + str(path))
    return {'path': str(path), 'bytes': after.st_size, 'sha256': digest.hexdigest()}


def model_directory_identity(path):
    """Identify local model files and indexed shards, excluding cache metadata.

    Directory identity includes relative names, sizes, and content hashes, so
    relocation does not change it. It does not claim to cover dependencies
    referenced outside this directory or identify in-memory model tensors.
    """
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Model assets must be a directory: ' + str(root))
    extensions = {'.json', '.bin', '.safetensors', '.model', '.txt', '.tiktoken', '.py'}
    paths = {path.name: path for path in root.iterdir()
             if path.is_file() and path.suffix in extensions}
    for name, path in list(paths.items()):
        if name.endswith('.index.json'):
            index = json.loads(path.read_text(encoding='utf-8'))
            weight_map = index.get('weight_map', {}) if isinstance(index, dict) else {}
            if not isinstance(weight_map, dict):
                raise ValueError('Invalid checkpoint weight_map: ' + name)
            for shard in weight_map.values():
                if not isinstance(shard, str) or not shard:
                    raise ValueError('Invalid checkpoint shard filename: ' + name)
                relative = Path(shard)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Checkpoint shard must remain inside its model directory: ' + shard)
                paths[relative.as_posix()] = root / relative
    assets = {name: file_identity(path) for name, path in sorted(paths.items())}
    if not assets:
        raise ValueError('No model assets found in ' + str(root))
    content = {name: {key: item[key] for key in ('bytes', 'sha256')}
               for name, item in assets.items()}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True,
                           separators=(',', ':')).encode('utf-8')).hexdigest()
    return {'root': str(root), 'content_sha256': digest, 'files': assets,
            'scope': 'top-level local model/config/tokenizer/code files and weight_map-indexed shards; not in-memory tensors or external dependencies'}
