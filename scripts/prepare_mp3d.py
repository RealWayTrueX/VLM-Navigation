#!/usr/bin/env python3
"""Install authorized Habitat scene members from an official private script.

The caller must already have obtained access and accepted the applicable terms.
No access URL is embedded here. The official script is parsed for its Habitat
task resource; its broad-download main() is deliberately not executed. HTTP
Range transfers retain ZIP64 support and download only requested GLB/navmesh
members. Original navigation meshes are copied unchanged, never regenerated.
"""
import argparse
import ast
import concurrent.futures
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import time
import traceback
import urllib.request
import uuid
import zipfile
import zlib

CODE_ROOT = Path(__file__).resolve().parents[1]
SCENE_RE = re.compile(r'^[A-Za-z0-9]{11}$')


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        os.chmod(temporary, 0o600)
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def official_habitat_url(script):
    """Read literal resource constants, including from Python 2 source.

    Parsing isolated assignments avoids executing downloaded code and does not
    require changing the official original or installing a Python 2 runtime.
    """
    lines = Path(script).read_text(encoding='utf-8').splitlines(keepends=True)
    values = {}
    for key in ('BASE_URL', 'RELEASE_TASKS', 'TASK_FILES'):
        starts = [i for i, line in enumerate(lines) if re.match(r'^' + key + r'\s*=', line)]
        if len(starts) != 1:
            raise ValueError('Official resource assignment missing or ambiguous: ' + key)
        start = starts[0]
        for end in range(start + 1, len(lines) + 1):
            try:
                parsed = ast.parse(''.join(lines[start:end]))
            except SyntaxError:
                continue
            if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.Assign):
                raise ValueError('Unexpected official resource assignment')
            values[key] = ast.literal_eval(parsed.body[0].value)
            break
        else:
            raise ValueError('Unterminated official resource assignment')
    resources = values['TASK_FILES'].get('habitat')
    if not isinstance(resources, list) or len(resources) != 1:
        raise ValueError('Expected one official Habitat task archive')
    url = values['BASE_URL'].rstrip('/') + '/' + values['RELEASE_TASKS'].strip('/') + '/' + resources[0]
    if not url.startswith(('https://', 'http://')):
        raise ValueError('Official resource must use HTTP or HTTPS')
    return url


class RangeSource:
    """Strict conditional range reads; a 200 response is never a ZIP fragment."""
    def __init__(self, url, opener=urllib.request.urlopen, timeout=90):
        self.url, self.opener, self.timeout = url, opener, timeout
        with opener(urllib.request.Request(url, method='HEAD', headers={'Accept-Encoding': 'identity'}), timeout=timeout) as response:
            if response.status != 200:
                raise ValueError('Unexpected archive HEAD status')
            self.size = int(response.headers['Content-Length'])
            self.etag = response.headers.get('ETag')
            self.last_modified = response.headers.get('Last-Modified')
            self.resolved_url = response.url
        if self.size <= 0 or not self.etag or self.etag.startswith('W/'):
            raise ValueError('Positive archive size and strong ETag are required for safe resume')

    def open_range(self, start, end):
        if not (0 <= start <= end < self.size):
            raise ValueError('Range exceeds archive bounds')
        request = urllib.request.Request(self.url, headers={
            'Range': f'bytes={start}-{end}', 'If-Range': self.etag,
            'If-Match': self.etag, 'Accept-Encoding': 'identity'})
        response = self.opener(request, timeout=self.timeout)
        expected = f'bytes {start}-{end}/{self.size}'
        if (response.status != 206 or response.headers.get('Content-Range') != expected
                or response.headers.get('ETag') != self.etag
                or int(response.headers.get('Content-Length', -1)) != end - start + 1
                or response.headers.get('Content-Encoding', 'identity') != 'identity'):
            response.close()
            raise ValueError('Archive range/status/version mismatch; no bytes appended')
        return response

    def read(self, start, length):
        if not length:
            return b''
        if length > 4 * 1024 * 1024:
            raise ValueError('Unexpectedly large ZIP metadata read')
        with self.open_range(start, start + length - 1) as response:
            data = response.read(length + 1)
        if len(data) != length:
            raise ValueError('Truncated ZIP metadata response')
        return data


class RemoteZipFile(io.RawIOBase):
    def __init__(self, source):
        self.source, self.position = source, 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.source.size + offset
        if position < 0 or position > self.source.size:
            raise ValueError('Invalid ZIP seek')
        self.position = position
        return position

    def read(self, length=-1):
        length = self.source.size - self.position if length < 0 else min(length, self.source.size - self.position)
        result = self.source.read(self.position, length)
        self.position += len(result)
        return result


def select_members(infos, scenes):
    by_name = {}
    for info in infos:
        name = info.filename
        parts = PurePosixPath(name).parts
        if ('\\' in name or '\x00' in name or not parts or name.startswith('/')
                or any(part in ('.', '..') for part in parts)
                or stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK):
            raise ValueError('Unsafe ZIP member path or symlink')
        if name in by_name:
            raise ValueError('Duplicate ZIP member')
        by_name[name] = info
    selected = {}
    for scene in scenes:
        if not SCENE_RE.fullmatch(scene):
            raise ValueError('Invalid scene identifier')
        members = []
        for suffix in ('.glb', '.navmesh'):
            name = 'mp3d/' + scene + '/' + scene + suffix
            if name not in by_name:
                raise ValueError('Requested scene is missing an original Habitat asset: ' + scene + suffix)
            info = by_name[name]
            if (info.is_dir() or info.flag_bits & 1 or info.compress_type not in (0, 8)
                    or not 0 < info.file_size <= 4 * 1024 ** 3):
                raise ValueError('Unsupported or invalid scene member')
            members.append(info)
        selected[scene] = members
    return selected


def member_offset(source, info):
    header = source.read(info.header_offset, 30)
    signature, _, flags, method, _, _, _, _, _, name_size, extra_size = struct.unpack('<IHHHHHIIIHH', header)
    if signature != 0x04034B50 or flags & 1 or method != info.compress_type:
        raise ValueError('Local ZIP header disagrees with directory')
    name = source.read(info.header_offset + 30, name_size).decode('utf-8' if flags & 0x800 else 'cp437')
    if name != info.filename:
        raise ValueError('Local ZIP member name disagrees with directory')
    start = info.header_offset + 30 + name_size + extra_size
    if start + info.compress_size > source.size:
        raise ValueError('Compressed member exceeds archive')
    return start


def download_member(source, info, cache, retries=4):
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        if cache.is_symlink() or cache.stat().st_size != info.compress_size:
            raise ValueError('Existing compressed cache has invalid size or type')
        return cache
    partial = cache.with_suffix(cache.suffix + '.part')
    if partial.is_symlink():
        raise ValueError('Compressed partial cannot be a symlink')
    start = member_offset(source, info)
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > info.compress_size:
            raise ValueError('Compressed partial exceeds expected size')
        if offset == info.compress_size:
            partial.replace(cache)
            return cache
        try:
            with source.open_range(start + offset, start + info.compress_size - 1) as response, partial.open('ab') as output:
                os.chmod(partial, 0o600)
                remaining = info.compress_size - offset
                while remaining:
                    block = response.read(min(1024 * 1024, remaining))
                    if not block:
                        raise OSError('Interrupted compressed member response')
                    output.write(block)
                    remaining -= len(block)
                output.flush()
                os.fsync(output.fileno())
            partial.replace(cache)
            return cache
        except (OSError, ValueError):
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError('Member download did not finish')


def inflate_member(compressed, info, destination):
    count, crc, sha = 0, 0, hashlib.sha256()
    inflater = zlib.decompressobj(-15) if info.compress_type == 8 else None
    with Path(compressed).open('rb') as source, Path(destination).open('xb') as output:
        os.chmod(destination, 0o600)
        def write(block):
            nonlocal count, crc
            count += len(block)
            if count > info.file_size:
                raise ValueError('Uncompressed member exceeds declared size')
            output.write(block)
            crc = zlib.crc32(block, crc)
            sha.update(block)
        for block in iter(lambda: source.read(1024 * 1024), b''):
            if inflater is None:
                write(block)
            else:
                pending = block
                while pending:
                    write(inflater.decompress(pending, 1024 * 1024))
                    pending = inflater.unconsumed_tail
        if inflater is not None:
            write(inflater.flush())
            if not inflater.eof or inflater.unused_data:
                raise ValueError('Incomplete or trailing deflate stream')
        if count != info.file_size or (crc & 0xffffffff) != info.CRC:
            raise ValueError('ZIP member size or CRC verification failed')
        output.flush()
        os.fsync(output.fileno())
    if destination.suffix == '.glb':
        with destination.open('rb') as stream:
            header = stream.read(12)
        if len(header) != 12 or header[:4] != b'glTF' or struct.unpack('<I', header[8:12])[0] != count:
            raise ValueError('Invalid GLB header or declared file length')
    return {'filename': destination.name, 'zip_member': info.filename,
            'bytes': count, 'compressed_bytes': info.compress_size,
            'zip_crc32': f'{info.CRC:08x}', 'crc_verified': True,
            'sha256': sha.hexdigest(), 'sha256_source': 'local_computed',
            'compressed_sha256': digest(compressed)}


def ensure_no_symlink(path, root):
    path, root = Path(path), Path(root)
    if path != root and root not in path.parents:
        raise ValueError('Destination escapes runtime root')
    for current in (path, *path.parents):
        if current.is_symlink():
            raise ValueError('Destination or parent cannot be a symlink')
        if current == root:
            break


def install_scene(source, scene, infos, runtime, private, report_dir):
    started = time.monotonic()
    parent = runtime / 'data/scene_datasets/mp3d'
    target = parent / scene
    ensure_no_symlink(target, runtime)
    parent.mkdir(parents=True, exist_ok=True)
    report = report_dir / (scene + '.json')
    ensure_no_symlink(report, runtime)
    if target.exists():
        if not report.exists():
            raise FileExistsError('Existing scene lacks this downloader provenance; preserved: ' + scene)
        record = json.loads(report.read_text())
        expected_names = {Path(info.filename).name for info in infos}
        if (not record.get('complete') or record.get('archive_etag') != source.etag
                or record.get('scene_id') != scene
                or {item['filename'] for item in record.get('files', [])} != expected_names
                or len(record.get('files', [])) != len(infos)):
            raise ValueError('Existing scene provenance disagrees with archive')
        for item in record['files']:
            file = target / item['filename']
            if file.is_symlink() or not file.is_file() or digest(file) != item['sha256']:
                raise ValueError('Existing scene asset differs; preserved: ' + scene)
        return record
    stage = parent / ('.install_' + scene + '_' + uuid.uuid4().hex)
    stage.mkdir(mode=0o700)
    records = []
    try:
        for info in infos:
            cache = private / 'member_cache' / scene / (Path(info.filename).name + '.compressed')
            ensure_no_symlink(cache, runtime)
            cached = download_member(source, info, cache)
            records.append(inflate_member(cached, info, stage / Path(info.filename).name))
        record = {'scene_id': scene, 'complete': True, 'completed_at': timestamp(),
                  'seconds': round(time.monotonic() - started, 3),
                  'archive_etag': source.etag, 'files': records,
                  'bytes': sum(x['bytes'] for x in records),
                  'compressed_bytes': sum(x['compressed_bytes'] for x in records),
                  'navigation_mesh': 'Original archive member; never regenerated',
                  'hash_scope': 'ZIP CRC and locally computed hashes; no official SHA256 was supplied'}
        # Keep the receipt with the staged files. If killed between rename and
        # the public progress write, a subsequent invocation can recover it.
        atomic_json(stage / '.download_receipt.json', record)
        if target.exists():
            raise FileExistsError('Scene appeared during extraction; preserved')
        stage.rename(target)
        atomic_json(report, record)
        print(json.dumps({'scene_id': scene, 'complete': True, 'bytes': record['bytes'], 'seconds': record['seconds']}), flush=True)
        return record
    except Exception:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-script', type=Path, default=os.environ.get('VLN_MP3D_OFFICIAL_SCRIPT'))
    parser.add_argument('--runtime-root', type=Path, default=os.environ.get('VLN_RUNTIME_ROOT'))
    parser.add_argument('--scenes-file', type=Path)
    parser.add_argument('--priority-manifest', type=Path)
    parser.add_argument('--scans-index', type=Path)
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    if not args.official_script or not args.runtime_root:
        parser.error('Provide a private local official script and an external runtime root')
    runtime = args.runtime_root.expanduser().resolve()
    official = args.official_script.expanduser().resolve()
    if runtime == CODE_ROOT or CODE_ROOT in runtime.parents or CODE_ROOT in official.parents:
        parser.error('Runtime and private official script must stay outside the public repository')
    os.umask(0o077)
    private = runtime / 'private/mp3d_access'
    ensure_no_symlink(private, runtime)
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    private.chmod(0o700)
    lock_path = private / 'download.lock'
    ensure_no_symlink(lock_path, runtime)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args, runtime, official, private)


def run(args, runtime, official, private):
    scenes_file = args.scenes_file or runtime / 'configs/required_mp3d_scenes.txt'
    scenes = [x.strip() for x in scenes_file.read_text().splitlines() if x.strip() and not x.startswith('#')]
    if len(scenes) != len(set(scenes)) or not scenes:
        raise ValueError('Scene list must be nonempty and unique')
    if args.scans_index:
        catalog = set(args.scans_index.read_text().splitlines())
        if not set(scenes) <= catalog:
            raise ValueError('Requested scenes are absent from the official index')
    manifest = args.priority_manifest or runtime / 'configs/manifests/1.json'
    priority = []
    if manifest.exists():
        for episode in json.loads(manifest.read_text())['episodes']:
            scene = PurePosixPath(episode['scene_id']).parent.name
            if scene in scenes and scene not in priority:
                priority.append(scene)
    scenes = priority + [scene for scene in scenes if scene not in priority]
    source = RangeSource(official_habitat_url(official))
    identity = {'official_script_sha256': digest(official), 'url': source.url,
                'resolved_url': source.resolved_url, 'archive_bytes': source.size,
                'etag': source.etag, 'last_modified': source.last_modified}
    identity_path = private / 'download_source.json'
    ensure_no_symlink(identity_path, runtime)
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Official source identity changed; old caches preserved without concatenation')
    atomic_json(identity_path, identity)
    with zipfile.ZipFile(RemoteZipFile(source)) as archive:
        selected = select_members(archive.infolist(), scenes)
    report_dir = runtime / 'docs/mp3d_download_scenes'
    ensure_no_symlink(report_dir, runtime)
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = runtime / 'docs/mp3d_download.json'
    summary = {'complete': False, 'started_at': timestamp(), 'requested_scenes': scenes,
               'priority_scenes': priority, 'archive_bytes': source.size,
               'selected_compressed_bytes': sum(x.compress_size for items in selected.values() for x in items),
               'selected_uncompressed_bytes': sum(x.file_size for items in selected.values() for x in items),
               'official_script_sha256': identity['official_script_sha256'],
               'source_record': 'private/mp3d_access/download_source.json',
               'method': 'Official script resource; conditional ZIP64 HTTP ranges for GLB/navmesh only',
               'official_main_not_run_reason': 'Python 2 main can continue into the full raw release and skips existing task directories',
               'scenes': [], 'errors': []}
    atomic_json(summary_path, summary)
    print(json.dumps({key: summary[key] for key in ('requested_scenes', 'archive_bytes', 'selected_compressed_bytes', 'selected_uncompressed_bytes')}), flush=True)
    if args.metadata_only:
        return 0
    # Recover a kill after atomic installation but before the external receipt.
    for scene in scenes:
        receipt = runtime / 'data/scene_datasets/mp3d' / scene / '.download_receipt.json'
        ensure_no_symlink(receipt, runtime)
        if receipt.is_file() and not (report_dir / (scene + '.json')).exists():
            atomic_json(report_dir / (scene + '.json'), json.loads(receipt.read_text()))
    def accept(record):
        summary['scenes'].append(record)
        atomic_json(summary_path, summary)
    try:
        # Complete the acceptance scene first; remaining scenes use at most two
        # concurrent workers to avoid overwhelming the official server.
        for scene in priority:
            accept(install_scene(source, scene, selected[scene], runtime, private, report_dir))
        remaining = [scene for scene in scenes if scene not in priority]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(install_scene, source, scene, selected[scene], runtime, private, report_dir) for scene in remaining]
            for future in concurrent.futures.as_completed(futures):
                accept(future.result())
        summary['complete'] = len(summary['scenes']) == len(scenes)
        summary['completed_at'] = timestamp()
        atomic_json(summary_path, summary)
        return 0 if summary['complete'] else 1
    except Exception as exc:
        summary['errors'].append({'error_type': type(exc).__name__, 'at': timestamp()})
        atomic_json(summary_path, summary)
        atomic_json(private / 'download_error.json', {'traceback': traceback.format_exc(), 'at': timestamp()})
        print(json.dumps({'complete': False, 'error_type': type(exc).__name__}), flush=True)
        return 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Never echo an exception that might carry a private access URL.
        print(json.dumps({'complete': False, 'error_type': type(error).__name__}), flush=True)
        raise SystemExit(1)
