#!/usr/bin/env python3
"""Download locked official artifacts into the project HF cache and verify them.

Run after sourcing scripts/activate_project.sh. No package installation occurs.
The assembled model only links v1_3 weights/config and the previous official
benchmark tokenizer; neither upstream snapshot is modified.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import urllib.request

ROOT = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
REPOS = {
    'benchmark': ('mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3', 'f1f76c66083c362ddfcd2610167f9c4e4a46c027'),
    'tokenizer': ('mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln', '1a96b9d37a45b28d1acf3135d0bda3a39803b264'),
    'vision': ('google/siglip-so400m-patch14-384', '9fdffc58afc957d1a03a25b10dba0329ab15c2a3'),
}
TOKENIZER_FILES = ['added_tokens.json', 'merges.txt', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json']

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)

def digest(path, algorithm='sha256', prefix=b''):
    value = hashlib.new(algorithm)
    value.update(prefix)
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()

def safe_header(path):
    with path.open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        if length > 50_000_000:
            raise ValueError(f'Invalid safetensors header length: {path}')
        return json.loads(handle.read(length))

def symlink(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {target}')
    target.symlink_to(os.path.relpath(source, target.parent))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    inventories = {}
    tasks = []
    for role, (repo, revision) in REPOS.items():
        with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=60) as response:
            metadata = json.load(response)
        if metadata['sha'] != revision:
            raise RuntimeError(f'Revision mismatch for {repo}')
        if role == 'benchmark':
            names = [x['rfilename'] for x in metadata['siblings'] if x['rfilename'] != '.gitattributes']
        elif role == 'tokenizer':
            names = TOKENIZER_FILES + ['config.json', 'model.safetensors.index.json']
        else:
            names = ['config.json', 'model.safetensors', 'preprocessor_config.json', 'README.md']
        files = [x for x in metadata['siblings'] if x['rfilename'] in names]
        inventories[role] = dict(repo=repo, revision=revision, files=files, required_bytes=sum(x['size'] for x in files))
        tasks.extend((role, item) for item in files)
    write_json(ROOT / 'docs/model_inventory.json', inventories)
    print('Required bytes:', sum(x['required_bytes'] for x in inventories.values()), flush=True)
    print(json.dumps({role: x['required_bytes'] for role, x in inventories.items()}), flush=True)
    # Download all small configs first, so inspection can proceed during shards.
    tasks.sort(key=lambda pair: pair[1]['size'])
    if args.metadata_only:
        tasks = [pair for pair in tasks if pair[1]['size'] < 20_000_000]
    results = []
    cache = str(ROOT / 'cache/huggingface/hub')
    def download(task):
        role, item = task
        repo, revision = REPOS[role]
        filename = item['rfilename']
        print(f'Download {role}/{filename} ({item["size"]} bytes)', flush=True)
        start = time.monotonic()
        path = Path(hf_hub_download(repo, filename, revision=revision, cache_dir=cache))
        if path.stat().st_size != item['size']:
            raise ValueError(f'Size mismatch: {path}')
        sha = digest(path)
        expected_sha = item.get('lfs', {}).get('sha256')
        if expected_sha:
            if sha != expected_sha:
                raise ValueError(f'SHA256 mismatch: {path}')
        elif digest(path, 'sha1', f'blob {item["size"]}\0'.encode()) != item['blobId']:
            raise ValueError(f'Git blob hash mismatch: {path}')
        record = dict(role=role, filename=filename, path=str(path), bytes=path.stat().st_size, sha256=sha, seconds=round(time.monotonic()-start, 3), source_integrity_verified=True)
        if filename.endswith('.safetensors'):
            header = safe_header(path)
            record['tensor_count'] = len(header) - ('__metadata__' in header)
            record['embedding_shapes'] = {key: value['shape'] for key, value in header.items() if key != '__metadata__' and ('embed_tokens' in key or 'lm_head' in key)}
        print(f'Verified {role}/{filename}', flush=True)
        return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            progress_name = 'model_metadata_progress.json' if args.metadata_only else 'model_download_progress.json'
            write_json(ROOT / 'docs' / progress_name, results)
    paths = {(item['role'], item['filename']): Path(item['path']) for item in results}
    new = json.loads(paths['benchmark', 'config.json'].read_text())
    old = json.loads(paths['tokenizer', 'config.json'].read_text())
    token = json.loads(paths['tokenizer', 'tokenizer.json'].read_text())
    vocab = json.loads(paths['tokenizer', 'vocab.json'].read_text())
    tokcfg = json.loads(paths['tokenizer', 'tokenizer_config.json'].read_text())
    index_equal = paths['benchmark', 'model.safetensors.index.json'].read_bytes() == paths['tokenizer', 'model.safetensors.index.json'].read_bytes()
    keys = ['vocab_size', 'bos_token_id', 'eos_token_id', 'image_token_index', 'hidden_size', 'num_hidden_layers']
    config_equal = {key: new[key] == old[key] for key in keys}
    added = {x['content']: x['id'] for x in token['added_tokens']}
    all_ids = list(vocab.values()) + list(added.values())
    compatibility = dict(config_field_matches=config_equal, weight_index_identical=index_equal, vocab_entries=len(vocab), tokenizer_base_vocab_matches=token['model']['vocab'] == vocab, added_tokens=added, max_token_id=max(all_ids), model_embedding_rows=new['vocab_size'], chat_template=tokcfg.get('chat_template'), tokenizer_class=tokcfg.get('tokenizer_class'), config_differences={key: [old.get(key), new.get(key)] for key in sorted(set(new)|set(old)) if old.get(key) != new.get(key)}, status='structural_checks_passed_model_forward_pending', caveat='Engineering compatibility repair; not an author-confirmed tokenizer release for v1_3.')
    assert all(config_equal.values()) and index_equal and token['model']['vocab'] == vocab
    assert added['<|endoftext|>'] == new['bos_token_id']
    assert added['<|im_end|>'] == new['eos_token_id']
    assert added['<image>'] == new['image_token_index']
    assert max(all_ids) < new['vocab_size']
    if not args.metadata_only:
        shape_records = {key: value for record in results for key, value in record.get('embedding_shapes', {}).items()}
        expected_shape = [new['vocab_size'], new['hidden_size']]
        assert shape_records['model.embed_tokens.weight'] == expected_shape
        assert shape_records['lm_head.weight'] == expected_shape
        compatibility['verified_embedding_shapes'] = shape_records
        index = json.loads(paths['benchmark', 'model.safetensors.index.json'].read_text())
        actual_map = {}
        tensor_bytes = 0
        for filename in sorted(set(index['weight_map'].values())):
            for key, info in safe_header(paths['benchmark', filename]).items():
                if key == '__metadata__':
                    continue
                assert key not in actual_map
                actual_map[key] = filename
                tensor_bytes += info['data_offsets'][1] - info['data_offsets'][0]
        assert actual_map == index['weight_map'], 'Shard keys do not match weight index'
        assert tensor_bytes == index['metadata']['total_size']
        compatibility['weight_index_coverage'] = dict(tensors=len(actual_map), tensor_bytes=tensor_bytes, matched=True)
    write_json(ROOT / 'docs/model_tokenizer_compatibility.json', compatibility)
    for (role, filename), path in paths.items():
        if role == 'benchmark' or (role == 'tokenizer' and filename in TOKENIZER_FILES):
            symlink(path, ROOT / 'weights/streamvln_v1_3' / filename)
        elif role == 'vision':
            symlink(path, ROOT / 'weights/siglip-so400m-patch14-384' / filename)
    # Pin default HF lookup of the config's unchanged google/... name while offline.
    # This is the project cache, never the user's global cache.
    repo, revision = REPOS['vision']
    refs = ROOT / 'cache/huggingface/hub' / ('models--' + repo.replace('/', '--')) / 'refs'
    refs.mkdir(parents=True, exist_ok=True)
    (refs / 'main').write_text(revision)
    if not args.metadata_only:
        write_json(ROOT / 'docs/model_integrity.json', dict(complete=True, repos=REPOS, artifacts=results,
                   model_dir=str(ROOT / 'weights/streamvln_v1_3'), vision_dir=str(ROOT / 'weights/siglip-so400m-patch14-384'),
                   total_bytes=sum(item['bytes'] for item in results),
                   validation_scope='Artifact integrity only; runtime model validation is recorded separately.'))
    print('Model directory:', ROOT / 'weights/streamvln_v1_3', flush=True)
    print('Complete' if not args.metadata_only else 'Metadata and tokenizer complete; weights pending', flush=True)

if __name__ == '__main__':
    main()
