#!/usr/bin/env python3
"""Check import provenance and execute small BF16/FlashAttention tests on each GPU."""
import argparse
import ctypes
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback


def egl_devices():
    """EGL devices exposed to this process and their CUDA ordinals; Habitat's gpu_device_id indexes this list."""
    egl = ctypes.CDLL('libEGL.so.1')
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]

    def extension(name, restype, *argtypes):
        address = egl.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f'{name} unavailable')
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)
    query_devices = extension('eglQueryDevicesEXT', ctypes.c_uint, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))
    query_attrib = extension('eglQueryDeviceAttribEXT', ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_long))
    query_string = extension('eglQueryDeviceStringEXT', ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
    count = ctypes.c_int()
    query_devices(0, None, ctypes.byref(count))
    handles = (ctypes.c_void_p * count.value)()
    query_devices(count.value, handles, ctypes.byref(count))
    devices = []
    for index in range(count.value):
        cuda = ctypes.c_long(-1)
        has_cuda = query_attrib(handles[index], 0x323A, ctypes.byref(cuda))  # EGL_CUDA_DEVICE_NV
        drm = query_string(handles[index], 0x3233)  # EGL_DRM_DEVICE_FILE_EXT
        devices.append({'egl_index': index, 'cuda_device': cuda.value if has_cuda else None,
                        'drm_device': drm.decode() if drm else None})
    return devices


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default=os.environ.get('VLN_PROJECT_ROOT', '.') + '/outputs/environment_check.json')
    p.add_argument('--expected-gpus', type=int, default=2, help='GPUs that must be visible (2 on the dual-4090 server)')
    args = p.parse_args()
    report = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(), 'imports': {}, 'gpus': [], 'errors': []}
    for name in ['torch', 'torchvision', 'numpy', 'transformers', 'tokenizers', 'accelerate', 'flash_attn', 'habitat_sim', 'habitat', 'habitat_baselines', 'depth_camera_filtering', 'llava']:
        try:
            mod = importlib.import_module(name)
            report['imports'][name] = {'version': str(getattr(mod, '__version__', 'not exposed')), 'file': str(getattr(mod, '__file__', 'namespace'))}
        except Exception:
            report['errors'].append({'import': name, 'error': traceback.format_exc()})
    # TRL is training-only and is not imported by the evaluator. Resolve its
    # repository location without pulling its unrelated training dependencies.
    spec = importlib.util.find_spec('trl')
    report['training_only_trl'] = {'file': spec.origin if spec else None, 'imported': False}
    cache_names = ['CONDA_PKGS_DIRS', 'PIP_CACHE_DIR', 'HF_HOME', 'TORCH_HOME', 'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TMPDIR']
    report['paths'] = {k: str(Path(os.environ[k]).resolve()) for k in cache_names if k in os.environ}
    report['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        report['egl_devices'] = egl_devices()
    except Exception:
        report['errors'].append({'egl_devices': traceback.format_exc()})
    root = Path(os.environ['VLN_PROJECT_ROOT']).resolve()
    for key, path in report['paths'].items():
        if root not in Path(path).parents:
            report['errors'].append({'cache_path': key, 'outside_project': path})
    try:
        import torch
        import torch.nn.functional as F
        from flash_attn import flash_attn_func
        report['torch_cuda_build'] = torch.version.cuda
        assert torch.cuda.device_count() == args.expected_gpus, \
            f'Expected {args.expected_gpus} visible GPUs, found {torch.cuda.device_count()}'
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index), torch.inference_mode():
                torch.cuda.manual_seed(20260915)
                torch.cuda.reset_peak_memory_stats(index)
                a = torch.randn(512, 512, device=f'cuda:{index}', dtype=torch.bfloat16)
                product = a @ a.T
                assert torch.isfinite(product).all().item()
                q, k, v = [torch.randn(1, 128, 8, 64, device=f'cuda:{index}', dtype=torch.bfloat16) for _ in range(3)]
                # Warm up, then compare the actual fused kernel to an FP32 causal reference.
                flash_attn_func(q, k, v, causal=True)
                torch.cuda.synchronize(index)
                start = time.perf_counter()
                out = flash_attn_func(q, k, v, causal=True)
                torch.cuda.synchronize(index)
                elapsed = time.perf_counter() - start
                score = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(-1, -2) / 8
                mask = torch.ones(128, 128, device=q.device, dtype=torch.bool).triu(1)
                score.masked_fill_(mask, float('-inf'))
                reference = (score.softmax(-1) @ v.float().transpose(1, 2)).transpose(1, 2)
                error = (out.float() - reference).abs().max().item()
                torch.testing.assert_close(out.float(), reference, atol=0.02, rtol=0.02)
                report['gpus'].append({'index': index, 'name': torch.cuda.get_device_name(index), 'bf16_matmul': 'passed', 'flash_attention_causal': 'passed', 'max_absolute_error': error, 'synchronized_forward_seconds_after_warmup': elapsed, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(index)})
                del a, product, q, k, v, out, score, reference
                torch.cuda.empty_cache()
    except Exception:
        report['errors'].append({'cuda_test': traceback.format_exc()})
    report['passed'] = not report['errors']
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
