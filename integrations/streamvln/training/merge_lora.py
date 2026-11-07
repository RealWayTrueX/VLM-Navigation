#!/usr/bin/env python3
"""Merge the DL-T adapter into the released checkpoint (DL record) and save a model folder for evaluation.

The base is loaded on the CPU in bf16, the adapter is applied with peft and merged, and the merged weights
are saved as safetensors. Every other file of the base folder (configuration, tokenizer) is copied
unchanged, so that the evaluator loads the merged model exactly as it loads the base. merge.json records
the adapter's training report, the number of LoRA tensors and the SHA256 of every file written.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import sha256  # noqa: E402

WEIGHTS = ('.safetensors', '.bin', '.index.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', required=True, type=Path, help='clean StreamVLN checkout')
    parser.add_argument('--base', required=True, type=Path, help='released StreamVLN checkpoint')
    parser.add_argument('--adapter', required=True, type=Path, help='output_dir of train_lora.py (with COMPLETE)')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allow-incomplete', action='store_true', help='for pipeline tests only')
    args = parser.parse_args(argv)
    complete = args.adapter / 'COMPLETE'
    if not complete.exists() and not args.allow_incomplete:
        parser.error(f'{complete} is missing: the adapter has not finished its epoch')
    if args.output.exists():
        parser.error(f'refusing to overwrite {args.output}')
    # as upstream's launch (python streamvln/<script>.py from the checkout): its model code imports utils.* from streamvln/
    sys.path[:0] = [str(args.upstream / 'streamvln'), str(args.upstream)]
    import torch
    import transformers
    from peft import PeftModel
    from streamvln.model.stream_video_vln import StreamVLNForCausalLM

    config = transformers.AutoConfig.from_pretrained(args.base)
    model = StreamVLNForCausalLM.from_pretrained(args.base, config=config, torch_dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    lora_tensors = sum('lora_' in name for name, _ in model.named_parameters())
    merged = model.merge_and_unload()
    args.output.mkdir(parents=True)
    merged.save_pretrained(args.output, safe_serialization=True, max_shard_size='5GB')
    for path in sorted(args.base.iterdir()):
        if path.is_file() and not path.name.endswith(WEIGHTS):
            shutil.copy2(path, args.output / path.name)
    report = {'base': args.base.name, 'adapter': args.adapter.name, 'lora_tensors': lora_tensors,
              'training': json.loads(complete.read_text()) if complete.exists() else None,
              'files': {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}}
    (args.output / 'merge.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}))


if __name__ == '__main__':
    main()
