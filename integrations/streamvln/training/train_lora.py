#!/usr/bin/env python3
"""LoRA training of the DL record (DL-T) with upstream StreamVLN's train(), in jobs with a time budget.

All arguments after the wrapper's own go to upstream's train() unchanged (HfArgumentParser). The wrapper
changes four things before calling it: the model is built with the checkpoint's own configuration, so that
it loads the checkpoint's fine-tuned vision tower as the evaluator does (upstream's train() would load the
original SigLIP instead); LoRA targets the language model's projections only (upstream's
find_all_linear_names would also match the vision tower's); the seed is set before the LoRA layers are
initialized; and a callback ends training once the job's time budget is used, after saving a checkpoint.
Upstream resumes from the newest checkpoint in output_dir. At the start of every job the vision tower and
projector are compared with the checkpoint's, tensor by tensor, and the job stops if any differs.
When the last optimizer step is done, the wrapper writes output_dir/COMPLETE with the step count; until then
the adapter that upstream saves in output_dir at the end of a job is a partial one. Launched by torchrun on
several GPUs (DL2 record), the processes agree on the step at which the time budget stops them.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import LM_TARGETS, budget_exceeded, with_expert_targets  # noqa: E402

START = time.time()
VISION = ('model.vision_tower.', 'model.mm_projector.')


def vision_difference(model, checkpoint):
    """Largest absolute difference between the model's vision tower and projector and the checkpoint's tensors,
    and the number of tensors compared (every vision tower and projector tensor of the checkpoint)."""
    import torch
    from safetensors import safe_open
    weight_map = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    params = {n.removeprefix('base_model.model.'): p for n, p in model.named_parameters()}
    files = {}
    for key, name in weight_map.items():
        if key.startswith(VISION):
            files.setdefault(name, []).append(key)
    worst, compared = 0.0, 0
    for name, keys in sorted(files.items()):
        with safe_open(checkpoint / name, 'pt') as f:
            for key in keys:
                saved = f.get_tensor(key).to(torch.float32)
                worst = max(worst, float((params[key].detach().to('cpu', torch.float32) - saved).abs().max()))
                compared += 1
    return worst, compared


def any_process(flag):
    """Whether flag holds in any process of a distributed run (all must stop at the same step), or flag itself."""
    import torch
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return flag
    votes = torch.tensor([float(flag)], device=torch.device('cuda', torch.cuda.current_device()))
    dist.all_reduce(votes, op=dist.ReduceOp.MAX)
    return bool(votes.item())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', required=True, type=Path, help='clean StreamVLN checkout')
    parser.add_argument('--budget-minutes', required=True, type=float, help='stop and save after this many minutes')
    args, rest = parser.parse_known_args()
    # as upstream's launch (python streamvln/<script>.py from the checkout): its model code imports utils.* from streamvln/
    sys.path[:0] = [str(args.upstream / 'streamvln'), str(args.upstream)]
    sys.argv = [sys.argv[0]] + rest
    checkpoint = Path(rest[rest.index('--model_name_or_path') + 1])
    import transformers
    import streamvln.streamvln_train as upstream

    class TimeBudget(transformers.TrainerCallback):
        def on_train_begin(self, targs, state, control, model=None, **kwargs):
            # LoRA B starts at zero, so a resumed job shows its checkpoint's adapter by a norm above zero
            norm = sum(float(p.detach().float().norm()) ** 2 for n, p in model.named_parameters() if 'lora_B' in n)
            worst, compared = vision_difference(model, checkpoint)
            print(json.dumps({'start_step': state.global_step, 'lora_B_norm': round(norm ** 0.5, 6),
                              'vision_tensors_compared': compared, 'vision_max_difference': worst}), flush=True)
            if compared == 0 or worst > 0:
                raise SystemExit(f'the vision tower or projector differs from {checkpoint}')

        def on_step_end(self, targs, state, control, **kwargs):
            if any_process(budget_exceeded(START, time.time(), args.budget_minutes * 60)):
                control.should_save = True
                control.should_training_stop = True
            return control

    trainers = []
    original_init = upstream.LLaVATrainer.__init__

    def init(self, *a, **k):
        original_init(self, *a, **k)
        self.add_callback(TimeBudget())
        trainers.append(self)

    original_get_model = upstream.get_model

    def get_model(model_args, *a, **k):
        # Upstream writes mm_tunable_parts ('mm_lora_layer') into the model's config before building it, and without
        # 'mm_vision_tower' there the vision tower is left unloaded: the checkpoint's weights for it are dropped and
        # initialize_vision_modules loads the original SigLIP. What is trained still follows the training arguments.
        parts, model_args.mm_tunable_parts = model_args.mm_tunable_parts, None
        try:
            return original_get_model(model_args, *a, **k)
        finally:
            model_args.mm_tunable_parts = parts

    upstream.LLaVATrainer.__init__ = init
    upstream.get_model = get_model
    upstream.find_all_linear_names = lambda model: LM_TARGETS
    # Rollouts that record the expert's action at every visited state train on those actions (DL5 record).
    upstream.VLNActionDataset = with_expert_targets(upstream.VLNActionDataset, upstream.IGNORE_INDEX)
    # Upstream's maybe_zero_3 imports DeepSpeed before it checks for ZeRO-3 parameters; without ZeRO it only copies.
    upstream.maybe_zero_3 = lambda param, ignore_status=False, name=None: param.detach().cpu().clone()
    # Upstream adds the LoRA layers before its trainer sets the seed, so their initialization varied between runs.
    transformers.set_seed(int(rest[rest.index('--seed') + 1]) if '--seed' in rest else 42)
    upstream.train(attn_implementation='flash_attention_2')
    state = trainers[0].state
    report = {'global_step': state.global_step, 'max_steps': state.max_steps,
              'minutes': round((time.time() - START) / 60, 1), 'complete': state.global_step >= state.max_steps}
    output_dir = Path(trainers[0].args.output_dir)
    if report['complete'] and trainers[0].args.process_index == 0:
        (output_dir / 'COMPLETE').write_text(json.dumps(report) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
