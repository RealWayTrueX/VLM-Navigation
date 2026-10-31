#!/usr/bin/env python3
"""LoRA training of the DL record (DL-T) with upstream StreamVLN's train(), in jobs with a time budget.

All arguments after the wrapper's own go to upstream's train() unchanged (HfArgumentParser). The wrapper
changes three things before calling it: LoRA targets the language model's projections only (upstream's
find_all_linear_names would also match the vision tower's), the seed is set before the LoRA layers are
initialized, and a callback ends training once the job's time budget is used, after saving a checkpoint.
Upstream resumes from the newest checkpoint in output_dir.
When the last optimizer step is done, the wrapper writes output_dir/COMPLETE with the step count; until then
the adapter that upstream saves in output_dir at the end of a job is a partial one.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import LM_TARGETS, budget_exceeded  # noqa: E402

START = time.time()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', required=True, type=Path, help='clean StreamVLN checkout')
    parser.add_argument('--budget-minutes', required=True, type=float, help='stop and save after this many minutes')
    args, rest = parser.parse_known_args()
    # as upstream's launch (python streamvln/<script>.py from the checkout): its model code imports utils.* from streamvln/
    sys.path[:0] = [str(args.upstream / 'streamvln'), str(args.upstream)]
    sys.argv = [sys.argv[0]] + rest
    import transformers
    import streamvln.streamvln_train as upstream

    class TimeBudget(transformers.TrainerCallback):
        def on_train_begin(self, targs, state, control, model=None, **kwargs):
            # LoRA B starts at zero, so a resumed job shows its checkpoint's adapter by a norm above zero
            norm = sum(float(p.detach().float().norm()) ** 2 for n, p in model.named_parameters() if 'lora_B' in n)
            print(json.dumps({'start_step': state.global_step, 'lora_B_norm': round(norm ** 0.5, 6)}), flush=True)

        def on_step_end(self, targs, state, control, **kwargs):
            if budget_exceeded(START, time.time(), args.budget_minutes * 60):
                control.should_save = True
                control.should_training_stop = True
            return control

    trainers = []
    original_init = upstream.LLaVATrainer.__init__

    def init(self, *a, **k):
        original_init(self, *a, **k)
        self.add_callback(TimeBudget())
        trainers.append(self)

    upstream.LLaVATrainer.__init__ = init
    upstream.find_all_linear_names = lambda model: LM_TARGETS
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
