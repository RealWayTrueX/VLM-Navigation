# DAgger round with LoRA (DL record)

English | [简体中文](README.zh-CN.md)

Wrappers around upstream StreamVLN's own trajectory generator, DAgger collector and trainer, for the
[DL record](../../../doc/experiments/2026-10-31_dagger_lora.md). The trajectory, DAgger and training logic and
the dataset are upstream's (clean checkout `e48f6ff`, without this project's evaluation patch). The wrappers
choose episodes, split the work into parts that resume after a job ends, build the training model with the
checkpoint's own configuration (upstream's `train()` would replace the checkpoint's fine-tuned vision tower with
the original SigLIP), set the seed before LoRA is added, restrict LoRA to the language model and stop training
on a time budget, so that every job fits in about an hour.

| Step | Script | Output |
| --- | --- | --- |
| Train episodes whose house is on disk | `select_train_episodes.py` | `data/train/train.json.gz`, `selection.json` |
| Expert trajectories (DL-E) | `generate_expert.py --part I/K` | `expert/part_*/` (images, `summary.json`, `annotations.json`) |
| DAgger trajectories (DL-D) | `collect_dagger.py --part I/K` | `dagger/part_*/` (images of kept episodes, `result.json`, `annotations.json`) |
| LoRA training (DL-T) | `train_lora.py --budget-minutes M` | `adapter/` (checkpoints; `COMPLETE` after the last step) |
| Merge | `merge_lora.py` | a model folder for the evaluator, with `merge.json` |

Jobs: `scripts/submit_dl.sh --name NAME -- expert K I [I ...]`, `-- dagger K I [I ...]` or `-- train MINUTES KE KD`
(KE expert parts and KD parts of each `dagger*` folder of `VLN_DL_ROOT`, so that a second round's data root can link the first round's trajectories as `dagger_r1`; `integrations/streamvln/slurm/dl_task.sbatch`). `submit_dl.sh --gpus G` trains on G GPUs of one node (torchrun, gradient accumulation 8/G, the same 16 sequences per optimizer step); the processes stop at the same step when the time budget is used. The collector uses the model of `VLN_MODEL_DIR`. `.local/paths.env` sets `VLN_DL_ROOT` (data, outputs and the
training environment, a virtual environment on top of the navigator's with `peft` 0.13.2) and
`VLN_VISION_TOWER`; the runtime root's `src/StreamVLN` must be the clean upstream checkout, and
`$VLN_DL_ROOT/models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` must link to the released
checkpoint (upstream's `train()` chooses the tokenizer by a 'qwen' in the checkpoint's path). A part or a
training job that ends early is simply submitted again. Each training job logs the step and the norm of the LoRA B
weights it starts from (zero only before the first step), so a resumed job shows that it loaded its checkpoint.
Once `COMPLETE` exists, a train job skips training and merges the adapter into `models/streamvln_v1_3_dl`.
