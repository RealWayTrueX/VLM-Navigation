# Reproducing the course report's final system

English | [简体中文](reproduce_final_system.zh-CN.md)

This page is for anyone who wants to check the course report against the code. It says where each part of the report and of its supplement (Sections S1–S4, the parts outside the final system) lives in this repository and gives the commands that produce the final system. Everything is on the branch `hpc-madar`.

## Where each part of the report lives

| Part of the report | Code | Experiment record (`doc/experiments/`) |
| --- | --- | --- |
| Baseline and GPU cluster (Section 4.1, Appendix A) | `integrations/streamvln/`, `scripts/run_legacy.sh`, `scripts/submit_legacy_slurm.sh` | `2026-09-16_r2r_baseline.md`, `2026-10-27_hpc_madar_streamvln.md` |
| Fine-tuning (Section 3.3, Appendix C) | `integrations/streamvln/training/`, `scripts/submit_dl.sh`, `integrations/streamvln/slurm/dl_task.sbatch` | `2026-10-31_dagger_lora.md`, `2026-11-01_dagger_round2.md`, `2026-11-02_dagger_continue.md`, `2026-11-02_dagger_further.md` |
| Probe stop gate (Section 3.4, Appendix B) | `integrations/streamvln/scripts/stop_gate.py`, `scripts/probe_geometry.py`, `scripts/probe_lookback.py`, `scripts/export_probe_gate.py` | `2026-10-29_lookback_stopping.md` |
| Collision recovery (Section 3.5) | `integrations/streamvln/scripts/collision_recovery.py` | `2026-10-29_lookback_stopping.md` |
| Mirror ensemble (Section 3.6) | `integrations/streamvln/scripts/mirror_ensemble.py` | `2026-10-29_lookback_stopping.md` |
| The proposal's verifier (Sections 3.7 and 4.5, Supplement S1) | `integrations/streamvln/scripts/verifier_server.py`, `verifier_prompts.py`, `verifier_protocol.py`, `scripts/submit_verifier_slurm.sh`, `scripts/analyze_stop_verifier.py` | `2026-10-28_stop_verifier.md` |
| Instruction reminder (Section 4.2, Supplement S1) | `scripts/analyze_text_arm.py` and the `--prompt-arm` option of `run_eval.sh` | `2026-10-27_hpc_madar_streamvln.md` (M4) |
| Statistics of every comparison | `scripts/compare_systems.py`, `scripts/analyze_probe_gate.py` | |
| Memory study (Supplement S2) | `scripts/analyze_memory_probe.py` and the `--memory-mode` option of `run_eval.sh` | `2026-10-10_g1_memory_probe.md`, `2026-10-27_hpc_madar_streamvln.md` |
| Failure analysis (Supplement S3) | `scripts/analyze_r2r_failures.py` | `2026-09-17_failure_analysis.md`, `2026-09-17_failure_case_review.md` |
| LangMap (Supplement S4) | `integrations/langmap/` | `2026-10-15_langmap_public_acceptance.md` |

The evaluator's changes to StreamVLN are one patch, `integrations/streamvln/patches/streamvln.patch`, applied to the upstream commit pinned in `integrations/streamvln/upstream.lock.json`. Each record states what ran, in what order and with what result, including what failed.

## What you need

- Linux with an NVIDIA GPU. The report's runs used one NVIDIA H200 shared by three navigator processes, each needing about 24 GB of GPU memory. Slurm is needed only for the `submit_*` scripts.
- Not in this repository: the Matterport3D scenes (request access from their authors; academic licence), the R2R-CE annotations and the model weights. The scripts of Step 1 fetch the annotations and weights and check them against pinned revisions.

Outcomes differ slightly between GPU types: the same model flipped 132 of the 1,839 episodes between our two GPU types, in both directions (Appendix A). Compare systems only on runs from the same type of GPU.

## Step 1: environment and data

Copy `configs/paths.env.example` to `.local/paths.env` and set the paths, then follow "Building the Full Environment for a New Member" in [`integrations/streamvln/README.md`](../integrations/streamvln/README.md):

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
```

For the Slurm scripts, `.local/paths.env` also sets `VLN_SLURM_ACCOUNT` and `VLN_VERIFIER_ROOT`. The final system runs through the verifier's job script, so that folder must hold the service's environment and weights, although the probe gate never calls the service.

## Step 2: the baseline

```bash
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- \
  --stage full --run-id baseline_full --procs-per-gpu 3
```

This takes about 3 h 40 min on one H200 and gives SR 56.39 (56.28 on two RTX 4090 GPUs; published: 56.4).

## Step 3: fine-tuning

See [`integrations/streamvln/training/README.md`](../integrations/streamvln/training/README.md) for the training environment and for why the runtime root's `src/StreamVLN` must be a clean upstream checkout. `VLN_DL_ROOT` in `.local/paths.env` is the folder for this round's data, and `$VLN_DL_ROOT/models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` links to the released checkpoint. `VLN_MODEL_DIR` is the model that drives the DAgger rollouts.

```bash
python integrations/streamvln/training/select_train_episodes.py --archive R2R_VLNCE_v1-3.zip \
  --scenes "$VLN_RUNTIME_ROOT/data/scene_datasets/mp3d" --output "$VLN_DL_ROOT/data"
# the expert's drives and the DAgger drives, in parts that resume if a job ends early (repeat for every part)
bash scripts/submit_dl.sh --name expert_1 -- expert 16 1 2 3
bash scripts/submit_dl.sh --time 01:40:00 --name dagger_1 -- dagger 24 1 2 3
# LoRA training on all parts; it merges the adapter into $VLN_DL_ROOT/models/streamvln_v1_3_dl when it is complete
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
```

The DAgger drives take about 11 GPU-hours and the training about 7 to 8. A training job that ends early is submitted again and resumes.

## Step 4: the probe

Run the fine-tuned navigator alone, recording the hidden states the probe reads. A reply that is not valid ends the run's process after that episode (Appendix C), so run the episodes left undone again:

```bash
export VLN_MODEL_DIR=$VLN_DL_ROOT/models/streamvln_v1_3_dl
export VLN_HIDDEN_STATE_LAYERS=28
O=$VLN_RUNTIME_ROOT/outputs
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 06:00:00 --name nav -- \
  --stage full --run-id nav --procs-per-gpu 3
python scripts/subset_manifest.py --manifest "$VLN_RUNTIME_ROOT/configs/manifests/full.json" \
  --unfinished-in "$O/nav" --except-error memory_session_misaligned --output nav_rest.json
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 01:00:00 --name nav_r1 -- \
  --manifest nav_rest.json --run-id nav_r1 --procs-per-gpu 3
```

Then fit the probe of each house on the other ten houses. The second command needs scikit-learn and runs on the CPU:

```bash
python scripts/probe_geometry.py --own-outcomes --probe-run "$O/nav" --probe-run "$O/nav_r1" \
  --data-root "$VLN_RUNTIME_ROOT/data" --output geometry.json
python scripts/export_probe_gate.py --geometry geometry.json --output probe_gate_l28.npz
```

## Step 5: the final system

```bash
export VLN_PROBE_GATE=$PWD/probe_gate_l28.npz VLN_PROBE_GATE_HIGH=0.9
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 12:00:00 --name final -- \
  --stage full --run-id final --procs-per-gpu 3 \
  --stop-gate probe --gate-suppress-steps 16 --gate-max-rejections 1 \
  --recovery escape --recovery-blocked 4 --ensemble mirror
```

This is about twice the navigator's computation, because of the mirror ensemble.

## Step 6: compare

```bash
python scripts/compare_systems.py --baseline-run "$O/baseline_full" \
  --a "$O/baseline_full" --b "$O/final" \
  --count-as-failure memory_session_misaligned --output final_vs_baseline.json
```

The report's comparisons come from this script (systems of several runs) and from `scripts/analyze_probe_gate.py` (one system against a baseline). The report gives SR 62.26, SPL 53.08 and OSR 71.18 for the final system, and +5.87 points against the baseline.

## Differences from the runs in the report

The report's runs split the episodes into thirds and parts, so that each job fits a short slot of a busy queue (`scripts/subset_manifest.py --part I/K`); the records list the parts. Each intermediate model came from its own checkout and runtime root, so that queued jobs never saw changed code. Running everything from one checkout as above gives a different run fingerprint but uses the same logic.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

In the project's environment 276 tests pass and 3 are skipped. Elsewhere, two test modules need NumPy and more tests are skipped. The tests in `integrations/streamvln/tests` need an activated environment (`source scripts/activate.sh`).

## Making the source package

The course's source package is this branch without the demonstration videos (a zip of about 2 MB; the videos alone take 104 MB):

```bash
git archive --format=zip --prefix=VLM-Navigation/ -o VLM-Navigation-source.zip hpc-madar -- . ':(exclude)doc/demos'
```
