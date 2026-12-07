# Reproducing the course report's final system

English | [简体中文](reproduce_final_system.zh-CN.md)

This page is for anyone who wants to check the course report against the code. It says where each part of the report and of its supplement (Sections S1–S4, the parts outside the final system, and S5–S6, the development records of the modules and of the fine-tuning) lives in this repository and gives the commands that produce the final system, the navigator fine-tuned in three rounds, and that system with the three modules. Everything is on the default branch `main`; the working branch `hpc-madar` holds the same files.

## Where each part of the report lives

| Part of the report | Code | Experiment record (`doc/experiments/`) |
| --- | --- | --- |
| Baseline and GPU cluster (Section 4.1, Appendix A) | `integrations/streamvln/`, `scripts/run_legacy.sh`, `scripts/submit_legacy_slurm.sh` | `2026-09-16_r2r_baseline.md`, `2026-10-27_hpc_madar_streamvln.md` |
| Fine-tuning, three rounds (Section 3.3, Appendix B, Supplement S6) | `integrations/streamvln/training/` (third round: `adaptive_dagger.py`), `scripts/submit_dl.sh`, `integrations/streamvln/slurm/dl_task.sbatch` | `2026-10-31_dagger_lora.md`, `2026-11-01_dagger_round2.md`, `2026-11-02_dagger_continue.md`, `2026-11-02_dagger_further.md`, `2026-11-02_dagger_relabel.md` |
| Probe stop gate (Section 3.4, Appendices B and C, Supplement S5) | `integrations/streamvln/scripts/stop_gate.py`, `scripts/probe_geometry.py`, `scripts/probe_lookback.py`, `scripts/export_probe_gate.py` | `2026-10-29_lookback_stopping.md`, `2026-11-03_dl5_final_system.md` (the probe fitted on val-seen) |
| Collision recovery (Section 3.4, Supplement S5) | `integrations/streamvln/scripts/collision_recovery.py` | `2026-10-29_lookback_stopping.md` |
| Mirror ensemble (Section 3.4, Supplement S5) | `integrations/streamvln/scripts/mirror_ensemble.py` | `2026-10-29_lookback_stopping.md` |
| The proposal's verifier (Sections 3.2 and 4.6, Supplement S1) | `integrations/streamvln/scripts/verifier_server.py`, `verifier_prompts.py`, `verifier_protocol.py`, `scripts/submit_verifier_slurm.sh`, `scripts/analyze_stop_verifier.py` | `2026-10-28_stop_verifier.md` |
| Transfer to RxR-CE (Section 4.5, Table 1) | `integrations/streamvln/scripts/prepare_rxr.py`, `scripts/compare_systems.py` (the `--within` option) | `2026-11-09_rxr_transfer.md` |
| Instruction reminder (Supplement S1) | `scripts/analyze_text_arm.py` and the `--prompt-arm` option of `run_eval.sh` | `2026-10-27_hpc_madar_streamvln.md` (M4) |
| Statistics of every comparison | `scripts/compare_systems.py`, `scripts/analyze_probe_gate.py` | |
| Memory study (Supplement S2) | `scripts/analyze_memory_probe.py` and the `--memory-mode` option of `run_eval.sh` | `2026-10-10_g1_memory_probe.md`, `2026-10-27_hpc_madar_streamvln.md` |
| Failure analysis (Supplement S3) | `scripts/analyze_r2r_failures.py` | `2026-09-17_failure_analysis.md`, `2026-09-17_failure_case_review.md` |
| LangMap (Supplement S4) | `integrations/langmap/` | `2026-10-15_langmap_public_acceptance.md` |
| Figures 1 and 2 (overview, one episode) | The writing project's `figure/src/`: `make_episode_assets.py`, `fig_overview.tex`, `fig_episode.tex` | Camera frames, floor plan and routes read from video 01 of `doc/demos/2026-11-10_r2r_final_system/` (episode QUCTc6BB5sX/97) |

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

## Step 3: fine-tuning, three rounds

See [`integrations/streamvln/training/README.md`](../integrations/streamvln/training/README.md) for the training environment and for why the runtime root's `src/StreamVLN` must be a clean upstream checkout. Each round has its own `VLN_DL_ROOT` in `.local/paths.env`, the folder for its data; its `models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` links to the model the round starts from, which is also `VLN_MODEL_DIR`, the model that drives the round's rollouts. The first round starts from the released checkpoint:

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

The second and third rounds start from the previous round's merged model. Each gets a new data root that links to the first round's expert drives and training environment, collects its rollouts with that model, and trains a further adapter on top of it; the training lists the DAgger parts by the first round's rule. The third round sets `VLN_DAGGER_ALPHA=0.6`, which switches the rollouts to the collector of `integrations/streamvln/training/adaptive_dagger.py`: the expert takes each decision with probability 1 − 0.6^(t/T), the expert's action is recorded at every visited state as the training label, and every rollout that ends within 0.5 m of the goal is kept.

```bash
# round 2 (drives: record 2026-11-01_dagger_round2; training: record 2026-11-02_dagger_continue)
export VLN_DL_ROOT=/path/to/round2 VLN_MODEL_DIR=/path/to/round1/models/streamvln_v1_3_dl
bash scripts/submit_dl.sh --time 01:40:00 --name dagger_1 -- dagger 24 1 2 3   # repeat for every part
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
# round 3 (record 2026-11-02_dagger_relabel)
export VLN_DL_ROOT=/path/to/round3 VLN_MODEL_DIR=/path/to/round2/models/streamvln_v1_3_dl VLN_DAGGER_ALPHA=0.6
bash scripts/submit_dl.sh --time 02:00:00 --name dagger_1 -- dagger 24 1 2 3   # repeat for every part
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
```

The third round's drives take under 16 GPU-hours (eight jobs, each within its 2-hour limit) and its training about 7.5.

## Step 4: the final system

The final system is the third round's navigator alone:

```bash
export VLN_MODEL_DIR=/path/to/round3/models/streamvln_v1_3_dl
O=$VLN_RUNTIME_ROOT/outputs
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- \
  --stage full --run-id final --procs-per-gpu 3
```

## Step 5: the final system with the three modules

The modules' probe is fitted on the final navigator's runs in all 778 val-seen episodes, so on no test house, and written for each of the eleven val-unseen houses. The probe fit needs scikit-learn and runs on the CPU:

```bash
python integrations/streamvln/scripts/prepare_sv_dev.py --data-root "$VLN_RUNTIME_ROOT/data" \
  --manifest-dir "$VLN_RUNTIME_ROOT/configs/manifests" --scenes-out sv_scenes.txt
python integrations/streamvln/scripts/prepare_sv2_dev.py --data-root "$VLN_RUNTIME_ROOT/data" \
  --manifest-dir "$VLN_RUNTIME_ROOT/configs/manifests" --scenes-out sv2_scenes.txt   # all val-seen: sv2_dev.json
export VLN_HIDDEN_STATE_LAYERS=28
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 03:00:00 --name seen -- \
  --manifest "$VLN_RUNTIME_ROOT/configs/manifests/sv2_dev.json" --run-id seen --procs-per-gpu 3
python scripts/probe_geometry.py --own-outcomes --probe-run "$O/seen" \
  --data-root "$VLN_RUNTIME_ROOT/data" --output geometry_seen.json
python scripts/export_probe_gate.py --geometry geometry_seen.json --output probe_gate_l28_seen.npz --single-for \
  $(for h in 2azQ1b91cZZ 8194nk5LbLH EU6Fwq7SyZv QUCTc6BB5sX TbHJrupSAjP X7HyMhZNoso Z6MFQCViBuw oLBMNvg9in8 \
    pLe4wQe7qrG x8F5xyUWy9e zsNo4HB9uLZ; do printf 'mp3d/%s/%s.glb,' $h $h; done)
export VLN_PROBE_GATE=$PWD/probe_gate_l28_seen.npz VLN_PROBE_GATE_HIGH=0.9
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 12:00:00 --name final_modules -- \
  --stage full --run-id final_modules --procs-per-gpu 3 \
  --stop-gate probe --gate-suppress-steps 16 --gate-max-rejections 1 \
  --recovery escape --recovery-blocked 4 --ensemble mirror
```

This is about twice the navigator's computation, because of the mirror ensemble. The report's earlier systems ran the same modules on the released and on the first round's navigator, with one probe per house fitted on the other ten houses' val-unseen runs of that navigator (`export_probe_gate.py` without `--single-for`; record `2026-10-29_lookback_stopping`).

## Step 6: compare

```bash
python scripts/compare_systems.py --baseline-run "$O/baseline_full" \
  --a "$O/baseline_full" --b "$O/final" \
  --count-as-failure memory_session_misaligned --output final_vs_baseline.json
python scripts/compare_systems.py --baseline-run "$O/baseline_full" \
  --a "$O/final" --b "$O/final_modules" \
  --count-as-failure memory_session_misaligned --output modules_vs_final.json
```

The report's comparisons come from this script (systems of several runs) and from `scripts/analyze_probe_gate.py` (one system against a baseline). The report gives SR 64.98, SPL 58.70 and OSR 72.87 for the final system (+8.59 points against the baseline), and SR 67.05 with the modules (+2.07 against the final system, CI [0.00, +4.03], not an improvement by the rule).

## Differences from the runs in the report

The report's runs split the episodes into thirds and parts, so that each job fits a short slot of a busy queue (`scripts/subset_manifest.py --part I/K`); the records list the parts. Each intermediate model came from its own checkout and runtime root, so that queued jobs never saw changed code. Running everything from one checkout as above gives a different run fingerprint but uses the same logic. In the run with the modules on the final navigator, six of nine parts ended at their time limit, and the 16 episodes no part had completed ran again with the same settings.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

The suite has 312 tests. With NumPy and scikit-learn installed, 309 pass and 3 are skipped (they need a real Habitat runtime and are opt-in). Without NumPy or scikit-learn, the tests that need them are skipped as well. The tests in `integrations/streamvln/tests` need an activated environment (`source scripts/activate.sh`).

## Making the source package

The course's source package holds the code, this guide, the documentation index, the experiment records (`doc/experiments/`), the analysis files that the tests and the dashboard read (`doc/analysis/`) and the six R2R-CE videos of the final system (`doc/demos/2026-11-10_r2r_final_system/`): 311 files in a zip of about 31 MB, of which the videos take 30 MB. The other documents and the other three sets of videos (144 MB) are only in this repository.

```bash
git archive --format=zip --prefix=VLM-Navigation/ -o VLM-Navigation-source.zip main -- \
  .gitattributes .githooks .github .gitignore CONTRIBUTING.md README.md SECURITY.md THIRD_PARTY.md pyproject.toml \
  configs examples integrations scripts src tests \
  doc/README.md doc/README.zh-CN.md doc/reproduce_final_system.md doc/reproduce_final_system.zh-CN.md \
  doc/experiments doc/analysis doc/demos/2026-11-10_r2r_final_system
```
