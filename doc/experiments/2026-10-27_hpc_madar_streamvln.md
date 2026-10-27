# Experiment: moving the frozen StreamVLN evaluation to Madar HPC (H200) and continuing the G1 follow-ups

English | [简体中文](2026-10-27_hpc_madar_streamvln.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-27 (Asia/Dubai)
- Branch: `hpc-madar`, created from `main@5af700e` merged with `online-debug@c312f83` (the G1 evaluator patch, `memory_probe.py` and the paired analysis live on `online-debug`)
- Experiment IDs: `HPC-M0` to `HPC-M3`, see the sub-experiment table
- Category: M0 `diagnostic`; M1 `baseline` (cross-hardware reproduction); M2 and M3 `diagnostic` (G1 memory interventions, `modified_config`: memory-slot content only)
- Status: **in progress**, currently M0 (environment setup)
- Background: [project memory section 9](../PROJECT_MEMORY.md), [G1 record](2026-10-10_g1_memory_probe.md), [memory survey section 7.2](../research/memory_survey.zh-CN.md)
- Review status: draft
- Maintenance: this file is the running record for the whole HPC series. Each completed step adds one row to the run log; results and conclusions are written only after the run has finished and been checked. The Chinese and English versions are kept in sync.

## Why move, and what moves

On the dual-4090 server one full mode takes about 6.2–6.5 h, and a mode with mass timeouts (`none`) about 30 h. G1 still needs `black`, `shuffle` seed 1 and `reverse`; after that, section 7.2 of the survey lines up logprob capture, text arm 1 (a same-machine ReInsVLN reminder-only reproduction) and STOP gates: more than ten further full runs.

Madar's GPU partition has 9 nodes with 8 H200 GPUs (141 GB) each, a 3-day job limit, and Slurm scheduling. Only the **fixed-baseline entry** moves (`scripts/run_legacy.sh` → `integrations/streamvln/scripts/run_eval.sh` → the patched upstream evaluator). The generic runner is out of scope and its results stay `benchmark: false`.

## Protocol fixed in advance (written before any H200 result)

### Sub-experiments

| ID | Content | Category | Manifest | Paired with | Status |
| --- | --- | --- | --- | --- | --- |
| M0 | Environment and pipeline acceptance: environment checks, model load, rendering, 1 episode, 20 episodes; launch-layout invariance check | diagnostic | 1 / 20 | — | in progress |
| M1 | Full `uniform` on H200 plus a cross-hardware comparison with the formal 4090 baseline | baseline (reproduction) | full (1,839) | 4090 run `r2r_baseline_20260916_full` | pending |
| M2 | The three remaining G1 modes, in the order `black` → `shuffle` seed 1 → `reverse` | diagnostic | full | M1 (same hardware and software stack) | pending |
| M3 (optional) | Re-run the 5 completed G1 modes (`none` / `oracle` / `foreign` / `current` / `shuffle` seed 0) on H200 to test whether the memory ladder replicates across hardware | diagnostic | full | M1 | lead to decide |

### Key constraint: results from different hardware are not paired directly

G1's per-episode pairing and its "first 32 actions must match" determinism check both assume the intervention and the baseline ran on the same hardware and software stack. H200 (Hopper, sm_90) and RTX 4090 (Ada, sm_89) use different bf16 matmul and FlashAttention kernels, so greedy decoding can pick a different action when two tokens are nearly tied. Therefore:

1. Every intervention on H200 is paired only with the H200 `uniform` run (M1), never with the 4090 baseline.
2. M1 itself is reported separately as a cross-hardware reproduction and is not part of the G1 ladder.
3. The 5 G1 modes already completed on the 4090s stay paired with the 4090 baseline as recorded; ΔSR values from the two machines are never mixed in one column.

### M1 endpoints and criteria

- Per-episode 4090 outcomes come from `doc/analysis/failure_modes_2026-09-17.json` in the repository: all 804 failures are listed individually (steps, final distance, category) and the other 1,035 episodes are successes. Success can therefore be paired per episode. The 4090 per-episode action sequences are not in the repository; an action-level comparison is done only if the run's `rank_*.jsonl` files are obtained from the 4090 server.
- Primary endpoint: paired ΔSR (H200 − 4090) with a per-episode bootstrap 95% CI (2,000 resamples), a CI clustered by the 11 scenes, and exact McNemar. The equivalence margin is G1's ±2 pp.
- Secondary endpoints: SPL, OSR, timeout rate, SR among stoppers, forced-stop SR, failures that stopped after entering the goal radius; the share of 4090 failures whose steps and final distance match exactly.
- Expectation: not bit-identical; SR within 56.28 ± 2 pp.
- Stop rule: if the ΔSR CI leaves ±2 pp, investigate environment differences (dependency versions, tokenizer repair, patch, renderer) before starting M2.

### M2 endpoints and criteria

- Each mode is paired per episode with M1, with the G1 endpoints: ΔSR with both CIs, exact McNemar, flips +/−, timeout rate, SR among stoppers, forced-stop SR, stops after entering, never-STOP count, first-divergence-step distribution, median steps.
- Determinism check: in every mode, the first 32 actions of every episode must equal M1's.
- Pre-registered predictions: the table in [survey section 4.7](../research/memory_survey.zh-CN.md) (`black` SR estimated 30–40; `reverse` more negative than `shuffle`, estimated −5 to −12 pp; `shuffle` seed 1 inside seed 0's CI [−5.82, −2.17]). When results arrive they are listed side by side as "predicted vs observed".
- Note: those predictions are relative to the 4090 baseline of 56.28, while M2's ΔSR is relative to M1. If M1 is not equivalent to the 4090 run, the prediction table is used for direction only.

### M0 criteria

- Environment checks and model load pass; Habitat's EGL renderer reports NVIDIA; each process's model and rendering contexts sit on the same GPU (checked with `nvidia-smi`).
- Launch-layout invariance: the same 20-episode manifest run with (a) one GPU and one process, (b) several GPUs with one process each, and (c) several processes per GPU must give identical action sequences for every episode. If (b) or (c) disagrees with (a), formal runs use layout (a) only, and the reason is recorded here.
- 20-episode results only validate the pipeline and never enter any interpretation.

### What stays fixed

Manifest generation rule and seed 20260915 (the SHA256 of `full.json` is checked against the 4090 record), per-episode seed rule, prompt template, action parsing, the 500-step limit, scoring, upstream commit `e48f6ff`, weight revision `f1f76c6`, the tokenizer repair (6 files from `1a96b9d`), and dependency pins (`integrations/streamvln/configs/constraints.txt`).

### What may change (engineering, not an experimental factor)

- Launching: Slurm jobs instead of tmux; the number of GPUs and processes per GPU may vary, provided M0's layout-invariance check passes.
- Run fingerprint: still records all source hashes, dependencies, model and scene identities, and additionally the hardware identity (GPU model, driver, CUDA), so H200 and 4090 runs cannot be mistaken for the same condition.

## Reproducible setup (sanitized)

- Runtime directory: `$VLN_RUNTIME_ROOT` on the HPC group project disk, not committed; the Slurm account is given at submission with `--account=<project>`, and its value lives only in the ignored `.local/paths.env`.
- Software: the same pinned versions as on the 4090s (Python 3.9, Torch 2.1.2+cu118, Transformers 4.45.1, FlashAttention 2.6.3, Habitat-Sim 0.2.4 headless, Habitat-Lab `1639e1a`). The H200 driver and CUDA versions are still to be recorded.
- Code: branch `hpc-madar`; each run's `run_metadata.json` records the full fingerprint.

## Blockers and open decisions

| # | Item | Status |
| --- | --- | --- |
| B1 | No MP3D scenes on the HPC. The 11 val_unseen scenes need their `.glb` files and original `.navmesh` files: either the official `download_mp.py` is provided (`scripts/prepare_mp3d.py` only parses its resource address and downloads the 22 needed files), or the scenes are copied from the 4090 server | 2026-10-27 the user provided how to obtain the official script (its address is license-bound and not committed); targeted download pending |
| B2 | Per-episode action sequences of the 4090 baseline are not in the repository; an action-level M1 comparison needs that run's `rank_*.jsonl` from the 4090 server | optional |
| B3 | Whether to run M3 (re-running the 5 completed G1 modes on H200) | lead to decide |

## Run log

| Time (Asia/Dubai) | Step | Result / evidence |
| --- | --- | --- |
| 2026-10-27 20:50 | Read the survey, project memory, G1 record and `online-debug` code; logged in to Madar (Rocky Linux 9.4); GPU partition is 9 nodes × 8 H200 with a 3-day job limit | — |
| 2026-10-27 21:20 | Created branch `hpc-madar`: `main` merged with `online-debug`; the 3 conflicts were index lines or a comment, both sides kept; 147 local unit tests pass (5 skipped), dashboard check and staged publication check pass | merge commit `6e9043e` |
| 2026-10-27 21:40 | The user provided how to obtain the official MP3D download script; B1 unblocked | — |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
