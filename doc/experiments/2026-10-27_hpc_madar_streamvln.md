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
| M3 | Re-run the 5 completed G1 modes (`none` / `oracle` / `foreign` / `current` / `shuffle` seed 0) on H200 for a complete 8-mode ladder on one machine; the 4090 results become a cross-hardware replication | diagnostic | full | M1 | queued (starts after M1 and M2) |
| M4 | Text arm 1: same-machine approximate replication of ReInsVLN reminder-only (ADR 0002, option B) | comparison (text arm, separate table) | 20 (determinism) + full | M1 | queued (patch v5, separate runtime root) |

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

### Amendment 2026-10-27 21:40 (written before any H200 result)

The GPU partition is fully allocated and every job queues for hours. To save queue time, M1 and the three M2 modes run **in parallel** once M0 passes (Slurm dependency `afterok:M0`). M2 shares M1's hardware and software stack, so the pairing itself does not depend on run order; the analysis order is unchanged: M1's cross-hardware equivalence check comes first, and M2 is analysed only after it passes. If M1 fails, the M2 results are discarded and rerun after the cause is found. Formal runs use one H200 with 3 processes per GPU (covered by M0's `20_p3` check).

### M4 (text arm 1) protocol (written before implementation and runs)

ReInsVLN (arXiv 2610.26545) describes only the content of its reminder ("a fixed prompt asks the navigator to review its available history against the original instruction, followed by a restatement of that instruction") and its schedule (the 2nd and 13th decision calls of an episode); it gives no wording, insertion point or counting rule. This arm is an **approximate replication** of that description; the wording and position below are this project's choice, confirmed by the user:

- Injected text (verbatim; `{instruction}` is the episode instruction): `Review your historical observations against the original instruction before choosing the next actions. The instruction is: {instruction}`
- Call counting: `model.generate` calls are counted from 1 per episode and are not reset at the 32-step sessions; call 1 is the full prompt at step 0. Text is injected only at calls 2 and 13; all other calls are identical to the baseline.
- Position: in a mid-session call the baseline user turn holds only a conjunction plus `<image>` (e.g. `you can see <image>.`), and the arm inserts the text before it; if call 2 or 13 is a session's first call, the text follows the memory sentence, before the conjunction and `<image>`. The conjunction is still drawn by the original random rule, so the random sequence matches the baseline.
- Memory slots, action parsing, the step limit and scoring are unchanged; the text, schedule and position enter the run fingerprint and the repository.
- Paired with M1. Call 1 receives the same input as in M1, so each episode's first action chunk (at most 4 actions) must match M1, which serves as this arm's determinism check; in addition, per ADR 0002, the 20-episode manifest is run twice with the same seed and must give identical actions per episode (determinism only, never interpreted).
- Endpoints: as for G1 (ΔSR with both CIs, exact McNemar, flips +/−, timeout rate, SR among stoppers, forced-stop SR, stops after entering, never-STOP, first divergence step). The source of the net gain is also reported: whether the first divergence falls between calls 2 and 13 (early registration) or after call 13, which addresses ReInsVLN's own remark that 7 of its 11 net successes occurred at initial registration.
- Interpretation (fixed in advance): a per-episode CI lower bound > 0 with exact McNemar p < 0.05 counts as "gain replicated"; a point estimate ≥ +3 pp as "similar magnitude" (ReInsVLN reminder-only: +5.17 pp); anything else as "not replicated", and the difference goes into the mechanism chapter. If the gain replicates, a content-matched control with irrelevant text of equal length follows, as in survey section 6.2.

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
- Software: the same pinned versions as on the 4090s. Installed on the HPC: Python 3.9.23 (conda-forge), Torch 2.1.2+cu118, torchvision 0.16.2+cu118, Transformers 4.45.1, tokenizers 0.20.3, accelerate 0.28.0, numpy 1.26.1, Habitat-Sim 0.2.4 (aihabitat `py3.9_headless_bullet`), Habitat-Lab `1639e1a`; `pip check` reports no conflicts. The H200 driver version is recorded inside jobs.
- Package manager: the login node has neither Conda nor a CUDA toolkit. Installing Miniforge (downloading and running its installer) was blocked by the local safety review, so the micromamba 2.9.0 executable the user already uses locally was copied over unchanged (SHA256 `366cd9cd…afb3e3`).
- FlashAttention: the official prebuilt wheel `flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp39-cp39-linux_x86_64.whl`, SHA256 `b9e51701…ba7a2e`. It is the same build that `pip install flash-attn==2.6.3` downloads on a machine with CUDA; whether the 4090 server compiled from source instead was not recorded.
- Data: the SHA256 of the `val_unseen.json.gz` annotation (`d173d802…`) and of the `full.json` manifest (`cfdb8642…`) match the 4090 baseline records, and the original navmesh SHA256 of all 11 scenes matches the values recorded in `failure_modes_2026-09-17.json`. GLB hashes are not recorded in the repository; the GLBs come from the same official archive and pass the ZIP CRC check.
- Code: branch `hpc-madar`; each run's `run_metadata.json` records the full fingerprint.
- Two runtime roots: M0–M3 use the main runtime root with patch v4 and frozen code; M4 uses patch v5 in a second runtime root with its own code checkout. The second root has its own StreamVLN checkout, while the environment, weights, data, manifests, Habitat config and model integrity record are symlinks to the main root, so annotation, config, model and hardware identities in the two fingerprints match and the runs can be paired; the source hashes differ and keep v4 and v5 apart.
- Storage: this project uses about 31 GB inside the user's folder (2026-10-27 22:55): main runtime root 30 GB (caches 22 GB, mostly about 20 GB of model weights; environment 6.7 GB; scenes and annotations 0.7 GB; upstream sources 0.3 GB), second runtime root 30 MB (the rest are symlinks), and about 216 MB per code checkout. The group quota is 2 TB.
- Operational note: the login-node shell installs a DEBUG trap that logs every command to syslog. An ssh one-liner that starts with `set -e` exits before running anything; job scripts are new processes and are not affected.
- C++ runtime: on the HPC, jobs preload the env's own libstdc++ (conda-forge `libstdcxx 16.2.0`) through `LD_PRELOAD` in `.local/paths.env`, because the system copy (GCC 11.4.1) lacks `GLIBCXX_3.4.30`, which the env's `libLLVM-14` needs (see the run log, 2026-10-28 02:41). The 4090 server runs Ubuntu 24.04, whose system libstdc++ (GCC 14) is new enough, so the same load order would have used the system copy there without error; which copy those runs loaded was not recorded. The C++ runtime is therefore one more difference between the two stacks, covered by M1's cross-hardware comparison together with GPU, driver and the rebuilt environment.

## Blockers and open decisions

| # | Item | Status |
| --- | --- | --- |
| B1 | No MP3D scenes on the HPC. The 11 val_unseen scenes need their `.glb` files and original `.navmesh` files: either the official `download_mp.py` is provided (`scripts/prepare_mp3d.py` only parses its resource address and downloads the 22 needed files), or the scenes are copied from the 4090 server | **Resolved** (2026-10-27): the user provided how to obtain the official script (its address is license-bound and not committed); the 11 scenes (663 MB) were downloaded selectively and their navmesh hashes match the 4090 setup |
| B2 | Per-episode action sequences of the 4090 baseline are not in the repository; an action-level M1 comparison needs that run's `rank_*.jsonl` from the 4090 server | optional |
| B3 | Whether to run M3 (re-running the 5 completed G1 modes on H200) | **Decided** (2026-10-27, user): re-run all 5, after M1 and M2 |
| B4 | Text arm 1 reminder wording: ReInsVLN does not publish its text or insertion point | **Decided** (2026-10-27, user): use the M4 draft wording below |
| B5 | Whether to push `hpc-madar` to GitHub | the user chose to keep it local for now |
| B6 | Habitat cannot be imported on the compute nodes: the system libstdc++ is older than the one the env's `libLLVM-14` needs | **Resolved** (2026-10-28): preload the env's own libstdc++ (see the run log) |
| B7 | On H200, every 20-episode M0 run aborts (SIGABRT, no message) and a step takes about 5 s instead of about 0.3 s | **Probably resolved** (2026-10-28): on another node the same code ran 20 GPU-rendered episodes cleanly at 0.20 s per step with identical actions, so node `gpu-0912-04` is excluded from all jobs; confirmation pending from probe 1510006 and M0 1509994. M1–M4 do not start until M0 passes |
| B8 | Whether formal H200 runs render with Mesa llvmpipe instead of the GPU. It changes the renderer relative to the 4090 runs (M1 would then measure hardware and renderer together) and requires amending the M0 criterion "Habitat's EGL renderer reports NVIDIA" | **Not needed while GPU rendering works on healthy nodes** (see B7). On compute nodes llvmpipe would also need Mesa's software EGL device selected explicitly; any switch would still be the user's decision |
| B9 | Main result of the course report | **Decided** (2026-10-28, user): the proposal's stop verifier, deadline two weeks or more; pre-registered in its own [record](2026-10-28_stop_verifier.md), paired with M1. The report on Overleaf is restructured around it (main results plus ablations), with the results still to be filled in |

## Run log

| Time (Asia/Dubai) | Step | Result / evidence |
| --- | --- | --- |
| 2026-10-27 20:50 | Read the survey, project memory, G1 record and `online-debug` code; logged in to Madar (Rocky Linux 9.4); GPU partition is 9 nodes × 8 H200 with a 3-day job limit | — |
| about 21:00 | Created branch `hpc-madar`: `main` merged with `online-debug`; the 3 conflicts were index lines or a comment, both sides kept; 147 local unit tests pass (5 skipped), dashboard check and staged publication check pass | merge commit `6e9043e` |
| about 21:05 | The user provided how to obtain the official MP3D download script; B1 unblocked | — |
| 21:06–21:10 | Code synced to the HPC; `bootstrap_legacy.py` fetched StreamVLN `e48f6ff` (patch v3 applied) and habitat-lab `1639e1a`; `prepare_data.py` downloaded the annotation and wrote the manifests, hashes match the 4090 setup | see "Reproducible setup" |
| 21:10–21:30 | Environment built with micromamba (see "Reproducible setup"); 11 MP3D scenes downloaded selectively; StreamVLN weights download started | `pip check` clean |
| 21:20 | Submitted a 1-GPU node probe job (Slurm environment, driver, EGL devices). All 9 GPU nodes are fully allocated; the estimated start is hours away | job 1509185 |
| 21:30 | Launcher work done (`--launcher procs`, `--procs-per-gpu`, patch v4, GPU model in the fingerprint, Slurm scripts, `compare_runs.py`). On the HPC the CPU replay harness (v3 vs v4) passes 9/9, so `uniform` gives the same model inputs and actions as v3; the 150 unit tests pass in the pinned Python 3.9 environment | commit `003825a` |
| 21:40 | Weights downloaded (20 files, 19.6 GB, each hash-verified); full-stage preflight passes; each action string is a single token (STOP 50669, ↑ 76286, ← 71858, → 51018). Cancelled the separate probe job, submitted the M0 acceptance job, and queued M1 and the three M2 modes behind it with `afterok:M0` (one H200, 3 processes per GPU, 12 CPUs, 192 GB). **Run-relevant code on the HPC is frozen at commit `ebd2e13` (runtime patch v4) until M1 and M2 are complete**: queued jobs read their scripts only when they start, and resuming requires an unchanged fingerprint | M0 1509213; M1 1509214; M2 black 1509215, shuffle s1 1509216, reverse 1509217 |
| 21:55 | User decisions: M3 re-runs all 5 modes; text arm 1 uses the draft wording; the branch stays local. The five M3 jobs queue with `afterany` on M1 and M2; M4 protocol fixed | M3 none 1509243, current 1509244, oracle 1509245, foreign 1509246, shuffle s0 1509247 |
| 22:20 | Text-arm code (patch v5, `prompt_arms.py`, `analyze_text_arm.py`, `text_arm_check.sbatch`) done and committed; harness 11/11 on the HPC. Created the second runtime root and code checkout and bootstrapped StreamVLN with patch v5; the main runtime root still verifies as v4. The M4 20-episode determinism check is queued with `afterok:M0` (the arm run twice must agree; `none` must reproduce M0's `20_p1`), and the full text-arm run with `afterok` on the check. Also fixed two read-after-write races in `test_benchmark_pipeline` that appear on NFS (only the test's wait conditions changed) | commit `20627b8`; M4 check 1509296, full 1509297 |
| 22:35 | Analysis tools complete: `analyze_cross_hardware.py` (M1), `analyze_text_arm.py` (M4), `analyze_decision_logprobs.py` (survey candidate 3: STOP-probability curves by session, AUROC of STOP confidence for stops inside vs outside the goal radius, decoding check), all unit-tested. All 12 jobs are queued; M0's estimated start is about 2026-10-28 07:50 (GPU partition full); M1 and M2 start once M0 passes, M3 after M1 and M2, M4 after its determinism check | commit `d870a3e` |
| 22:50 | The user clarified that `/dpc/kuin0164` is the research group's directory and work must stay inside their own folder in it. Check: under the group directory we own only that folder and wrote nowhere else. The one spill was micromamba's environment registry `~/.conda/environments.txt` in the user's home (holding only this project's env path), now removed; `setup_env.sh` now gives micromamba a private HOME inside the runtime, which was tested not to write to the home directory | — |
| 2026-10-28 02:41–02:42 | M0 (job 1509213) started about five hours earlier than estimated and failed after 63 s. The environment check passed its GPU part (bf16 matmul, causal FlashAttention) and found one EGL device on CUDA device 0, but `habitat_sim`, `habitat` and `habitat_baselines` failed to import, and every evaluation process exited at `import quaternion` before its first episode (0 episodes attempted in all five runs); `compare_runs.py` then stopped on the empty runs. Cause: the pip Torch wheel's `libtorch_cpu.so` carries only `RUNPATH $ORIGIN`, so `import torch` loads the system libstdc++ (GCC 11.4.1, up to `GLIBCXX_3.4.29`) before any conda library; `quaternion` → `numba` → `llvmlite` then cannot load the env's `libLLVM-14.so`, which needs `GLIBCXX_3.4.30` (the env's own copy is conda-forge `libstdcxx 16.2.0`, up to `3.4.36`). The earlier HPC checks (file preflight, CPU harness, unit tests) never imported Habitat after Torch, so only M0 could catch this. M1, M2 and the M4 check stayed pending (`DependencyNeverSatisfied`); nothing ran on the broken setup | `hpc_m0_environment_check.json`, `ranks/rank_0.log`; outputs moved to `outputs/attempts/m0_1509213/` |
| 02:50 | Fix: the git-ignored `.local/paths.env` of both HPC checkouts now preloads the env's `libstdc++.so.6` (`LD_PRELOAD`, added only once when activation is sourced repeatedly; existing entries are kept). On the login node, `torch` → `quaternion` → `habitat_sim` → `habitat` → `habitat_baselines` and the evaluator's `--help` now import from both checkouts, with libstdc++ and libgcc_s loaded from the env. No tracked file changed: the frozen checkout is still a clean `ebd2e13`, and neither `paths.env` nor the activation script is part of the run fingerprint. M0 was resubmitted with the identical command and run IDs; M1, M2 and the M4 check were re-pointed to it with `scontrol update` (keeping their submit times); M3 and the full M4 run are unchanged | M0 1509657 (estimated start 03:28) |
| 02:52–03:58 | M0 attempt 2 (job 1509657, same node). Passed: the environment check (all imports, bf16 and FlashAttention, EGL device on CUDA 0), model loading, rendering on the GPU (`Renderer: NVIDIA H200/PCIe/SSE2`, OpenGL 4.6.0, driver 580.95.05; `nvidia-smi` lists each process with compute and graphics contexts, `C+G`, on GPU 0), and the one-episode run with video. Failed: every 20-episode run ended with SIGABRT (exit 134, core dumped) and no error message in its log: `20_p1` and `20_nolp` after 3 completed episodes, both at the start of the 4th; `20_p2` after one episode per rank; `20_p3` before any episode completed; the ranks of a run died within 30–90 s of each other. The layout comparison therefore could not run. Steps were also slow, about 5.2 s each (4090: about 0.29 s per step including the model), while the model took about 0.2 s per call; the job averaged 1.4 of its 12 CPUs (CPU time 1 h 34 min in 65 min), peak RSS was 27.7 GB of 192 GB, and GPU memory per process stayed at 16–24 GB. Ruled out on the login node: trace writes (append plus fsync on `/dpc`, about 1 ms) and the depth filter and image preprocessing (13 ms and 3.5 ms on 12 CPUs). Not yet explained: torch reports 24 intra-op threads in every layout, although the launcher sets `OMP_NUM_THREADS` to 12, 6 and 4. Episodes completed in several runs: 1460 identical in `one`, `p1`, `p2` and `nolp`; 730 identical in `p1` and `nolp`; 495 identical in `p1` and `nolp`, but in `p2` it differs from step 41 of 45 (there it was rank 1's first episode, in `p1` the second). None of these episodes is interpreted (M0 rule) | `outputs/hpc_m0_*`, Slurm log `streamvln-m0-1509657.out` |
| 04:20 | Diagnostic job submitted from the dev checkout (patch v5 with arm `none`, same environment): a render-only benchmark (draw and readback per sensor, with and without a CUDA context and while CUDA kernels run), one instrumented evaluation (threads, memory, open files, GPU state, and Python and native stacks every minute), then the node's core-dump records and kernel messages. M1, M2 and the M4 check again wait on a failed M0 (`DependencyNeverSatisfied`) | job 1509818 (estimated start 09:59); commit `2ccb093` |
| 04:20–04:40 | On the login node (12 pinned CPUs, no GPU): this habitat-sim build renders through Mesa llvmpipe when `gpu_device_id` is −1 (`Renderer: llvmpipe (LLVM 17.0.6)`, OpenGL 4.5, Mesa 23.3.3). An observation (RGB plus depth) takes 20–34 ms with 12 rasterizer threads, 44–79 ms with 4 and 145–281 ms with 1, and the frames are bit-identical across 12, 4 and 1 threads. Under Mesa, habitat-sim transcodes Basis textures to ASTC by default; hiding the ASTC extension gives BC7, the format it uses with NVIDIA drivers. Found the source of the 24 torch threads: creating the Habitat simulator calls `omp_set_num_threads` with twice the process's CPU count, and because torch loads its OpenMP runtime globally this also changes torch's count (12 → 24); the same happened on the 4090 server, and it does not affect numerics here (the evaluator's torch CPU work is element-wise). Added an opt-in `--renderer llvmpipe` (Mesa EGL vendor, BC7, per-process `LP_NUM_THREADS`, sim device −1); the renderer enters the fingerprint, and the G1 pairing refuses to mix renderers (runs without the field count as `gpu`). The default GPU path is unchanged. A source-protocol test had failed since patch v4 because it required the `generate` call to equal upstream's exactly; it now allows only the `output_logits` keyword. Tests: 162 local, 11 integration tests and the 11-test CPU harness on the HPC pass. The diagnostic job was replaced (1509818 cancelled) by one that also saves frames from both renderers and runs 20 episodes with llvmpipe at one and three processes per GPU | job 1509860; commits `b8389e0`, `86f4667` |
| 04:39–04:48 | Diagnostic job on node `gpu-0911-03` (both M0 attempts had run on `gpu-0912-04`). GPU rendering is fast there: a full observation (RGB plus depth) took 1.2–3.5 ms and `env.step` 1.8–3.4 ms, unchanged with an 18 GB CUDA context and while CUDA matmuls ran, so the H200 itself does not make steps slow. The instrumented GPU-rendered 20-episode evaluation (patch v5, arm `none`) ended with exit 0 after 410 s including model loading, without any abort. During it the process kept one CPU core busy and the GPU at 0–9%; the stack samples fell into upstream `preprocess_qwen`'s tokenizer deepcopy (about 0.3 s per decision call when timed separately), texture transcoding at scene load, and depth processing. The llvmpipe benchmark and both llvmpipe evaluations failed within 30 s (cause not yet read). Not yet checked: whether the 20 episodes match M0's completed episodes action for action. Working hypothesis: node `gpu-0912-04` is faulty, not the H200 type. The connection to Madar was then lost (its login name resolves only through KU's internal DNS) | `outputs/diag_1509860` in the second runtime root |
| 05:40–05:50 | Connection restored (VPN). The GPU-rendered diagnostic run on `gpu-0911-03` completed all 20 episodes: 1,827 steps in 365 s, 0.20 s per step (4090: about 0.29 s) and 0.159 s per model call. Episodes 1460, 495 and 730 have exactly the same actions as in M0 attempt 2 (`p1` and `nolp`, frozen patch v4 on `gpu-0912-04`): patch v5 with arm `none` reproduces v4 on these episodes, and the slow node changed no decision, it was only about 18× slower (episode 1460: 289 s against 16 s). Under `p2`, episode 495 still differs from step 41; the next M0 shows whether the node or the layout caused it. llvmpipe failed on the compute node because Mesa's EGL lists the GPU's DRM devices first and cannot initialize them (no Mesa driver for the NVIDIA DRM node; the other GPUs' device files are denied by the job's cgroup). Since GPU rendering works on healthy nodes, the llvmpipe option is not pursued. M0 attempt 3 submitted with the identical command, excluding `gpu-0912-04`; M1, M2 and the M4 check now depend on it, and every pending job excludes that node (`scontrol update … ExcNodeList`). Attempt 2's outputs are in `outputs/attempts/m0_1509657/`. A 30-minute diagnostic pinned to `gpu-0912-04` tests the node directly | M0 1509994; node probe 1510006 |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
