# Experiment: moving the frozen StreamVLN evaluation to Madar HPC (H200) and continuing the G1 follow-ups

English | [简体中文](2026-10-27_hpc_madar_streamvln.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-27 (Asia/Dubai)
- Branch: `hpc-madar`, created from `main@5af700e` merged with `online-debug@c312f83` (the G1 evaluator patch, `memory_probe.py` and the paired analysis live on `online-debug`)
- Experiment IDs: `HPC-M0` to `HPC-M3`, see the sub-experiment table
- Category: M0 `diagnostic`; M1 `baseline` (cross-hardware reproduction); M2 and M3 `diagnostic` (G1 memory interventions, `modified_config`: memory-slot content only)
- Status: **in progress**: M0 passed (2026-10-28 07:27). M1, M2 shuffle seed 1 and M4 finished on 2026-10-28 and are analysed (see "Results"): M1 is equivalent to the 4090 baseline, and M4 does not replicate ReInsVLN's gain. M2 black and reverse and four of the five M3 jobs finished on 2026-10-29 and are analysed (see "Results"); M3 `none` is still running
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
| M0 | Environment and pipeline acceptance: environment checks, model load, rendering, 1 episode, 20 episodes; launch-layout invariance check | diagnostic | 1 / 20 | — | **passed** (2026-10-28, attempt 3) |
| M1 | Full `uniform` on H200 plus a cross-hardware comparison with the formal 4090 baseline | baseline (reproduction) | full (1,839) | 4090 run `r2r_baseline_20260916_full` | **done** (job 1509214): equivalent within ±2 pp, see "Results" |
| M2 | The three remaining G1 modes, in the order `black` → `shuffle` seed 1 → `reverse` | diagnostic | full | M1 (same hardware and software stack) | **done**: shuffle seed 1 (1509216), black (1511483) and reverse (1511484), the last two resubmitted with `--resume` after B11; see "Results" |
| M3 | Re-run the 5 completed G1 modes (`none` / `oracle` / `foreign` / `current` / `shuffle` seed 0) on H200 for a complete 8-mode ladder on one machine; the 4090 results become a cross-hardware replication | diagnostic | full | M1 | `oracle`, `foreign`, `current` and `shuffle` seed 0 **done** (1509245, 1509246, 1509244, 1509247; see "Results"); `none` running (1509243) |
| M4 | Text arm 1: same-machine approximate replication of ReInsVLN reminder-only (ADR 0002, option B) | comparison (text arm, separate table) | 20 (determinism) + full | M1 | **done**: 20-episode check passed (2026-10-28 10:04); full run 1509297: gain not replicated, see "Results" |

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
| B7 | On H200, every 20-episode M0 run aborts (SIGABRT, no message) and a step takes about 5 s instead of about 0.3 s | **Resolved** (2026-10-28): a fault of node `gpu-0912-04` (its kernel log shows NVIDIA Xid 109, CTX SWITCH TIMEOUT, from the M0 attempt-2 processes); on `gpu-0911-03` M0 passed with 0.20 s per step and identical actions in all layouts. The node is excluded from all jobs (`VLN_SLURM_EXCLUDE`). Not reported: HPC support handles faulty nodes itself (user, 2026-10-28) |
| B8 | Whether formal H200 runs render with Mesa llvmpipe instead of the GPU. It changes the renderer relative to the 4090 runs (M1 would then measure hardware and renderer together) and requires amending the M0 criterion "Habitat's EGL renderer reports NVIDIA" | **Not needed while GPU rendering works on healthy nodes** (see B7). On compute nodes llvmpipe would also need Mesa's software EGL device selected explicitly; any switch would still be the user's decision |
| B9 | Main result of the course report | **Decided** (2026-10-28, user): the proposal's stop verifier, deadline two weeks or more; pre-registered in its own [record](2026-10-28_stop_verifier.md), paired with M1. The report on Overleaf is restructured around it (main results plus ablations), with the results still to be filled in |
| B10 | The diagnostic field `decision_logprobs.action_first_token` (patches v4 and v5) is read at the first generated token, which is the chat header `<\|im_start\|>`, not the first action: each reply is `<\|im_start\|>assistant\n`, the actions and `<\|im_end\|>` | **Resolved in the analysis** (2026-10-28): decoding and actions never depended on the field. The frozen v4 runs keep it; `analyze_decision_logprobs.py` no longer uses it and reads the first action's position from the logged token IDs (see the run log). Patch v6 also logs the action log-probabilities at the first action |
| B11 | M2 `black` and `reverse` aborted on node `gpu-0913-01` with the signature of B7: all three evaluation processes of each job ended with SIGABRT and no message after 13–18 minutes, having made only 6 to 23 model calls each and completed no episode | **Resolved** (2026-10-28): a GPU fault of node `gpu-0913-01`, as in B7. Its kernel log has NVIDIA Xid 109 (`CTX SWITCH TIMEOUT`) only on the two GPUs that the aborted jobs used (probe 1511481, 18:39). The node is excluded from every pending job and from new submissions, and both runs were resubmitted unchanged with `--resume`. The nodes are not reported, because HPC support handles faulty nodes itself (user, 2026-10-28) |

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
| 07:03–07:27 | **M0 attempt 3 passed** (job 1509994, node `gpu-0911-03`). Environment check, model load and GPU rendering pass (`Renderer: NVIDIA H200/PCIe/SSE2`); all 8 evaluation processes held compute and graphics contexts (`C+G`) on GPU 0. The one-episode run with video completed, and so did all 20 episodes of `p1`, `p2`, `p3` and `nolp`; their action sequences are identical in every episode across the four layouts (`all_identical: true`). Speed: 0.20 s per step in `p1` and `nolp` (0.153 s per model call); 0.24 s per step and process in `p2` and `p3` (0.24–0.25 s per call), so two and three processes per GPU give about 1.7× and 2.5× the throughput of one. Episode 495, which differed from step 41 under `p2` on `gpu-0912-04`, now has identical actions under `p2` (45 steps): the faulty node caused that difference, not the layout. The 20-episode results are not interpreted (M0 rule). M1, M2 and the M4 check became eligible at 07:26 and wait for GPUs (estimated starts: M4 check 09:59, M1 15:12, M2 from 01:32 on 10-29) | `outputs/hpc_m0_*`, `hpc_m0_layout_check.json`, Slurm log `streamvln-m0-1509994.out` |
| 07:14–07:20 | Node probe 1510006 on `gpu-0912-04`: the render benchmark was as fast as on `gpu-0911-03` (a full observation 1.1 ms with an 18 GB CUDA context and while CUDA matmuls run), yet the instrumented evaluation again took about 5 s per step (24 actions in its 2.5-minute budget, model calls 0.14 s) and finished no episode. The node's kernel log holds 200 NVIDIA Xid 109 lines (`CTX SWITCH TIMEOUT`, GPU at PCI `0000:9b:00`) from 03:26 to 03:43, from five Python processes, two and then three, the order of M0 attempt 2's `20_p2` and `20_p3` runs (the excerpt keeps only the last 200 matching lines); none during the probe. Conclusion: a GPU fault on that node (B7) | `outputs/diag_1510006*` in the second runtime root |
| 07:28 | Queue order for the course report (B9): M2 and M3 got `nice 10` (priority 2188 → 2179), so the stop-verifier jobs submitted later start before them; M1 and M4 unchanged. A free GPU still goes to M2 when nothing else of ours waits. Reversible with `scontrol update JobId=… Nice=0` | — |
| 07:30 | B10 found while reading the probe traces: `action_first_token` holds about −40 for all four actions in every call, because it is read at `<\|im_start\|>`. Affected: part (1) of `analyze_decision_logprobs.py`, P(STOP first) by session. Not affected: part (2), the STOP token's probability where it was generated, nor the logged token IDs and their log-probabilities. Nothing derived from part (1) has been reported | — |
| 09:48–10:16 | Jobs started as GPUs freed: M1 at 09:48 (job 1509214, `gpu-0912-01`); M2 `black` at 10:03, `shuffle` seed 1 at 10:04 and `reverse` at 10:07; the M4 full run at 10:15 (1509297, `gpu-0911-03`). **The M4 check passed** (job 1509296, `gpu-0912-02`, 09:50–10:04). Arm `none` of patch v5 has the same actions as M0 `p1` in 20 of 20 episodes. The two repeats of the reminder arm are identical in 20 of 20 | `outputs/hpc_m4_20_regression_check.json`, `outputs/hpc_m4_20_repeat_check.json` in the v5 runtime root |
| 10:17–10:25 | M2 `black` (1509215) and `reverse` (1509217), both on `gpu-0913-01`, aborted after 13.5 and 18 minutes (B11). All three processes of each job ended with SIGABRT and no message (exit 134). Each process had made only 6 to 23 model calls and no episode had completed | `logs/slurm/vln-hpc_m2_*_full-15092{15,17}.out` |
| 10:33–10:40 | `gpu-0913-01` added to the node exclusion of every pending job: the five M3 jobs and the stop-verifier jobs. M2 `black` and `reverse` resubmitted with unchanged arguments plus `--resume`, `nice 10` (as in the 07:28 queue order) and both faulty nodes excluded (jobs 1511483 and 1511484). A kernel-log probe on `gpu-0913-01` is queued (1511481) | — |
| 13:25–13:51 | M1 (1509214, `gpu-0912-01`, ended 13:25), M2 `shuffle` seed 1 (1509216, `gpu-0912-02`, 13:41) and M4 (1509297, `gpu-0911-03`, 13:51) finished. Each completed 1,839 of 1,839 episodes with no technical error and exit 0, in 3 h 36–37 min with three processes on one H200 | `outputs/hpc_m1_uniform_full`, `outputs/hpc_m2_shuffle_s1_full`; `outputs/hpc_m4_reminder_full` in the v5 runtime root |
| 14:39–14:45 | Analyses, run from the verifier checkout (`74cd836`; reads the runs only): `analyze_cross_hardware.py` (M1 against the 4090 run), `analyze_memory_probe.py` (M2 `shuffle` seed 1 against M1), `analyze_text_arm.py` (M4 against M1) and `analyze_decision_logprobs.py` (M1, STOP confidence). M1 passes its stop rule, so M2 is analysed as planned (amendment 2026-10-27 21:40). Results under "Results". The kernel-log probe 1511481 is still pending | `analysis/` in the main runtime root |
| 16:30 | Queue order kept as decided at 07:28: the new stop-verifier grid (twelve jobs, priority 2159) would have queued behind M3, whose accumulated age had lifted it to 2165 despite `nice 10`. M2 and M3 jobs now have `nice 50` (M2 2144, M3 2125); age grows at the same rate for all jobs, so the order holds. Reversible with `scontrol update JobId=… Nice=0` | — |
| 18:39 | Kernel-log probe 1511481 on `gpu-0913-01`. The node's log holds 563 NVIDIA Xid lines since 2026-05-20. All 291 Xid 109 lines (`CTX SWITCH TIMEOUT`) are on two GPUs, the ones the aborted M2 jobs used according to the `nvidia-smi` line in their Slurm logs: PCI `5D:00` (`black`, 152 lines) and `3B:00` (`reverse`, 139 lines). The last lines, 10:23:40–10:24:06, come from three Python processes on `3B:00`, a minute before `reverse` ended. The node's other six GPUs have no Xid 109. The probe printed the lines only as counts by GPU and code, so the times of the `5D:00` lines are not known. Conclusion: the GPU fault of B7, here on `gpu-0913-01`; B11 resolved, the node stays excluded | `logs/slurm/node-kernlog-1511481.out` in the verifier runtime root |
| 2026-10-29 01:06–01:58 | GPUs freed by the stop-verifier grid went to M2 and M3, whose `nice 50` only orders them behind our stop-verifier jobs. Started: M2 `black` 01:06 (1511483, `gpu-0913-02`) and `reverse` 01:10 (1511484, `gpu-0911-03`); M3 `none` 01:18 (1509243, `gpu-0912-02`), `current` 01:42 (1509244, `gpu-0911-02`), `oracle` 01:48 (1509245, `gpu-0911-03`), `foreign` 01:58 (1509246, `gpu-0912-02`) and `shuffle` seed 0 01:58 (1509247, `gpu-0913-02`). At 02:10 all seven were writing episodes; none runs on an excluded node | — |
| 05:07–10:19 | Six jobs finished, each with 1,839 of 1,839 episodes, exit 0 and no technical error: M2 `reverse` at 05:07 (3 h 57 min), M3 `foreign` 05:11 (3 h 13 min), `oracle` 05:34 (3 h 46 min), `shuffle` seed 0 05:40 (3 h 42 min), `current` 09:16 (7 h 35 min) and M2 `black` 10:19 (9 h 13 min). M3 `none` is still running | `outputs/hpc_m2_{black,reverse}_full`, `outputs/hpc_m3_{current,oracle,foreign,shuffle_s0}_full` |
| 10:49–10:50 | `analyze_memory_probe.py` against M1 for these six runs, run from the verifier checkout (`f6d2a63`; it only reads results). The determinism check passed in all six: no episode differs from M1 before action 32. Results under "Results" | `analysis/m2_{black,reverse}`, `analysis/m3_{current,oracle,foreign,shuffle_s0}` in the main runtime root |

## Results

### M1: H200 against the 4090 baseline (job 1509214)

| Metric | 4090 (`r2r_baseline_20260916_full`) | H200 (M1) |
| --- | ---: | ---: |
| SR (%) | 56.28 | 56.39 |
| SPL (×100) | 50.05 | 50.14 |
| Oracle SR (%) | 63.89 | 63.84 |
| Never stopped (limit hit, %) | 4.46 | 4.79 |
| SR among stoppers (%) | 58.91 | 59.22 |
| Forced-stop SR (%) | 56.39 | 56.55 |

- Paired ΔSR (H200 − 4090): +0.11 pp, 95% CI [−1.09, +1.36] over episodes and [−1.37, +1.45] over scene clusters; exact McNemar p = 0.93; flips +67 / −65.
- Both CIs lie inside the ±2 pp margin, so **M1 is equivalent to the 4090 baseline** and its stop rule is not triggered.
- As expected, the runs are not bit-identical: 132 of 1,839 episodes (7.2%) changed outcome, in both directions. Of the 737 episodes that failed on both machines, 507 (68.8%) ended with the same number of steps and the same final distance.
- The navigator's own STOP confidence (`analyze_decision_logprobs.py`, part 2, unaffected by B10): at the 1,751 executed stops, the mean probability of the STOP token is 0.653 at the 1,037 successful stops and 0.623 at the 714 stops outside the goal radius; AUROC 0.536.

### M2 `shuffle` seed 1, paired with M1 (job 1509216)

| Metric | M1 | `shuffle` s1 | Δ (episode CI) | Δ (scene-cluster CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 56.39 | 51.39 | −5.00 [−6.80, −3.15] | [−7.77, −1.85] |
| SPL (×100) | 50.14 | 46.45 | −3.69 [−5.14, −2.28] | [−5.57, −1.40] |
| Oracle SR (pp) | 63.84 | 59.82 | −4.02 [−5.44, −2.56] | [−6.32, −1.60] |
| Final distance (m) | 4.92 | 5.25 | +0.33 [+0.17, +0.49] | [+0.10, +0.59] |

- Flips +95 / −187, exact McNemar p = 4.6 × 10⁻⁸.
- Determinism check passed: no episode differs from M1 before action 32. The 35 episodes that end before memory enters are identical throughout.
- STOP endpoints: never stopped 88 → 80; SR among stoppers 59.22 → 53.72%; failed stops after having entered the goal radius 134 → 152; forced-stop SR −5.00 [−6.74, −3.37] pp; median steps 60 → 56.
- After memory entered, the first divergence came after a median of 3 actions; 217 of the 1,804 memory-exposed episodes kept identical actions.
- Predicted against observed ([survey section 4.7](../research/memory_survey.zh-CN.md)): "`shuffle` seed 1 inside seed 0's CI [−5.82, −2.17]". Observed −5.00, inside (seed 0 on the 4090s: −3.97, flips +114 / −187). The prediction was relative to the 4090 baseline; M1 is equivalent to it, so the comparison holds. `black` and `reverse` are pending.

### The memory ladder on H200: M2 `black` and `reverse`, M3 (jobs 1511483–1511484, 1509244–1509247)

Each mode is paired with M1. ΔSR in points with the 95% bootstrap CI over episodes and over scene clusters; the last column is the same mode on the 4090s against the 4090 baseline (G1):

| Mode (sub-experiment) | SR % | ΔSR [episodes] | [scene clusters] | SPL ×100 | Oracle SR % | Flips +/− | Never stopped | Stopped after entering | 4090 ΔSR |
| --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `uniform` (M1) | 56.39 | — | — | 50.14 | 63.84 | — | 88 | 134 | — |
| `oracle` ◇ (M3) | 55.41 | −0.98 [−2.61, +0.65] | [−2.25, +0.14] | 48.95 | 64.49 | +108 / −126 | 99 | 158 | −0.92 [−2.39, +0.65] |
| `shuffle` seed 1 (M2) | 51.39 | −5.00 [−6.80, −3.15] | [−7.77, −1.85] | 46.45 | 59.82 | +95 / −187 | 80 | 152 | — |
| `shuffle` seed 0 (M3) | 51.22 | −5.17 [−6.96, −3.26] | [−7.25, −2.42] | 46.25 | 60.03 | +101 / −196 | 83 | 156 | −3.97 [−5.82, −2.17] |
| `reverse` (M2) | 48.99 | −7.40 [−9.46, −5.38] | [−10.20, −4.84] | 42.78 | 62.43 | +118 / −254 | 89 | 239 | — |
| `foreign` ◇ (M3) | 43.67 | −12.72 [−14.79, −10.60] | [−16.15, −8.39] | 39.48 | 52.31 | +89 / −323 | 67 | 148 | −11.85 [−13.92, −9.84] |
| `black` (M2) | 38.44 | −17.94 [−20.45, −15.50] | [−23.74, −12.67] | 28.24 | 75.64 | +138 / −468 | 458 | 397 | — |
| `current` (M3) | 38.44 | −17.94 [−20.34, −15.55] | [−22.67, −14.02] | 29.47 | 71.56 | +114 / −444 | 346 | 418 | −16.75 [−19.20, −14.30] |
| `none` (M3) | running | | | | | | | | −43.72 [−46.22, −41.11] |

- Exact McNemar p < 10⁻⁴ for every mode except `oracle` (p = 0.27). In all six new runs no episode differs from M1 before action 32.
- **Cross-hardware replication (M3).** Each H200 ΔSR lies inside the 4090 CI of the same mode, and the order is the same: `uniform` ≈ `oracle` > `shuffle` > `foreign` > `current`. The two ΔSRs use different baselines, which M1 showed to be equivalent.
- **Predicted against observed** ([survey section 4.7](../research/memory_survey.zh-CN.md)): `black` SR was estimated at 30–40, observed 38.44 (inside). `reverse` was predicted to be more negative than `shuffle`, at −5 to −12 points; observed −7.40, below both `shuffle` seeds (inside).
- **Reading.** `black` and `current` keep the memory sentence and the eight slots but carry no history; both lose about 18 points. Both also raise the never-stopped count (458 and 346 against 88) and the stops after entering the goal radius (397 and 418 against 134), so their Oracle SR rises while SR falls. Reversing the frames' order costs more than shuffling it (−7.40 against −5.00 and −5.17). Re-selecting the frames with the true route still gains nothing (`oracle`). The `none` row and the format decomposition wait for M3 `none`.

### M4: text arm 1 (ReInsVLN reminder), paired with M1 (job 1509297)

| Metric | M1 | M4 | Δ (episode CI) | Δ (scene-cluster CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 56.39 | 56.77 | +0.38 [−1.36, +2.12] | [−1.45, +2.04] |
| SPL (×100) | 50.14 | 50.95 | +0.81 [−0.72, +2.25] | — |
| Forced-stop SR (pp) | 56.55 | 56.99 | +0.44 [−1.14, +2.18] | — |

- Flips +131 / −124, exact McNemar p = 0.71.
- Determinism check passed: in every episode the actions before decision call 2 equal M1's.
- Other STOP endpoints: never stopped 88 → 86; SR among stoppers 59.22 → 59.56%.
- The reminder was injected at calls 2 and 13 in 1,354 episodes, and only at call 2 in the 485 episodes that ended before call 13.
- Where the first divergence fell: from call 2 in 890 episodes, from call 13 in 371; 578 episodes kept identical actions. Flips by phase: from call 2 +116 / −96, from call 13 +15 / −28.
- Pre-registered reading: the CI lower bound is below 0 and p ≥ 0.05, and the point estimate is below +3 pp, so the result is **not replicated** (ReInsVLN reports +5.17 pp for reminder-only). By the protocol the content-matched control is not run, since it follows only a replicated gain.

## Evidence, conclusions and limitations

- **M1.** The H200 stack reproduces the 4090 baseline within ±2 pp, so the H200 runs can stand in for it, but they are paired only with M1. Moving to another machine still flips the outcome of 7.2% of episodes in both directions; this is the noise that the pairing rule keeps out of the H200 comparisons.
- **M2 (partial).** On H200 the `shuffle` control costs 5.00 SR points, close to seed 0 on the 4090s (−3.97). The frozen policy is sensitive to the order of its memory frames. The G1 conclusion is written when `black` and `reverse` are in.
- **M4.** With this project's wording and position (ReInsVLN publishes neither), a reminder at calls 2 and 13 does not change SR on R2R-CE val-unseen: +0.38 pp, CI [−1.36, +2.12]. The result concerns this wording; it does not rule out that another wording works.
- **STOP confidence.** The navigator's STOP probability hardly separates correct from wrong stops (AUROC 0.536). A threshold on it would be a weak stop check, which supports verifying stops with external evidence (the [stop-verifier record](2026-10-28_stop_verifier.md)).
