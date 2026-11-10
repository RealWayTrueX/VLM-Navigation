# Experiment: the fine-tuned navigator and its modules on RxR-CE (untouched second benchmark)

English | [简体中文](2026-11-09_rxr_transfer.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-09 (Asia/Dubai)
- Experiment IDs: `RX-B` (released StreamVLN), `RX-N` (the DL5 navigator alone, the course report's final system), `RX-F` (the DL5 navigator with the three modules, DL5-F's settings)
- Category: `comparison` (generalization of methods developed on R2R-CE)
- Review status: draft
- Background: every module and every fine-tuning variant of this project was chosen on R2R-CE val-unseen, which makes the gains there optimistic (the records' caveats). RxR-CE val-unseen uses the same 11 unseen houses but different, much longer instructions and routes, and no decision has used it. StreamVLN's README reports SR 54.4 on RxR-CE for the released checkpoint; its exact setting is not stated, so this record compares only systems run here on the same episodes.
- Maintenance: protocol written on 2026-11-09 before any RxR run. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: protocol fixed; en-US parts of all three systems running (third submission, 2026-11-10 22:35; the first two stopped on technical errors before any episode)

## Question and protocol fixed in advance

**Questions.** (1) Does the navigator fine-tuned with three DAgger rounds on R2R-CE train only keep its gain on RxR-CE val-unseen? (2) Do the three modules add to it there?

**Episodes.** The guide annotations of VLN-CE's `RxR_VLNCE_v0` val-unseen (the archive StreamVLN's README links), English instructions only (en-US and en-IN): 3,669 of the 11,006 episodes, in the 11 val-unseen houses. English only, because the fine-tuning used English R2R instructions and the mirror ensemble swaps the English words left and right. `integrations/streamvln/scripts/prepare_rxr.py` converts them to the R2R format that StreamVLN's Habitat reader loads (instruction text only) and derives `configs/vln_rxr_en.yaml` from the R2R config by changing only the data path: same sensors (640 × 480, hfov 79°), actions (forward 0.25 m, turns of 15°), 500-step limit and 3 m success radius. StreamVLN's own RxR training trajectories were collected with that config.

**Systems.** `RX-B`: the released checkpoint. `RX-N`: the merged DL5 model. `RX-F`: the DL5 model with the probe stop gate (the probe fitted on R2R val-seen only, `probe_gate_l28_dl5_seen.npz`, its τ; N 16, R 1, high threshold 0.9), collision recovery (escape, K 4) and the mirror ensemble, exactly as DL5-F. All three run from one new checkout (`VLM-Navigation-rxr`, patch v15, whose only change from v14 is a memory branch that these runs do not use) with its own runtime root; episode seeds follow from the episode keys as before; one H200 and three processes per part, faulty nodes excluded.

**Endpoints.** Primary: `RX-N` against `RX-B`, and `RX-F` against `RX-N`, each ΔSR over all 3,669 episodes. Secondary: `RX-F` against `RX-B`; SPL, OSR, final distance, the share of episodes that never stop; the gate's rejections and the recovery's escapes. Paired by episode; bootstrap with 2,000 resamples (seed 20261028) over episodes and over the 11 houses; exact McNemar test; an episode that ends with a malformed model output counts as a failure.

**Rule.** An improvement if the episode CI's lower bound is above 0 and p < 0.05; a loss if the upper bound is below 0 and p < 0.05; otherwise no clear difference.

**Expectations, stated in advance.** `RX-N` against `RX-B`: uncertain. The DAgger corrections teach general recovery and could carry over (0 to +5 points), but training on short R2R instructions only could also erode what the released model learned from RxR, so a loss is possible. `RX-F` against `RX-N`: 0 to +3 points; collision recovery may matter more on RxR's longer routes.

**Caveats.** English instructions only; one run per system; RxR's official nDTW is not an endpoint; the 500-step limit may cut long routes short, the same for every system.

**Procedure.** A file preflight and a pilot of the first part of `RX-B` measure the time per episode; only the part size is set from the pilot, and its outcomes count as part of `RX-B`. Then all parts of the three systems are submitted as one-hour jobs, resumed if a job ends early.

**Cost, stated in advance.** Estimated after the pilot; RxR routes are about twice as long as R2R's, so roughly 15 to 20 GPU-hours per navigator run and a third more for `RX-F` (two model calls per decision).

**Amended 2026-11-09 16:10, before any run.** The cost estimate above was too low: R2R parts run at about 110 episodes per H200-hour with three processes (step 9b of the memory record: 1,839 episodes in 17.0 GPU-hours), and RxR routes are about twice as long. Rule fixed now: the pilot runs the first of 31 parts of the 1,223 en-US episodes for `RX-B`. If, at the pilot's speed, all 3,669 English episodes would need at most 130 GPU-hours for the three systems (`RX-F` counted at 4/3), all of them run; otherwise only the 1,223 en-US episodes run, for every system, and the endpoints are computed over them. Either way the pilot's episodes count as part of `RX-B`. `prepare_rxr.py` also writes the en-US and en-IN manifests.

**Demo videos, added 2026-11-10 before any result (illustration, not an endpoint).** After the comparisons, six en-US episodes are run again with `--save-video` for each system (runs `rxdemo_b`, `rxdemo_n`, `rxdemo_f`), composed side by side (`RX-B` | `RX-N` | `RX-F`) with `scripts/compose_probe_videos.py`, and placed in `doc/demos/` with a README in both languages and a manifest of sizes and SHA-256 values, each video decoded in full and reviewed in a contact sheet before it is committed. Chosen from the main runs' paired outcomes: three episodes that `RX-B` fails and `RX-N` succeeds, one that `RX-N` fails and `RX-F` succeeds, one that `RX-B` succeeds and `RX-N` fails, and one that all three fail; within each group, the episode whose actions first differ earliest between the two systems compared (`RX-B` and `RX-N` for the last group), ties broken by episode id. The repeated runs are new runs: where an outcome differs from the main run, the video shows the repeated run and the README says so.

## Reproducible setup

Code: `integrations/streamvln/scripts/prepare_rxr.py` (conversion, config, manifests; `tests/test_rxr_support.py`) and `eval_support.py`, which accepts the dataset `RxR_VLNCE_v0_en` with its own annotation folder and config. The evaluator runs with patch v16 (`integrations/streamvln/patches/streamvln.patch`), which takes the annotation file required at start from the manifest's dataset. Runtime root `vln-runtime-rxr` (env, weights, data and the Hugging Face cache shared with the other runtime roots).

## Run log

| Time (2026-11-09) | Step | Record |
| --- | --- | --- |
| 15:45 | `RxR_VLNCE_v0.zip` downloaded (363,554,335 bytes) and its val-seen and val-unseen files extracted; val-unseen holds 11,006 episodes (hi-IN 3,669, te-IN 3,668, en-IN 2,446, en-US 1,223) in the 11 val-unseen houses | cluster folder `rxr/` |
| 15:56 | Checkout `VLM-Navigation-rxr` (now at b1a349c) and runtime `vln-runtime-rxr` set up: data, environments and weights linked to the shared runtime, StreamVLN copied from the clean e48f6ff clone with patch v15 applied, `bootstrap_legacy.py --check-only` passed. `prepare_rxr.py` wrote the 3,669 English episodes (en-US 1,223, en-IN 2,446; annotation sha256 `24e925a8…`) and `configs/vln_rxr_en.yaml`, which differs from the R2R config only in its data path | runtime `vln-runtime-rxr` |
| 16:01 | Manifests rewritten with their selection field (b1a349c); en-US split into 31 parts of 39–40 episodes (`rxr_us_p01`–`p31`, 1,223 distinct); file preflight of part 1 passed (39 episodes); pilot `rxb_us01` submitted (job 1563887: one H200, 3 CPUs, 1 h) | `rxr/preflight_rxb_us01.log` |
| 16:09 | Chain `rxr/tmp/rx_chain.sh` started under nohup. Preflights of RX-N and RX-F passed (RX-F with the modules but not the gate, which cannot be checked on the login node, as for DL5-F); probe sha256 prefix `68353e6b692702c7`. 92 more en-US parts submitted (RX-B 30, RX-N 31, RX-F 31; RX-F with 1 h 20 min): the en-US parts run for every system under either branch of the subset rule, so they did not wait for the pilot. The chain cancels every RxR job if the first finished part of any system has no completed episode, applies the subset rule when the pilot ends, resumes incomplete parts (two rounds at most), then runs the three comparisons | `rxr/logs/rx_chain.log` |
| 11-10 13:26–13:29 | The pilot `rxb_us01` (job 1563887) and three more `RX-B` parts started and stopped within a minute, before any episode: every rank raised "Derived config points to unexpected annotations", because the evaluator patch (v15) required the R2R annotation file at start, a check the file preflight does not run. The chain cancelled the 89 jobs that had not started, as designed | `rxr/logs/rx_chain.log`; outputs moved to `outputs/failed_v15_1110` |
| 11-10 22:20–22:31 | Patch v16 (e3f4c56): the required file now comes from the manifest's dataset; for R2R it is the same file as before. Checked before use: v16 applies to upstream e48f6ff and differs from v15 only there; on the login node the start check passes for the RxR config and still for R2R; Habitat loads all 3,669 converted episodes, finds every manifest episode, and renders scripted steps with all measures (Mesa llvmpipe, no model). Runtime upgraded from v15 to v16 (`bootstrap_legacy.py --check-only` passes); chain version 2 started | `rxr/tmp/v16/`; `rxr/logs/rx_chain2.log` |
| 11-10 22:31–22:35 | Version 2's first twelve `RX-B` parts stopped while loading the model: the vision tower (SigLIP) was not in the runtime's Hugging Face cache, since the new runtime's `cache/huggingface` was an empty folder instead of the link to the shared cache that the other runtimes have (compute nodes are offline). Chain stopped and all RxR jobs cancelled by hand; the cache linked; both navigators' tokenizer, config and vision tower load offline on the login node | outputs moved to `outputs/failed_cache_1110` |
| 11-10 22:35 | Chain version 3 (`rx_chain3.sh`, which also checks the model files offline before it submits) submitted all 93 en-US parts (pilot `rxb_us01`: job 1568697). The first RxR episodes completed within minutes (18 in the first three `RX-B` parts, no invalid reply) | `rxr/logs/rx_chain3.log` |
