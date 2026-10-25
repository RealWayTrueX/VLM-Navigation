# Project memory: a complete hand-off manual for people and agents

English | [简体中文](PROJECT_MEMORY.zh-CN.md)

- Last updated: 2026-10-22
- What this file is: the "whole-picture manual" of the VLM-Navigation project. A new member or a newly assigned agent should be able to read it and know, without digging through chat history, what the project does, why, how far it has got, which numbers can be trusted, and what to do next.
- The linked experiment records are authoritative for numbers; this page only restates them and adds no experiments. Every run mentioned has a sanitized record in the repository; raw logs stay in the server's external runtime directory.
- Upkeep: append one entry to the hand-off log at the bottom after each stage; when a conclusion or plan changes, update the matching section. Keep the English and Chinese versions in sync.

## 0. How to read this file

| Time you have | Read |
| --- | --- |
| 10 minutes | Section 1 (one-page summary), section 7 (current conclusions and plan), section 9 (next steps) |
| 1 hour | Add section 2 (plain-language task and model), section 6 (each experiment in detail), section 8 (rules) |
| About to run experiments | Section 5 (code map), section 9, section 11 (how to run), section 12 (glossary), section 13 (FAQ) |

## 1. One-page summary

**What the project is.** A course project intended to grow into a CVPR submission. The research question: make a robot in a photo-realistic indoor simulation follow one natural-language instruction (for example "go through the living room, up the stairs, and stop at the second door") to the destination and stop on its own. The base is the open-source StreamVLN video language model, which we keep **frozen** (no training, no prompt changes) and instrument with diagnostics and training-free improvements around it.

**What has been achieved (chronologically).**

1. 2026-09-16: Fully reproduced the official StreamVLN baseline on a 2 × RTX 4090 server: all 1,839 R2R-CE val_unseen episodes, SR 56.28%, SPL 0.5005, almost identical to the authors' 56.4 / 50.2, zero technical errors, independent re-scoring passed.
2. 2026-09-17: Classified all 804 failed episodes. 83% of failures never reached the goal neighbourhood; 17% reached it but stopped wrongly; the theoretical ceiling for fixing the latter is only +7.6 percentage points.
3. 2026-09-18: Course proposal submitted (frozen VLM controller + V-JEPA 2.1 visual memory + instruction checklist + STOP gate).
4. 2026-10-10: Literature survey distilled five candidate gaps (G1–G5); decided to start with G1, the cheapest and most decisive.
5. 2026-10-10 to 10-14: G1, the "memory counterfactual diagnostic", finished five full-set interventions (1,839 episodes each). Core finding: StreamVLN does read the content and order of its memory frames; but the −43.7 pp collapse when memory is removed entirely comes mostly from "the missing format makes the model unable to stop", not from the information value of memory; re-selecting its own frames with the reference path gains nothing, so "training-free frame re-selection" (G2) is a no-go.
6. 2026-10-15: Another member integrated a second benchmark, LangMap (HM3D scenes, fine-grained goals, 0.25 m success radius), into the project framework and passed public-scene acceptance on an H200 on the HPC.

**Where we are.** G1 still has three format/order controls to run (`black`, `shuffle` seed 1, `reverse`); it merges into `main` only after they finish. The paper narrative is settled as "mechanism + training-free fix": STOP is the most fragile downstream of memory, and the next step is G3/B2 (a STOP verifier on the frozen policy).

**Branches.** `main` (baseline, failure analysis, memory survey, ADR 0002, LangMap integration and this memory file; stable) and `online-debug` (G1, unfinished, the only unmerged work branch); `LangMap-Integration` was merged into `main` via PR #4 on 2026-10-25.

## 2. What the project does, in plain language

### 2.1 The task: vision-and-language navigation in continuous environments (VLN-CE)

An "episode" is one navigation task:

1. The robot is placed at a given start point and heading inside a real scanned house (a Matterport3D scene).
2. It receives one English instruction, e.g. "Walk past the couch, go up the stairs and stop at the second door on the left."
3. At every step it sees one 640 × 480 first-person RGB image (79° horizontal field of view, camera 1.25 m high) and picks one of four actions: **forward 0.25 m, turn left 15°, turn right 15°, STOP**.
4. The action produces a new view, and the loop continues until the robot outputs STOP or is cut off at **500 steps**.

**Success** is judged mechanically: at the moment it executes STOP, the **geodesic distance** (shortest walkable path, not straight-line) to the goal must be **strictly less than 3 metres**. Reaching 3 m without stopping, or stopping at 3.01 m, both count as failure.

Common metrics:

| Metric | Meaning | Our baseline |
| --- | --- | --- |
| SR (success rate) | Share of successful episodes | 56.28% |
| SPL | Success weighted by shortest path ÷ actual path; detours are penalised | 0.5005 |
| OSR / Oracle SR | Share of episodes that were within 3 m at **any** moment, regardless of stopping | 63.89% |
| Limit-hit rate | Share of episodes that ran the full 500 steps without ever emitting STOP | 4.46% |
| SR among stoppers | Success rate among episodes that did emit STOP | 58.9% |
| Forced-stop SR | Score limit-hit episodes at their final position as if forced to STOP, then compute SR | 56.4% |

The last three are reporting conventions this project added during G1; almost nobody in the literature reports them.

### 2.2 Benchmark data: R2R-CE `val_unseen`

- Data version `R2R_VLNCE_v1-3`, split `val_unseen`: **1,839 episodes** across **11** Matterport3D (MP3D) houses not seen during training.
- MP3D scene files require official authorisation (obtained; the 11 scenes and their original navmeshes are verified). Scenes, weights and raw logs never enter Git.
- Episode counts per scene are very uneven (18 to 300), so scene-clustered confidence intervals are wide. This is an inherent statistical limit.
- Important constraint: `val_unseen` has been inspected episode by episode, so it can no longer serve as an untouched final test set for tuning. Method development must use the train split or an independent development set.

### 2.3 The model: how StreamVLN works

StreamVLN (InternRobotics, upstream commit `e48f6ff`, checkpoint v1-3) is a video language model of about **8 billion parameters**: a SigLIP vision encoder plus a Qwen2-7B language model (built from LLaVA-Video-7B). The `qwen_1_5` in the weight name is misleading; it is **not** a 1.5B model.

Its inference loop (key to understanding G1; verified line by line in the source):

```mermaid
flowchart LR
    subgraph S1[Session 1: steps 0–31]
        I1[instruction + current view] --> M1[model] --> A1[up to 4 actions per chunk]
    end
    subgraph S2[Session 2: steps 32–63]
        MEM2["8 memory frames<br/>(uniformly sampled from steps 0–31)<br/>+ sentence: These are your historical observations"] --> M2[model]
        I2[instruction + current view] --> M2 --> A2[actions]
    end
    subgraph S3[Session 3: steps 64–95 …]
        MEM3["8 memory frames<br/>(uniformly sampled from steps 0–63)"] --> M3[model]
    end
    A1 --> S2 --> S3
```

- Each generation outputs 1 to 4 actions (an "action chunk").
- **The KV cache is reset every 32 actions**, starting a new "session".
- The first generation of a new session receives **8 memory frames**: sampled from all earlier views with a fixed stride (`session start ÷ 8`), each compressed to 196 tokens, RGB only (depth, pose and intrinsics are passed in but the pinned `encode_rgbd` never uses them).
- Steps 0–31 have **no memory at all**, so memory enters only at steps 32, 64, 96, …. Any intervention that changes only memory must therefore reproduce the baseline's first 32 actions exactly; a mismatch would be replay noise. We use this as a built-in determinism check in every experiment.
- In the training code a non-initial session window **always** carries the 8 frames and the sentence; "a non-initial window without memory" never occurs in training. This is the root cause behind the collapse of the `none` mode.

### 2.4 How the research goal evolved

- **Course proposal (2026-09-18)**: "Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification": frozen VLM controller + frozen V-JEPA 2.1 visual memory + instruction checklist + STOP gate.
- **After the survey (10-10)**: zero-shot Qwen2.5-VL-7B as controller reaches only about SR 23 on R2R-CE, far from 56, so the plan became: StreamVLN as controller, Qwen2.5-VL-7B as a sidecar "judge" called only at STOP.
- **After G1 (10-14)**: the paper is "mechanism + transferable training-free fix + replication on a second checkpoint", not a leaderboard entry (SOTA is at 65–66 SR; we build on a 56.3 baseline). The three claims we can support are in section 7.

## 3. People, machines and how we collaborate

| Role | Who / what | Notes |
| --- | --- | --- |
| Project lead | Xin (GitHub `RealWayTrueX`) | All baseline, failure-analysis and G1 commits; communicates in Chinese |
| LangMap integration | Boyce Yi (GitHub `Yiozolm`, committer on `LangMap-Integration`, PR #4) | Ran acceptance on the HPC; implementation and write-up by a Codex agent |
| Early engineering agent | Called "engineering collaboration agent" in the docs | Did the 2026-09-16 modularisation |
| Server agent | Follows section 7 of `doc/overview/*.html` | Runs G1 full sets and publishes analyses |
| This time | Claude (project thread "Project background and shared memory") | Wrote this file |

| Machine | Spec | Use |
| --- | --- | --- |
| Deployment server | Ubuntu 24.04, 2 × RTX 4090 (24 GB), 62 GiB RAM, CUDA 11.8, NVIDIA driver 535 | All formal StreamVLN evaluation and G1; Python 3.9 / Torch 2.1.2+cu118 / Transformers 4.45.1 / FlashAttention 2.6.3 / Habitat 0.2.4 |
| Madar HPC | Slurm, H200 | LangMap acceptance (Habitat 0.1.7 / Python 3.8 native worker) |
| Any GPU-less machine | Python 3.9+ | Unit tests, 2D Grid diagnostics, offline analysis scripts |

**File organisation on the server.** Outside the code repository there is an "external runtime directory" (environment variable `VLN_RUNTIME_ROOT`, set by the git-ignored `.local/paths.env`) holding the upstream StreamVLN source, Conda environments, weights, MP3D scenes and `outputs/<run-id>/` run products. Each run's `summary.json`, `episodes.jsonl` and `launcher.log` live there. The repository keeps sanitized summaries only.

**Claude project binding.** The Claude project "vlm" is bound to this repository and the shared folder `VLM_Robot`. The shared folder is a working copy of `online-debug@c312f83` plus a few **uncommitted** items: `doc/overview/2026-10-14_project_overview.html` (latest overview), `doc/overview/2026-10-14_shuffle_s0_paired.{json,md}` (shuffle seed 0 paired analysis), the local-only `doc/internal/`, and the server deployment prompt `StreamVLN_Ubuntu_Dual4090_Agent_Prompt.md` (never tracked, per `.gitignore`).

## 4. Timeline

| Date | Event | Evidence |
| --- | --- | --- |
| 2026-09-15 | Server deployment prompt written: get the official StreamVLN checkpoint + Habitat + R2R-CE running on dual 4090s, in the order environment → CUDA check → headless rendering → model load → 1 episode → 20 → 200 → full | Deployment prompt in the shared folder (not tracked) |
| 2026-09-16 | Modular framework `src/vln_robot` created; ADR 0001 fixes component and publication boundaries; MP3D access granted, 11 scenes verified; one / 20 / 200 / full 1,839-episode runs completed in turn; 8 demo videos published | [Baseline record](experiments/2026-09-16_r2r_baseline.md), [ADR 0001](decisions/0001-components-and-publication.md) |
| 2026-09-17 | All 804 failures classified; 7 failures + 1 success reviewed frame by frame; comparison of mainstream methods and versions; bilingual interactive atlas | [Failure analysis](experiments/2026-09-17_failure_analysis.md), [Case review](experiments/2026-09-17_failure_case_review.md), [Baseline context](experiments/2026-09-17_baseline_context.md) |
| 2026-09-18 | Course proposal submitted | `doc/papers/memory_retrieval/README.md` (online-debug) |
| 2026-10-10 | Literature survey and five gaps; G1 code (`--memory-mode`, paired analysis, CPU replay harness) pushed to `online-debug` | `doc/papers/memory_retrieval/2026-10-10_survey_and_gaps.zh-CN.md` |
| 2026-10-11 | Server: single-episode smoke; 20-episode uniform / none / oracle / foreign; 6 side-by-side videos | `doc/demos/2026-10-11_g1_memory_probe_20/` (online-debug) |
| 2026-10-12 | Full `none`, `oracle`, `foreign` done; STOP collapse discovered; protocol amendment (4 format-preserving controls, STOP endpoints, rules R1–R6); first overview page | "Amendment 2026-10-12" in the [G1 record](https://github.com/RealWayTrueX/VLM-Navigation/blob/online-debug/doc/experiments/2026-10-10_g1_memory_probe.md) |
| 2026-10-13 | Full `current` done (resumed by a GPU-idle guard script) | Same |
| 2026-10-14 | Full `shuffle` seed 0 done (06:40–12:54 UTC, 6.2 h); overview page rewritten | Shared folder `doc/overview/2026-10-14_*` (uncommitted) |
| 2026-10-15 | LangMap reader, native backend, public-scene GPU acceptance; cross-branch CI history-scan fix | [LangMap acceptance record](experiments/2026-10-15_langmap_public_acceptance.md) |
| 2026-10-22 | Repository bound to the Claude project; this memory file written (PR #1) | This page |
| 2026-10-22 | The thread "Deep research on memory optimization" verified the ten memory papers Xin listed and wrote a memory-optimization literature survey (17 gaps, 8 dual-4090 candidates, a LoRA plan for the HPC stage), merged into `main` (PR #2, merge commit `2050eab`); for the decision on relaxing the "prompt template unchanged" rule see the 2026-10-25 row | `doc/research/memory_survey.zh-CN.md`, `doc/research/notes/` |
| 2026-10-25 | Xin relaxed the "prompt template unchanged" rule, recorded as ADR 0002: prompt-text interventions run as a separately reported arm family while the fixed-prompt arms (memory slots, external gates) keep the paper's claim; the survey's section 7.2 schedule moves text arm 1 (ReInsVLN reminder-only replication) to weeks 1–2 | [ADR 0002](decisions/0002-prompt-template-relaxed.md) (PR #3), [survey section 6.2](research/memory_survey.zh-CN.md) |
| 2026-10-25 | Three PRs merged into `main` the same day: PR #3 (ADR 0002 and survey updates, `67e6c4b`), PR #4 (all of `LangMap-Integration`, `44d6257`) and PR #1 (this memory file and the video allow-list, `5af700e`); `online-debug` is now the only unmerged work branch | [ADR 0002](decisions/0002-prompt-template-relaxed.md), [LangMap acceptance record](experiments/2026-10-15_langmap_public_acceptance.md), this file |

## 5. Code map

### 5.1 Directories and responsibilities

```text
src/vln_robot/                 Generic navigation framework (no GPU, Habitat or model needed)
  contracts.py                 Three interfaces: Dataset.load() → Episode; Backend.reset/step/metrics/close; Policy.reset/act/close
  registry.py                  Load components by name or "module:Class"
  runner.py                    Wires the three together: per-episode loop, events.jsonl / episodes.jsonl / summary.json, refuses to overwrite output dirs
  cli.py                       python -m vln_robot {list-components, validate, run}
  provenance.py                Config fingerprint, source hashes, asset identity
  datasets/json_dataset.py     Project-defined JSON tasks
  datasets/r2r.py              R2R-CE annotation reader
  backends/grid.py             Pure-Python 2D grid environment (diagnostic; one cell forward, 90° turns)
  backends/habitat.py          Habitat 3D adapter (navmesh rebuild forbidden)
  policies/scripted.py         Fixed action sequences (diagnostic; no language understanding)
  policies/streamvln.py        Calls the StreamVLN model
integrations/streamvln/        The "pinned baseline entry": formal R2R numbers come only from here
  upstream.lock.json           Upstream StreamVLN commit, weight revision, hashes
  patches/streamvln.patch      Patch to the upstream evaluator (v2 adds --memory-mode)
  scripts/run_eval.sh          The actual evaluation launcher (multi-GPU, resume, fingerprint)
  scripts/eval_support.py      Seeds, manifests, records, summaries
  scripts/memory_probe.py      G1 frame-selection logic (standard library only, unit-tested)
  scripts/prepare_data.py / prepare_weights.py / check_env.py / check_model.py
  tests/memory_probe_harness.py  CPU replay harness that validates the patched evaluator without a GPU
scripts/                       Tools
  run_legacy.sh                Staged formal evaluation: --stage one|20|200|full
  bootstrap_legacy.py          Fetch upstream, apply patch, --upgrade-patch
  run_benchmark_pipeline.py    Supervisor: 200 → full hand-off, time estimate, resume
  analyze_r2r_failures.py      804-failure classification (CPU, distances recomputed on the original navmesh)
  analyze_memory_probe.py      G1 paired analysis (bootstrap, McNemar, transition matrices, STOP endpoints)
  render_memory_probe_html.py  Render analysis JSON as bilingual HTML
  compose_probe_videos.py      Side-by-side videos with a memory thumbnail strip
  audit_r2r_trace.py           Independent CPU re-scoring of SR/SPL/OSR and video integrity
  build_research_dashboard.py  Builds doc/dashboard/index.html
  check_publication.py         Publication check (paths, tokens, large files, video allow-list)
  prepare_mp3d.py / check_mp3d_scene.py / prepare_public_scene.py
configs/examples/              Portable configs (grid, Habitat public scene, LangMap example)
tests/                         unittest (CI runs on Python 3.9 and 3.12)
doc/                           All team documents, bilingual
```

The LangMap integration (on `main` since PR #4) adds `integrations/langmap/`, `src/vln_robot/backends/langmap_habitat.py` + `_langmap_worker.py`, `src/vln_robot/datasets/langmap.py`, `scripts/check_langmap.py`, and others.

### 5.2 Two entry points and why they are separate

```mermaid
flowchart TD
    A[config JSON] --> R[generic runner<br/>src/vln_robot]
    D[dataset: json / r2r / langmap] --> R
    R --> B[backend: grid / habitat / langmap_habitat]
    B -->|observation| R
    R -->|instruction + observation| P[policy: scripted / streamvln]
    P -->|action| R
    R --> O["output dir<br/>benchmark: false (always)"]
    L[scripts/run_legacy.sh] --> E[upstream StreamVLN evaluator + patch]
    E --> F["formal R2R numbers<br/>SR / SPL / OSR + independent audit"]
```

- The **generic runner** exists so that environments, datasets and models can be swapped later; all its results are labelled `benchmark: false` because per-episode equivalence with the formal protocol has not been shown (different seed rule, no goal scoring).
- The **pinned baseline entry** (legacy) reuses the upstream evaluator, guaranteeing the authors' protocol. Every number that can go into a paper comes from it.
- A policy receives only `Task` (episode ID + instruction) and `Observation`; it **never** sees goal positions or reference paths. ADR 0001 fixed this boundary to prevent accidental cheating.

### 5.3 Run fingerprints

Every run records the config fingerprint, the SHA256 of `eval_support.py` and `memory_probe.py`, the patched-source hash, `memory_mode` and `memory_seed`. Any code change alters the fingerprint, so **a running experiment cannot be `--resume`d after a pull**. Practical rule: pull and run `python scripts/bootstrap_legacy.py --upgrade-patch` only between runs; to resume an old run, check out the commit it started on.

## 6. Completed experiments, one by one

### 6.1 Formal baseline (2026-09-16)

**What was pinned.**

| Item | Pinned value |
| --- | --- |
| Model | StreamVLN source `e48f6ff`; checkpoint `mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`, revision `f1f76c6`; vision encoder `google/siglip-so400m-patch14-384` |
| Data | `R2R_VLNCE_v1-3 / val_unseen`, 1,839 episodes, 11 scenes; annotation SHA256 recorded |
| Observation and actions | 640 × 480, HFOV 79°, camera 1.25 m; forward 0.25 m, turn 15°, 500-step limit |
| Context | `num_frames=32`, `num_history=8`, `num_future_steps=4` |
| Randomness | Manifest seed 20260915; per-episode seeds derived deterministically from the base seed and episode key |
| Engineering fix | The v1_3 weight package lacks tokenizer files; 6 small files were taken from the earlier official revision `1a96b9d`; weights untouched |

**Staged results.** Subsets are scene-balanced, fixed in advance, and nested 1 ⊂ 20 ⊂ 200 ⊂ full. Subsets are engineering checks, not unbiased estimates of the full set.

| Stage | Coverage | SR | SPL | Notes |
| --- | --- | ---: | ---: | --- |
| Single episode (ep 1460, scene 2azQ1b91cZZ) | 1/1 | 100% | 0.6715 | 56 steps, 14 model calls, final distance 2.26 m |
| 20 episodes `r2r_smoke20_20260916` | 20/20 | 35% | 0.2806 | With video; the 8 demo videos come from here |
| 200 episodes | 200/200 | 50.5% | 0.4433 | 45.7 min on two GPUs |
| **Full** `r2r_baseline_20260916_full` | **1,839/1,839** | **56.28%** | **0.5005** | OSR 63.89%; mean final distance 4.86 m; 6 h 32 min on two GPUs; 0 technical errors |

**Versus the authors.** The README reports SR 56.4 / SPL 50.2; we are 0.12 / 0.15 pp lower. Close, but not a bit-exact replication (CUDA 11.8 + FlashAttention 2.6.3, the tokenizer fix, and local seed rules differ).

**Trustworthiness.** All 1,839 episodes were re-scored on the CPU with the original navmesh: 9,195 metric comparisons, all with zero error; the 200-episode subset produced identical actions, trajectories and metrics on one GPU with video and on two GPUs without.

**Resources.** Mean 86 steps per episode (median 60, P90 113), 24.9 s; model generation 5.5 s per episode on average; Torch peak about 17.6 GiB allocated / 22.3 GiB reserved (single-process figures). Each GPU loads its own copy of the model.

**Per scene.** Large spread: `TbHJrupSAjP` 72.4% (264 episodes) versus `pLe4wQe7qrG` 22.2% (only 18 episodes).

**Demo videos.** 8 clips (1 success, 6 stop-outside-region, 1 step-limit), all from the 20-episode stage, deliberately chosen; their success fraction is not representative. Paths, byte counts and SHA-256 are hard-coded in `check_publication.py`.

### 6.2 Classifying the 804 failures (2026-09-17)

**Five mutually exclusive outcomes** (success = STOP at < 3 m):

| Outcome | Count | Share of failures | Plain words |
| --- | ---: | ---: | --- |
| `stop_after_entering` | 136 | 16.9% | Was inside 3 m at some point, then stopped outside |
| `limit_after_entering` | 4 | 0.5% | Entered, never stopped, hit 500 steps |
| `stop_never_entered_near` | 48 | 6.0% | Got as close as 3–4 m, then stopped |
| `stop_never_entered_far` | 538 | 66.9% | Stopped at ≥ 4 m; mostly wrong direction or room |
| `limit_never_entered` | 78 | 9.7% | Never got close, hit 500 steps |

- The first two add up to **140 "got near" episodes**: with hindsight, stopping where it had been inside the circle would raise SR from 56.28% to at most 63.89% (**+7.61 pp**). That is the hard ceiling for any STOP-verification approach.
- The last three add up to **664 "never got near" episodes** (82.6%): the bulk of failures, which STOP verification cannot help.
- Two episodes (530, 1604) stayed inside the circle until step 500 without stopping.

**Overlapping behaviour flags** (804 failures vs 1,035 successes):

| Observation | Failures | Successes | Reading |
| --- | ---: | ---: | --- |
| At least one "forward with < 2.5 cm displacement" | 150 | 36 | Looks like a collision or being stuck; collisions are not logged directly |
| ≥ 8 consecutive low-displacement forwards | 99 | 8 | Includes all 82 limit-hit failures |
| Left and later returned to an earlier position | 146 | 94 | Could be lost, could be a correct backtrack |
| Entered then left the goal circle | 138 | 9 | |
| ≥ 50 steps after the closest point with final distance worse by ≥ 2 m | 169 | 0 | "Late regression", consistent with memory/progress loss |
| Failures hitting no flag at all | 341 | — | Wrong room, wrong object instance, skipped "go upstairs": rules cannot catch these |

**8 frame-by-frame case reviews** (videos in `doc/demos/2026-09-16/`): 433 made 326 forward attempts with zero displacement after step 19 (stuck); 495 got to 3.0107 m, one centimetre short; 211 was inside at steps 43–52, then output "forward, forward, STOP" and walked out; 730 was told to go to the kitchen and went upstairs into a gym; 1121 was told to climb several flights and never gained height; 47 really reached a mirror, but the goal was 12 m away; 1590 drifted away from the first step; 1460 is the success control. These are observations and hypotheses, not confirmed internal causes.

### 6.3 Literature survey and five candidate gaps (2026-10-10)

Four lineages in one sentence each: (1) video-LLM history memory went from "store everything" to "uniformly sample 8 frames" to "score frames by instruction"; (2) the video-understanding community's keyframe-selection recipes are portable, but "top-k by relevance alone loses to uniform sampling"; (3) stopping and goal verification: the OSR–SR gap sits stably at 7–12 points, verifiers recover only a third to a half of it, and an absolute "have I arrived?" judgment can wreck SR (C2Nav 31 → 21); (4) JEPA / world models have only been used for planning and write-gating, never for VLN-CE memory retrieval or stop verification.

Five gaps and their status after G1:

| Gap | Plain words | After G1 |
| --- | --- | --- |
| G1 memory counterfactual diagnostic | No training; swap the memory-slot content at inference and see whether the frozen model uses memory | **Essentially done**; the analytical core of the paper |
| G2 training-free memory re-selection | Replace uniform sampling with instruction/progress-aware selection at inference | **No-go**: even selecting frames with the reference path (cheating) gains nothing |
| G3 STOP verification on the frozen policy | When the policy says STOP, let another VLM judge verify comparatively | **Strengthened**; next main line |
| G4 condition-keyed retrieval + verification | Query past frames by "unresolved instruction clauses" for the judge | Holds, but the story shifts from "memory augmentation" to "external evidence verifier" |
| G5 offline view re-identification benchmark | V-JEPA 2.1 vs DINOv2 vs SigLIP at recognising "I have been here" | Unchanged, low priority, workshop level |

A separate memory-optimization literature survey was added on 2026-10-22 (PR #2, `doc/research/memory_survey.zh-CN.md`, raw notes in `doc/research/notes/`): it verified the ten memory papers Xin listed, proposes 17 gaps and 8 candidate plans ranked by dual-4090 feasibility, and identifies ReInsVLN (arXiv 2610.26545) as the only published training-free wrapper of a frozen StreamVLN on the full val_unseen split (through prompt changes; its own control gives +2.34 pp with a CI that includes zero). The decision it leaves to Xin: whether to relax this project's "prompt template unchanged" rule (survey section 6.2).

### 6.4 G1: memory counterfactual diagnostic (2026-10-10 onward)

**Question.** When the frozen StreamVLN decides, does it read the **content** of its 8 memory frames at all? If so, is there headroom in choosing them differently?

**Method.** Change only `run_eval.sh --memory-mode`, i.e. what fills the 8 memory slots at the start of each 32-step session; manifest, seeds, prompt, action parsing, 500-step limit and scoring stay untouched. Every mode runs the full 1,839 episodes and is compared episode by episode with the baseline.

| Mode | Memory-slot content | Analogy | Question answered |
| --- | --- | --- | --- |
| `uniform` | Upstream rule (8 uniformly sampled frames) | A normal travel diary | Baseline |
| `none` | No frames, and the sentence "These are your historical observations" removed | The diary torn out, and even the hint that you have one | Total effect of memory (content + format); upper bound only |
| `foreign` ◇ | 8 views rendered along another episode's route in the same scene (goal ≥ 3 m away) | Someone else's diary from the same building | Is it the memory **content** that matters, or just the presence of those tokens? |
| `oracle` ◇ | Still its own frames, but picked with the reference path to best match the route | Someone who knows the answer picks the most useful diary pages | Upper bound for better frame selection (G2) |
| `current` | 8 copies of the session-start frame | Every diary page is the same photo of "now" | Format preserved, zero history, in-distribution null control |
| `shuffle` | Its own 8 frames in a seeded random order | Diary pages shuffled | Does temporal order matter? |
| `reverse` | Its own 8 frames in reverse | Diary read backwards | Order direction (to run) |
| `black` | 8 black images | Diary pages blacked out | Format preserved, pixels out of distribution (to run) |
| `recent` | The 8 frames just before the session | Only the latest pages | Optional recency control (not run on the full set) |

◇ modes use a reference path (its own or another episode's) and are **diagnostic interventions only, never navigation methods**.

**Built-in determinism check.** Memory enters at step 32, so the first 32 actions of every mode must match the baseline. All 5 full-set interventions show 0 mismatches (including 35 episodes never exposed to memory) and 0 technical errors, i.e. zero GPU replay noise.

**Lesson from the 20-episode stage (10-11).** uniform 35%, none 15%, oracle 50%, foreign 35%. With n = 20 the interval is about ±20 pp, and the full set later reversed the direction of both "signals" (oracle −0.92, foreign −11.85 on the full set). **Conclusion: 20-episode runs are for pipeline checks and videos only and never enter a verdict.** The 6 side-by-side videos (left uniform, middle none, right foreign, with a memory thumbnail strip) are in `doc/demos/2026-10-11_g1_memory_probe_20/`.

**Full-set results (1,839 episodes, paired, two 95% CIs with 2,000 resamples each, exact McNemar):**

| Mode | SR % | SPL ×100 | OSR % | ΔSR pp [episode CI] | Flips +/− | McNemar p | Limit-hit % | SR among stoppers % | Forced-stop SR % |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| uniform (baseline) | 56.28 | 50.05 | 63.89 | — | — | — | 4.5 | 58.9 | 56.4 |
| oracle ◇ | 55.36 | 49.15 | 64.38 | −0.92 [−2.39, +0.65] | +105 / −122 | 0.29 | 5.2 | 58.4 | 55.6 |
| shuffle (seed 0) | 52.31 | 47.02 | 61.01 | −3.97 [−5.82, −2.17] | +114 / −187 | 3.1e−5 | 4.4 | 54.7 | 52.5 |
| foreign ◇ | 44.43 | 40.01 | 52.53 | −11.85 [−13.92, −9.84] | +93 / −311 | 1.5e−28 | 3.7 | 46.1 | 44.5 |
| current | 39.53 | 30.19 | 72.16 | −16.75 [−19.20, −14.30] | +130 / −438 | 5.7e−40 | 18.6 | 48.6 | 41.4 |
| none | 12.56 | 6.93 | 76.73 | −43.72 [−46.22, −41.11] | +66 / −870 | 8.3e−180 | 74.8 | 49.8 | 26.1 |

STOP endpoints (co-primary):

| Metric | uniform | oracle | shuffle s0 | foreign | current | none |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ran 500 steps, never STOP | 82 | 96 | 80 | 68 | 342 | 1,375 |
| Episodes that emitted STOP | 1,757 | 1,743 | 1,759 | 1,771 | 1,497 | 464 |
| Stopped after entering (among stoppers) | 136 | 160 | 155 | 140 | 416 | 161 |
| Median steps | 60 | 60 | 57 | 50 | 96 | 500 |
| Median final distance among stoppers (m) | 1.99 | 2.06 | 2.49 | 3.55 | 3.15 | 3.06 |
| Reached goal but never stopped | 2 | 4 | 3 | 1 | 34 | 249 |
| Wall s/episode · model calls/episode | 24.9 · 21.8 | 25.9 · 23.0 | 23.7 · 21.2 | 22.1 · 19.3 | 51.8 · 47.5 | 119.8 · 106.0 |

Divergence: episodes with completely unchanged action sequences: oracle 465 (25.8%), shuffle 209, foreign 125, current 89, none 9; under `none`, 1,200 of 1,795 episodes diverge exactly at action 32, the moment memory first enters.

**How to read these numbers (the ladder).** SR forms a clean ladder: uniform 56.28 ≈ oracle 55.36 > shuffle 52.31 > foreign 44.43 > current 39.53 > none 12.56.

1. **Memory content is used.** Eight frames from another route in the same scene (`foreign`) cost 11.85 pp while stopping stays normal (limit-hit 3.7% vs 4.5%; forced-stop Δ −11.91 almost equals Habitat Δ −11.85). The whole loss is in "where to go", not "when to stop".
2. **Temporal order matters too.** Shuffling costs 3.97 pp with an unchanged limit-hit rate.
3. **Re-selecting its own frames has no headroom.** Reference-path selection (`oracle`) gives −0.92 [−2.39, +0.65], p = 0.29. Caveat: the oracle frames overlap the uniform ones in 5.39 of 8 slots on average and 25.8% of episodes have identical actions; `oracle_distinct` (forced to differ from uniform) is not implemented yet.
4. **Most of the `none` collapse is a format effect.** Keeping the sentence and the 8 slots but filling them with the session-start frame (`current`, zero history) brings the limit-hit rate from 74.8% to 18.6% and SR back to 39.53%. Roughly 27 of the 43.72 pp come from "the memory block format is missing". The cause is in the training data: non-initial sessions always carry the memory block, so the model treats "there is a memory block" as the signal "the episode has been going for a while"; without it, it thinks it has just started and does not stop.
5. **`current` sits 4.9 pp below `foreign`.** Eight identical copies of the current frame read as "no progress": stops-after-entering rise from 136 to 416. The model also needs the memory frames to look like a travelled path.
6. **The rise of OSR under `none` (63.89 → 76.73) is mechanical**: an agent wandering for 500 steps passes within 3 m more often. It does not mean better route following.

Descriptive decomposition (interventions are not nested; not additive): none → current 26.97 pp ≈ format; current → foreign 4.90 pp ≈ "frames look like history"; foreign → uniform 11.85 pp ≈ own content; uniform → shuffle 3.97 pp ≈ temporal order; uniform → oracle ≈ 0 ≈ re-selection headroom.

**Pre-registered rules (R1–R6, written on 10-12 before the full oracle/foreign results) and verdicts:**

| Rule | Requirement | Verdict |
| --- | --- | --- |
| R1 format effect | If format-preserving null controls (current/black) bring the limit-hit rate back to baseline levels, the `none` loss is attributed to the missing format | **Partly holds**: current 18.6% (none 74.8%, baseline 4.5%); `none` is an upper bound only; black pending |
| R2 content effect | SR(uniform) − SR(foreign) and SR(oracle) − SR(uniform); equivalence requires the CI within ±2 pp | **Content is used**: foreign's CI is far outside; oracle has no gain but its lower bound −2.39 just leaves the margin, so strict equivalence cannot be claimed |
| R3 STOP metrics attached | Effects that change only "when to stop" count as stopping effects | Done: foreign is a navigation effect; none/current are mixed |
| R4 subset replication | Content conclusions must replicate on `memory_critical_failures` (386 baseline failures flagged revisit / entered-then-left / late regression) | **Cannot be evaluated**: the subset's baseline SR is 0 by construction, so any perturbation can only raise it (all five modes +9 to +19 pp); a mirror subset of baseline successes with the same flags is needed |
| R5 G2 go/no-go | oracle − uniform below the margin → too little headroom for training-free re-selection | **No-go**: G2 and RSI branch B1 recorded as expected nulls |
| R6 dual scoring | Each mode reports Habitat and forced-stop scoring | Done |

**Cost.** A mode that stops normally takes about 6.2–6.5 h on two GPUs; a mode with mass timeouts (`none`, 119.8 s per episode) about 30 h.

### 6.5 Evaluating RSI (self-improvement) branches (2026-10-12)

The user wanted a small RSI (Recursive/Reflective Self-Improvement) branch that does not change the original plan. Conclusions:

- **B1 preferred (Frame-Voyager-style "policy-scored memory-slot selector")**: score candidate 8-frame sets by the frozen policy's own action likelihood, train a small selector on the train split, freeze it, and evaluate once via `--memory-mode selector`. Its go/no-go precondition was full-set oracle − uniform exceeding the equivalence margin. **It is −0.92 with upper bound +0.65: no learnable headroom, so B1 is recorded as an expected null and will not be implemented.**
- **B2 fallback (train-split self-labelled comparative STOP gate)**: use the privileged rule in StreamVLN's own DAgger script ("if the model STOPs with final distance ≥ 3.0 m, the expert takes over") to label STOPs on the train split; a frozen Qwen2.5-VL-7B judge on GPU 1, triggered only when the policy emits STOP, judging comparatively (current frame vs memory frames, swapped order, abstain on disagreement). **Merges with G3 and is the next main line.** The 416 wrong stops under `current` form a ready-made stress-test set.
- **P2 optional (within-episode memory-mode self-consistency STOP gate)**: when the policy emits STOP, rerun that boundary once with another in-distribution memory (recent or shuffle) and accept only if both STOP. No oracle, no cross-episode state.
- **Explicitly not doing**: accumulating memory/rules across episodes on val_unseen (11 scenes, about 167 episodes each; after a few episodes "unseen" is no longer unseen); test-time LoRA; sidecar VLM self-judged success driving updates.

### 6.6 LangMap integration (2026-10-15, `LangMap-Integration` branch; merged into `main` via PR #4 on 2026-10-25)

**What LangMap is.** A fine-grained language navigation benchmark (official release `bo-miao/LangMap`, code commit `3f2cd6e`, data revision `b6683a3` pinned) on 36 HM3D-Sem validation scenes, with goals at four levels: object 1,460, room 2,289, region 2,687, instance 2,878; 9,420 tasks minus 106 official exclusions = **9,314 single-goal tasks**, plus 720 multi-goal sequences (counted, not loaded). It gives the proposal a second benchmark for fine-grained goal evaluation.

| Protocol item | LangMap (difference from R2R-CE) |
| --- | --- |
| Success | Geodesic distance from the final position to the nearest goal viewpoint **< 0.25 m** (R2R-CE: 3 m) |
| Termination | Scored at the final position whether STOP, early termination or step limit |
| Actions | Forward 0.25 m, turn **30°** (R2R-CE: 15°), 500-step limit |
| Camera | 640 × 480 RGB, HFOV **120°**, 1.25 m high |
| Navmesh | Rebuilt in memory with Stretch-robot parameters (radius 0.17 m, height 1.41 m) |
| Runtime | Official Habitat 0.1.7 / Python 3.8; cannot share a process with StreamVLN's Habitat 0.2.4 |

**Who did it.** All four commits are dated 2026-10-15, committed by Boyce Yi and executed on the HPC; the worklogs state that code and documents were implemented by a Codex agent. The branch is based on `main@80227d8` and does not touch the G1 code on `online-debug`.

**What each commit did.**

| Commit | Contents |
| --- | --- |
| `7a698a1` reader and offline preflight | `integrations/langmap/upstream.lock.json` pins the official code commit `3f2cd6e`, data revision `b6683a3`, and SHA256 of 8 source files and all 36 annotation files. The new reader `dataset=langmap` (standard library only) builds instructions by the official rules: "Find the X", "Find the X in the Y", region descriptions, unique instance descriptions; honours the 106 officially excluded task IDs (`_langmap_exclusions.py`); `description=concise|detailed` is explicit (upstream infers it from the number of levels); goal coordinates stay in `Episode.reference`, the policy gets only ID and instruction; the 720 multi-goal sequences are counted, never flattened. `verify_loader_parity.py` checks the official `task.py` hash, extracts only its dataset class and runs it with stand-in record classes: instructions, scenes, start poses, goals, goal IDs and levels of all 9,314 tasks match under both description modes. `check_langmap.py` validates annotations without a GPU or scenes, lists missing HM3D files and emits a fingerprint, never a navigation score. Plus 9 synthetic tests, workstream, worklog, THIRD_PARTY note and upstream licence (code MIT, annotations CC BY-NC 4.0). |
| `4ab4633` native backend on the shared runner | New backend `langmap_habitat`: the Python 3.9+ core launches a persistent Python 3.8 subprocess (`_langmap_worker.py`, Habitat-Sim 0.1.7) and exchanges reset, action, termination and metric requests over line-delimited JSON; the worker rebuilds the navmesh in memory with Stretch parameters, keeps the original start pose, moves 0.25 m / turns 30°, STOP counts as a step without motion; scoring is by final position (geodesic distance to the nearest goal viewpoint < 0.25 m), taking the minimum over per-goal `MultiGoalShortestPath` queries as Habitat-Lab 0.1.7 does, with the grouped query kept as an audit column; SPL uses the recomputed initial distance and the measured 3D path, never the annotation's `min_dist`; glb/navmesh SHA256 recorded; observations expose only an RGB PNG path. Also: `prepare_langmap_example.py` (downloads the three archives of the official public example scene `00861-GLAQ4DNUx5U`, pinned by SHA256 and size, extracting only the needed files), the four-task action and six-task distance configs, `audit_langmap_distances.py`, a Slurm template (1 GPU, 8 CPUs, 32 GB, 15 min), CPU tests with a synthetic worker (errors/timeouts, STOP and truncation, observation privacy, scoring boundaries, download verification), and RUNTIME docs. |
| `22c1fe2` CI fix | Adds the 6 reviewed G1 videos from `online-debug` to the `check_publication.py` allow-list with a regression test; without it the history scan fails on any branch based on `main`. PR #1 of this memory file ports exactly this fix. |
| `eddfd3d` acceptance record LM-I1 | H200 results on the public scene: four-task action diagnostic (each task left, forward, right, forward, STOP) in 14.0 s and six-task immediate-STOP distance audit in 15.7 s, both with 0 technical errors and 100% coverage; the four tasks have success/SPL 0 by design with measured paths of 0.44–0.50 m; for the six tasks the per-goal and grouped distances are identical but all 0.14 to 10.36 m smaller than the annotation's stored values, cause unknown. Updates research_status; machine-readable JSON attached. |

**How it helps the research, concretely.**

- The proposal is "fine-grained language navigation + goal verification". R2R-CE has a 3 m success radius and room-level route instructions, so it cannot measure "stopping precisely at the right object"; LangMap has object / room / region / instance levels and a 0.25 m radius, exactly the benchmark where a STOP verifier (G3/B2) and the instruction checklist can show value.
- It plugs into the same Dataset / Backend / Policy interfaces, so the same policy or judge code can later be evaluated on both benchmarks unchanged; it also proves the project CLI runs real scenes end to end on the HPC (observation → action → STOP → scoring), adding a second compute path.
- It is as strict as the StreamVLN baseline (pinned versions, hashes, item-by-item parity with the official loader, publication checks), so future results are directly citable; it also caught two traps that would silently corrupt metrics: upstream `NavigationGoal.radius=1.0` is not the success threshold, and the annotation's stored distances disagree with recomputed ones and must not serve as the SPL denominator.
- It records PlaNaVid, added in the official 2026-10 release (Qwen planner + visual memory + Uni-NaVid low-level policy), as a competitor that later memory comparisons must include.

**Not done, and what to watch.**

- No model result of any kind; equivalence of formal scoring with the official `run.py` evaluation path unconfirmed; the stored-distance discrepancy must be resolved first; semantic sensor not accepted; multi-goal sequences not implemented.
- The frozen StreamVLN cannot be dropped in: it was trained with 15° turns, 79° HFOV and an RGB-D sensor dictionary; LangMap uses 30° turns, 120° HFOV and exposes only `rgb_path`. The RUNTIME docs state that the existing StreamVLN policy needs its own adaptation. "Which controller runs LangMap" (adapt StreamVLN's action/camera scale, or the proposal's Qwen controller) is the next design decision.
- Fix separate development and comparison lists over the 36 validation scenes before tuning any method; the public example scene counts as development/acceptance data.

## 7. Current conclusions and plan

**The problem statement changed.** It used to be "memory frames are not used". After G1 it is: most of StreamVLN's dependence on the memory block is dependence on the block being present, expressed through the STOP decision; at the same time it does read content and order, but re-selecting its own frames has no headroom. This merges "memory retrieval" (G2/G4) and "stop verification" (G3) into one mechanism: "the memory block acts as an episode-phase cue, and the phase cue gates STOP".

**Three claims the paper can support.**

1. A frozen video-LLM navigator reads memory content and order but is insensitive to re-selection of its own frames.
2. Deletion ablations misreport a format effect as memory value; in-distribution null controls such as `current` should become standard.
3. STOP is the most fragile downstream of memory, which gives an external STOP verifier a mechanistic motivation.

Figure 1 = ladder + CI; Figure 2 = outcome categories / dual scoring. A second-checkpoint replication is required (candidates: other public StreamVLN weights, or InternVLA-N1, which fits in 24 GB).

**The CVPR bar.** Comparable papers (NavForesee, DecoVLN, AwareVLN, JanusVLN, NavFoM, NaVILA) all use R2R-CE + RxR-CE, 15–22 baseline rows, 3–5 ablation tables, almost never report seeds/variance, and never STOP or episode-length metrics. SOTA is 65–66 SR. A paper built on a 56.3 baseline can only be "mechanism + transferable training-free fix", which is exactly our unique evidence (nobody has run inference-time memory counterfactuals on a frozen video-LLM navigator and reported limit-hit rates).

**With HPC**, the most valuable experiment is the causal loop: retrain StreamVLN with memory dropout or a progress token and rerun `none` to see whether STOP still collapses (anchors: a full StreamVLN run is about 1,500 A100 GPU-hours; DecoVLN about 600 GPU-hours). With only two 4090s, no fine-tuning is attempted.

## 8. Rules and decisions

### 8.1 Design decisions (ADR 0001, 2026-09-16)

1. The repository holds only source, example configs, small diagnostic examples, tools, tests and reviewed documents.
2. Experiments compose through the Dataset / Backend / Policy interfaces; the runner imports no specific simulator or model library.
3. Policies receive only Task and Observation; answers stay on the evaluation side.
4. The pinned StreamVLN baseline entry is kept; new interfaces are labelled non-benchmark diagnostics first.
5. Machine paths come from ignored configuration; runtime assets live outside the repository.
6. Root-level default exclusion, commit/push hooks, CI and member review together maintain the publication boundary.

### 8.2 Reporting conventions (hard rules after G1)

- `oracle` / `foreign` are always labelled diagnostic interventions, never methods.
- The `none` ΔSR must never be described as "the value of memory information"; it is an upper bound only.
- Any SR change must be accompanied by limit-hit rate, SR among stoppers and forced-stop SR; effects that change only "when to stop" are stopping effects.
- Oracle conclusions carry the caveat "overlaps uniform in 5.39/8 slots".
- 20-episode results never enter a verdict.
- Literature figures carry arXiv IDs; authors' reported values, our diagnostics and our formal baseline are stated separately.

### 8.3 Experimental protocol

- Fix manifest, seeds and configuration before running; use a fresh output directory each time (the runner refuses to overwrite).
- Experiments are `diagnostic`, `baseline` or `comparison`; deviations from the formal protocol are flagged `modified_config`.
- Technical errors, missing records and navigation failures are counted separately; a missing metric is written "not measured", never 0.
- Method development uses the train split or an independent development set; val_unseen is evaluated once.
- Any code change alters the run fingerprint; pull code only between runs.
- From 2026-10-25 (ADR 0002): interventions that change the StreamVLN prompt text are allowed, but as a separate arm family that is never mixed into the `--memory-mode` ladder; each text arm declares the injected text and decision-call indices (versioned in the repository), uses a fixed-seed re-run of the same 20-episode subset as its determinism check (determinism only), and reports the same post-G1 endpoints as the fixed-prompt arms (timeout rate, SR among stoppers, forced-stop SR, wrong stops after entering 3 m, first-divergence step, paired ΔSR interval and exact McNemar). Fixed-prompt arms keep the paired protocol and the first-32-action identity check and continue to carry the paper's claim. Making text injection the main method needs a new ADR.

### 8.4 Publication boundary

- The root is ignored by default; only allow-listed partitions are tracked (`src/ scripts/ tests/ configs/ examples/ integrations/ doc/ .github/ .githooks/` and a few root files). Hence **a root-level `CLAUDE.md` cannot enter Git**, and this memory file lives under `doc/`.
- Never commit weights, scenes, outputs, raw logs, videos (except the allow-list), credentials, absolute machine paths, private e-mail addresses or server addresses.
- Run `python scripts/check_publication.py --staged` before pushing; run `bash scripts/install_hooks.sh` after each clone.
- A new video needs review and its exact path, byte count and SHA-256 added to `check_publication.py`.
- Documents are bilingual and kept in sync in values, evidence references and limitations.
- No project licence chosen yet; MP3D-derived material is bound by its terms of use (non-commercial academic research only).

### 8.5 Branch policy

Branch state as of 2026-10-25:

| Branch | Latest commit | Contents | Status |
| --- | --- | --- | --- |
| `main` | `5af700e` (10-25) | Framework, formal R2R baseline, 804-failure analysis, bilingual atlas; memory-optimization literature survey in `doc/research/` (PR #2); ADR 0002 (PR #3); LangMap integration (PR #4); this memory file (PR #1) | Stable |
| `online-debug` | `c312f83` (10-14) | Code, reports and demo videos of the G1 memory counterfactual diagnostic; `black`, `shuffle` seed 1 and `reverse` not run yet | In progress, unmerged |
| `LangMap-Integration` | `eddfd3d` (10-15) | LangMap reader, native Habitat 0.1.7 worker, H200 public-scene acceptance LM-I1, CI video allow-list fix | Merged into `main` via PR #4 on 10-25 |
| `claude/project-thread-xlgb2b` | `0f319a6` (10-25) | This file (project memory and hand-off manual) plus the ported video allow-list fix | Merged into `main` via PR #1 on 10-25; later updates go through new PRs |

- `main` takes only finished, reviewed work; `online-debug` is not merged until all 8 G1 modes are done.
- `LangMap-Integration` is merged; further LangMap work branches off `main`. The video allow-list for the CI history scan is on `main`, so new branches based on `main` no longer need to port it.
- PRs follow the three sections of `.github/PULL_REQUEST_TEMPLATE.md`: change and motivation, validation, documentation and publication scope.

## 9. Next steps (in order, ready to execute)

1. **Publish the shuffle seed 0 paired analysis.** The shared folder has `2026-10-14_shuffle_s0_paired.{json,md}` but the repository does not. On the server, rerun the analysis with five `--probe-run`s to produce `doc/analysis/g1_memory_probe_full_v2_shuffle_s0.{json,md,html}`, add the row to the experiment record (both languages), push to `online-debug`. Expected: SR 52.31 / SPL 47.02 / OSR 61.01 / limit-hit 4.35% / SR among stoppers 54.69% / forced-stop 52.47%; ΔSR −3.97 [−5.82, −2.17], flips +114 / −187. If the numbers differ, stop and report.
2. **Run the remaining three controls**, `black` → `shuffle` seed 1 → `reverse`, about 6.2 h each on two GPUs. Check `black` at about 2 h via `summary.json`; if the limit-hit rate exceeds 30%, report before continuing (it may take 30 h). After each, rerun the analysis and push.
3. **Two small analysis changes**: (a) mirror subset `memory_critical_successes` (baseline successes with the same flags) so R4 can discriminate; (b) `oracle_distinct` as the final R5 check. Touch only `analyze_memory_probe.py` / `memory_probe.py`; the change alters the fingerprint, so merge it only between runs.
4. **Close and merge G1**: all 8 modes done → combined report `g1_memory_probe_full_v3.*` → experiment record set to "complete" with the R1–R6 verdicts in "Evidence, conclusions and limits" → `check_publication.py --staged` passes → merge into `main`.
5. **Start G3 / B2**: write the G3 experiment record (pre-registered endpoints: false-STOP count, false-reject rate on the 1,035 baseline successes, SR/SPL dual scoring); the judge fires only on STOP events; validate offline first on the 416 wrong stops under `current`.
6. **Paper**: outline around the three claims in section 7; confirm second-checkpoint availability.
7. **LangMap**: find the source of the stored-distance discrepancy; confirm formal scoring equivalence through the project script entry; fix development/comparison lists before attaching a controller.

Server commands (from section 7 of the 10-14 overview page; first confirm no evaluation is running):

```bash
source scripts/activate.sh
O="$VLN_RUNTIME_ROOT/outputs"
python scripts/analyze_memory_probe.py \
  --baseline-run "$O/r2r_baseline_20260916_full" \
  --probe-run "$O/g1_full_none" --probe-run "$O/g1_full_oracle" --probe-run "$O/g1_full_foreign" \
  --probe-run "$O/g1_full_current" --probe-run "$O/g1_full_shuffle_s0" \
  --memory-critical-subset doc/analysis/failure_modes_2026-09-17.json \
  --output-dir "$O/g1_analysis_full_v2_shuffle_s0" \
  --public-output doc/analysis/g1_memory_probe_full_v2_shuffle_s0.json \
  --public-markdown doc/analysis/g1_memory_probe_full_v2_shuffle_s0.md
python scripts/render_memory_probe_html.py --report doc/analysis/g1_memory_probe_full_v2_shuffle_s0.json \
  --output doc/analysis/g1_memory_probe_full_v2_shuffle_s0.html

# Full sets, in tmux, in order
bash scripts/run_legacy.sh --stage full --run-id g1_full_black      --gpus 0,1 --memory-mode black --foreground
bash scripts/run_legacy.sh --stage full --run-id g1_full_shuffle_s1 --gpus 0,1 --memory-mode shuffle --memory-seed 1 --foreground
bash scripts/run_legacy.sh --stage full --run-id g1_full_reverse    --gpus 0,1 --memory-mode reverse --foreground
```

## 10. Risks and unconfirmed items

- **Single checkpoint, single seed.** Every conclusion comes from StreamVLN v1-3 alone; shuffle ran only seed 0. The paper needs a second-checkpoint replication.
- **The oracle upper bound is not very "upper".** 5.39/8 slots overlap uniform, 25.8% of episodes keep identical actions; until `oracle_distinct` exists, the R5 no-go is "under the current oracle definition".
- **The R4 subset has no discriminative power**; the mirror subset is not implemented.
- **The ladder decomposition is descriptive**; interventions are not nested.
- **Only 11 scenes**, so scene-clustered CIs are wide (foreign: [−15.32, −7.09]).
- **The training sentence has a colon, the evaluation sentence does not** ("These are your historical observations: <memory>." vs without): this is the official protocol and the baseline was measured under it; the cheap 100-episode `uniform_colon` check has not been run.
- **STOP-logit probe** (next-token distribution at session boundaries) needs an extra forward pass; not implemented.
- **LangMap stored-distance discrepancy** unexplained; formal scoring equivalence not established.
- **Unconfirmed literature items**: HarnessVLN figures from a secondary summary; AwareVLN abstract only; some venues not confirmed on conference pages.
- **Training resources**: no published work fine-tunes a VLN-CE video-LLM with LoRA/QLoRA on two 4090s; training memory and benefit are unmeasured.

## 11. How to run

**Locally (no GPU, no data):**

```bash
PYTHONPATH=src python -m vln_robot list-components
PYTHONPATH=src python -m vln_robot validate --config configs/examples/grid_routes.json
PYTHONPATH=src python -m vln_robot run --config configs/examples/grid_routes.json --output-dir .local/runs/grid_routes
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/check_publication.py --staged
```

**Server (existing deployment):**

```bash
cp configs/paths.env.example .local/paths.env   # first time; edit before activating
source scripts/activate.sh
python scripts/bootstrap_legacy.py --check-only
bash scripts/run_legacy.sh --stage one --run-id <id> --gpus 1 --save-video
bash scripts/run_legacy.sh --stage full --run-id <id> --gpus 0,1 [--memory-mode <mode>] [--memory-seed N] --foreground
# drop --foreground for background mode; progress in $VLN_RUNTIME_ROOT/outputs/<id>/summary.json or launcher.log; after an interruption add --resume with the same arguments
python integrations/streamvln/tests/memory_probe_harness.py --upstream "$VLN_STREAMVLN_ROOT"   # validate the patch without a GPU
```

**HPC (LangMap):** see [integrations/langmap/RUNTIME.md](../integrations/langmap/RUNTIME.md); essentially `PYTHONPATH=src python -m vln_robot validate --config configs/examples/langmap_public_scripted.json` then `sbatch integrations/langmap/slurm/public_scripted.slurm`.

## 12. Glossary

| Term | Meaning |
| --- | --- |
| VLN-CE | Vision-and-Language Navigation in Continuous Environments (not a discrete node graph) |
| R2R-CE | Continuous-environment version of the Room-to-Room instruction dataset; v1-3 is the current annotation version |
| val_unseen | Validation split with scenes not seen during training |
| MP3D / HM3D | Matterport3D / Habitat-Matterport 3D, two libraries of real scanned indoor scenes; R2R-CE uses MP3D, LangMap uses HM3D |
| Habitat | Facebook's embodied simulator; Habitat-Sim renders and simulates, Habitat-Lab defines tasks and evaluation |
| navmesh | Navigation mesh defining walkable space; geodesic distances follow it; this project forbids rebuilding it automatically |
| Geodesic distance | Shortest walkable path length |
| Episode | One navigation task |
| KV cache | Cached attention keys/values during Transformer inference; StreamVLN clears it every 32 steps |
| Session | The 32 steps between two KV-cache resets |
| Memory slots | The positions of the 8 history frames fed at the first generation of a new session |
| Memory sentence | "These are your historical observations", added to the prompt with the memory frames at evaluation |
| Action chunk | The 1–4 actions produced by one generation |
| Counterfactual / intervention | Change one input factor at inference without training and watch the output |
| Deletion counterfactual | Removing an input entirely (e.g. `none`), which easily creates out-of-distribution input |
| In-distribution null control | Keep the format but remove the information (e.g. `current`); the input form was seen in training |
| Paired comparison | The same episode's outcome under two conditions, compared as a pair |
| Bootstrap CI | Confidence interval from resampling; "episode" treats episodes as units, "scene-cluster" treats the 11 scenes as units |
| McNemar test | Significance test for paired binary outcomes (success/failure), checking whether flips +/− are symmetric |
| Flips +/− | Episodes baseline-fail → intervention-success / baseline-success → intervention-fail |
| pp | Percentage point |
| Equivalence margin | The pre-registered ±2 pp; "equivalent" only if the CI lies entirely inside it |
| Run fingerprint | Combination of config, source hashes, mode, etc., used to decide whether two runs are comparable or resumable |
| Legacy / pinned baseline entry | The formal evaluation path reusing the upstream evaluator |
| Generic runner | The composable framework in `src/vln_robot`; results always `benchmark: false` |
| DAgger | Dataset-aggregation training where an expert corrects the policy's own trajectories; StreamVLN ships a script with an "expert takes over at ≥ 3 m" rule |
| G1–G5 | The five candidate research gaps from the 2026-10-10 survey |
| B1 / B2 / P2 | The three candidate RSI branch forms |
| ADR | Architecture Decision Record |

## 13. FAQ

**Q: `none` lost 43.7 pp; why can't we say "memory is worth 43.7 pp"?**
Because `none` removes both information and format, and "a non-initial session without a memory block" never occurs in training; the model treats it as "the episode has just started" and 74.8% of episodes never stop. `current`, which keeps the format and removes only the information, brings the limit-hit rate back to 18.6%, so most of the loss is a format effect.

**Q: If even oracle gains nothing, is memory useless?**
No. `foreign` swaps the content and loses 11.85 pp; `shuffle` scrambles the order and loses 3.97 pp, so both content and order are used. The oracle result says only that "another way of choosing among its own frames" has no headroom, which is the conclusion about G2.

**Q: Why can't the 20-episode results be used?**
With n = 20 the SR interval is about ±20 pp. After the full set, both the oracle and foreign "signals" reversed direction.

**Q: Why can't oracle and foreign be methods?**
They use the reference path (the answer key) to select or render frames, which is unavailable at deployment.

**Q: Why not merge into main before G1 finishes?**
Team rule: merge only when the experiment record is "complete", the R1–R6 verdicts are written in, and the publication check passes.

**Q: Why are all generic-runner results `benchmark: false`?**
Its seed rule differs from the formal evaluation and it has no goal scoring; per-episode protocol equivalence has not been established. Formal numbers come only from `run_legacy.sh`.

**Q: Can we keep tuning methods on val_unseen?**
No. It has been analysed episode by episode and would become a development set. Use the train split or an independent development set.

**Q: Why can't an old run resume after pulling new code on the server?**
The fingerprint changed. Check out the old commit before `--resume`, or wait for the run to finish before pulling.

**Q: Why isn't CLAUDE.md at the repository root?**
`.gitignore` excludes every root-level file not on the allow-list.

## 14. File index

| Looking for | Where |
| --- | --- |
| Team documentation entry | [doc/README.md](README.md) |
| Architecture and interfaces | [architecture.md](architecture.md), `src/vln_robot/contracts.py` |
| Research status table | [research_status.md](research_status.md) |
| Formal baseline record | [experiments/2026-09-16_r2r_baseline.md](experiments/2026-09-16_r2r_baseline.md) |
| 804-failure analysis / case review / method comparison | `experiments/2026-09-17_*.md`; data in `analysis/*_2026-09-17.json` |
| Interactive atlas (download and open locally) | [dashboard/index.html](dashboard/index.html) |
| 8 baseline demo videos | [demos/2026-09-16/](demos/2026-09-16/README.md) |
| G1 experiment record (protocol, amendment, result tables) | `experiments/2026-10-10_g1_memory_probe.md` (online-debug) |
| G1 published analyses | `analysis/g1_memory_probe_{20,full_none,full_v2,full_v2_current}.{json,md,html}` (online-debug) |
| G1 side-by-side videos | `demos/2026-10-11_g1_memory_probe_20/` (online-debug) |
| Survey, G1 review and RSI proposals, raw notes | `papers/memory_retrieval/` (online-debug) |
| Memory-optimization literature survey (PR #2, 10-22) | [research/README.md](research/README.md), `research/memory_survey.zh-CN.md`, notes in `research/notes/` |
| Latest overview page (10-14) | Shared folder `doc/overview/2026-10-14_project_overview.html` (uncommitted); the 10-12 version is on online-debug |
| StreamVLN integration guide | [integrations/streamvln/README.md](../integrations/streamvln/README.md) |
| Everything LangMap | [integrations/langmap/README.md](../integrations/langmap/README.md), `doc/workstreams/langmap_integration/`, [LangMap acceptance record](experiments/2026-10-15_langmap_public_acceptance.md) (all on `main` since PR #4) |
| Collaboration and publication boundary | [collaboration.md](collaboration.md), [CONTRIBUTING.md](../CONTRIBUTING.md), [SECURITY.md](../SECURITY.md) |
| Design decisions | [decisions/0001-components-and-publication.md](decisions/0001-components-and-publication.md), [decisions/0002-prompt-template-relaxed.md](decisions/0002-prompt-template-relaxed.md) (ADR 0002, relaxed prompt rule, PR #3) |

## 15. Collaboration environment notes

- The Claude project "vlm" is bound to this repository and the shared folder `VLM_Robot`; Xin communicates in Chinese, so reply in Chinese.
- As of 2026-10-22 the project's data connectors (BigQuery, Hex, Atlassian, Amplitude, Definite) all fail to connect; the project does not depend on them.
- So far the project chat had only established: user Xin, bound repository VLM-Navigation, shared folder VLM_Robot, failing data connectors. All research content comes from the repository and the shared folder.

## Hand-off log

- 2026-10-22 · Claude (project thread "Project background and shared memory") · branch `claude/project-thread-xlgb2b` · Read all three branches (`main` / `online-debug` / `LangMap-Integration`) and the shared folder (including the uncommitted 10-14 overview and shuffle s0 analysis), wrote this file and opened PR #1. No experiments were run. Next steps in section 9.
- 2026-10-22 · Claude (same thread) · At Xin's request, expanded section 6.6 into a commit-by-commit account, the concrete research benefits and the controller-mismatch caveat. CI on PR #1 is green after porting the video allow-list from `22c1fe2`.
- 2026-10-22 · Claude (project thread "Deep research on memory optimization") · branch `claude/project-thread-e4qhkx` · Verified the ten memory papers Xin listed along six parallel research lines with citation chasing (six are misdescribed or half-misdescribed: DecoVLN's "correction" is training-time corrective finetuning, MemoryVLN's real title/mechanism/venue do not match, ESceme has no CVPR 2023 record, etc.); found that ReInsVLN (arXiv 2610.26545) is the only published training-free wrapper of frozen StreamVLN on the full val_unseen split (via prompt changes; its own control gives +2.34 pp with a CI that includes zero). Wrote `doc/research/memory_survey.zh-CN.md` (17 gaps, 8 ranked dual-4090 candidates, a three-arm LoRA plan for the HPC stage) plus `doc/research/notes/`, synced them to the shared folder and opened a PR. No experiments were run. Decision pending from Xin: whether to relax the "prompt template unchanged" rule (survey section 6.2). PR #2 was merged into `main` on 2026-10-22 (merge commit 2050eab).
- 2026-10-25 · Claude (project thread "Deep research on memory optimization") · branch `claude/project-thread-e4qhkx` · Xin relaxed the "prompt template unchanged" rule ("放开该约束"). Wrote ADR 0002 (bilingual), updated survey sections 1, 6, 6.2, 7.1 and 7.2 (text arm 1 moved to the policy-GPU idle slot of weeks 1–2), opened PR #3 and synced the shared folder. Working design follows the survey's option B; option C would need a new ADR. No experiments were run.
- 2026-10-25 · Claude (project thread "Project background and shared memory") · branch `claude/project-thread-xlgb2b` · At the survey thread's request, recorded ADR 0002 in the section 4 timeline, the section 8.3 protocol, the section 14 file index and this log. The ADR 0002 links point at PR #3 for now; once PR #3 is merged into `main` they can become the relative link `decisions/0002-prompt-template-relaxed.md`. No experiments were run.
- 2026-10-25 · Claude (project thread "Project background and shared memory") · PR #1 was merged into `main` by Xin (`5af700e`); PR #3 (ADR 0002) and PR #4 (LangMap-Integration) were merged the same day. This update switches the ADR 0002 and LangMap links to relative links, updates the branch state in sections 1 and 8.5 and adds a timeline row; shared-folder copies synced. No experiments were run. Next steps remain those of section 9.
