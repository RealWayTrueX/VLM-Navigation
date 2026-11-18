# Final System on R2R-CE: Side-by-Side Videos

[English](README.md) | [简体中文](README.zh-CN.md)

Six side-by-side recordings of R2R-CE val-unseen episodes. Each column is titled. Left: the baseline, the released StreamVLN (checkpoint v1-3; run M1). Middle: the final system of the course report, the navigator fine-tuned in three DAgger rounds with LoRA (DL5-N). Right: the final system with the three modules, a probe stop gate, collision recovery and a mirror ensemble (DL5-F). In each column the text gives the instruction, the step and the action; the image on the left is the agent's camera view and the one on the right a top-down map with the reference route (green) and the agent's route (blue); the strip below shows the eight memory frames given to the model at its latest decision. A translucent red border marks a step in which the agent collided (Habitat's collision indicator).

## Videos

| # | Group | Scene | Episode | Baseline | Final system | With modules | Video |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 1 | Baseline fails, final system succeeds | `QUCTc6BB5sX` | 97 | fail · 56 steps · 13.50 m | success · 52 steps · 0.38 m | success · 60 steps · 0.25 m | [Play / download](01_QUCTc6BB5sX_ep97_baseline_vs_finetuned_vs_modules.mp4) |
| 2 | Baseline fails, final system succeeds | `QUCTc6BB5sX` | 149 | fail, step limit · 500 steps · 7.75 m | success · 58 steps · 0.34 m | success · 458 steps · 0.38 m | [Play / download](02_QUCTc6BB5sX_ep149_baseline_vs_finetuned_vs_modules.mp4) |
| 3 | Baseline fails, final system succeeds | `2azQ1b91cZZ` | 158 | fail · 68 steps · 7.87 m | success · 41 steps · 0.41 m | success · 53 steps · 2.78 m | [Play / download](03_2azQ1b91cZZ_ep158_baseline_vs_finetuned_vs_modules.mp4) |
| 4 | Final system fails, modules succeed | `QUCTc6BB5sX` | 209 | fail, step limit · 500 steps · 11.41 m | fail · 100 steps · 4.07 m | success · 92 steps · 1.60 m | [Play / download](04_QUCTc6BB5sX_ep209_baseline_vs_finetuned_vs_modules.mp4) |
| 5 | Baseline succeeds, final system fails | `zsNo4HB9uLZ` | 14 | success · 79 steps · 0.47 m | fail · 61 steps · 9.34 m | fail · 65 steps · 9.46 m | [Play / download](05_zsNo4HB9uLZ_ep14_baseline_vs_finetuned_vs_modules.mp4) |
| 6 | All three fail | `QUCTc6BB5sX` | 51 | fail, step limit · 500 steps · 7.42 m | fail, step limit · 500 steps · 7.38 m | fail · 238 steps · 13.83 m | [Play / download](06_QUCTc6BB5sX_ep51_baseline_vs_finetuned_vs_modules.mp4) |

Outcomes are those of the main runs: success within 3 m of the goal, steps taken, and the final distance to the goal.

## How the episodes were chosen

By the rule fixed for the RxR demo videos (see the [RxR record](../../experiments/2026-11-09_rxr_transfer.md)), applied to the paired outcomes of the main runs on all 1,839 val-unseen episodes: three episodes that the baseline fails and the final system solves (348 such episodes), one that the final system fails and the modules solve (189), one that the baseline solves and the final system fails (190), and one that all three fail (344). Within a group, the episode whose actions first differ earliest between the two systems compared, ties broken by episode id; every chosen pair already differs at the first action, so the smallest episode ids were taken. Episodes 14 and 51 show failures of the final system and are kept on purpose. The six are illustrations, not a sample: the measured effect is in the course report (SR from 56.39% to 64.98% for the final system, +8.59 points, 95% CI [+5.98, +11.04]; 67.05% with the modules).

## How the videos were made

The six episodes were run again with `--save-video` for each system (`r2rdemo_b`, `r2rdemo_n`, `r2rdemo_f`) on an H200 GPU, from the checkout and runtime of the DL5 runs (patch v14) and with the main runs' settings (seed 20260915, three processes per GPU, layer-28 hidden states for DL5, the probe fitted on val-seen for the stop gate). In all 18 runs, the actions, the outcome, the step count and the final distance equal those of the main run, so the videos show the main runs' episodes. `scripts/compose_probe_videos.py` scaled the three recordings to one height (540 px), added the column titles and set them side by side; a shorter recording holds its last frame until the longest ends. Playback is 6 frames per second, one action per frame, not real time.

## Evidence and limits

- Every video was decoded in full with FFmpeg, and its first, middle and last frames were reviewed in a contact sheet.
- The files were copied unchanged after review; their sizes and SHA-256 values are in [manifest.json](manifest.json) and in `scripts/check_publication.py`.
- Maps, routes, text, the red collision border and the memory strip are displays for viewing; the navigator receives only its camera view and the instruction.

These recordings are derived from Matterport3D scenes and remain subject to the [Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf). They are provided for non-commercial academic research; the scene data, navigation meshes, model weights, and source datasets are not included.
