# Final System on RxR-CE: Side-by-Side Videos

[English](README.md) | [简体中文](README.zh-CN.md)

Six side-by-side recordings of RxR-CE val-unseen episodes with English (en-US) instructions. RxR-CE is the second benchmark of the project: no module or training choice was made on it. Each column is titled. Left: the baseline, the released StreamVLN (run RX-B). Middle: the final system of the course report, the navigator fine-tuned on R2R-CE in three DAgger rounds with LoRA (RX-N). Right: the final system with the three modules, a probe stop gate, collision recovery and a mirror ensemble (RX-F). In each column the text gives the instruction, the step and the action; the image on the left is the agent's camera view and the one on the right a top-down map with the reference route (green) and the agent's route (blue); the strip below shows the eight memory frames given to the model at its latest decision. A translucent red border marks a step in which the agent collided (Habitat's collision indicator).

## Videos

| # | Group | Scene | Episode | Baseline | Final system | With modules | Video |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 1 | Baseline fails, final system succeeds | `oLBMNvg9in8` | 484 | fail · 27 steps · 3.57 m | success · 52 steps · 0.35 m | success · 52 steps · 0.35 m | [Play / download](01_oLBMNvg9in8_ep484_baseline_vs_finetuned_vs_modules.mp4) |
| 2 | Baseline fails, final system succeeds | `TbHJrupSAjP` | 487 | fail · 91 steps · 12.45 m | success · 124 steps · 1.20 m | fail, step limit · 500 steps · 8.88 m | [Play / download](02_TbHJrupSAjP_ep487_baseline_vs_finetuned_vs_modules.mp4) |
| 3 | Baseline fails, final system succeeds | `2azQ1b91cZZ` | 1809 | fail · 103 steps · 4.04 m | success · 238 steps · 0.42 m | success · 115 steps · 0.43 m | [Play / download](03_2azQ1b91cZZ_ep1809_baseline_vs_finetuned_vs_modules.mp4) |
| 4 | Final system fails, modules succeed | `QUCTc6BB5sX` | 187 | fail · 81 steps · 7.54 m | fail · 120 steps · 10.25 m | success · 140 steps · 1.40 m | [Play / download](04_QUCTc6BB5sX_ep187_baseline_vs_finetuned_vs_modules.mp4) |
| 5 | Baseline succeeds, final system fails | `Z6MFQCViBuw` | 28 | success · 112 steps · 0.82 m | fail · 138 steps · 10.76 m | fail · 99 steps · 10.60 m | [Play / download](05_Z6MFQCViBuw_ep28_baseline_vs_finetuned_vs_modules.mp4) |
| 6 | All three fail | `TbHJrupSAjP` | 72 | fail, step limit · 500 steps · 5.32 m | fail, step limit · 500 steps · 9.12 m | fail, step limit · 500 steps · 6.37 m | [Play / download](06_TbHJrupSAjP_ep72_baseline_vs_finetuned_vs_modules.mp4) |

Outcomes are those of the main runs: success within 3 m of the goal, steps taken (at most 500), and the final distance to the goal.

## How the episodes were chosen

By the rule fixed on 2026-11-10, before any RxR result (see the [RxR record](../../experiments/2026-11-09_rxr_transfer.md)), applied to the paired outcomes of the main runs on the 1,190 valid en-US episodes: three episodes that the baseline fails and the final system solves (214 such episodes), one that the final system fails and the modules solve (145), one that the baseline solves and the final system fails (183), and one that all three fail (192). Within a group, the episode whose actions first differ earliest between the two systems compared, ties broken by episode id; every chosen pair already differs at the first action, so the choice fell to the smallest episode ids among the pairs that do. Episode 484 lies in house oLBMNvg9in8, whose 99 unreachable episodes were excluded; its own goal is reachable. Episodes 487 and 28 also show failures of the modules (step limit, and a stop far from the goal), and episode 28 a failure of the final system; they are kept on purpose.

The six are illustrations, not a sample. On RxR-CE the two opposite groups are almost the same size (214 against 183 en-US episodes), and the measured differences are small: over the 3,570 valid English episodes, SR is 57.31% for the baseline, 58.66% for the final system (+1.34 points, 95% CI [−0.50, +3.25], no clear difference) and 59.80% with the modules (+1.15 points over the final system, CI [−0.42, +2.66]; +2.49 over the baseline, CI [+0.67, +4.43]).

## How the videos were made

The six episodes were run again with `--save-video` for each system (`rxdemo_b`, `rxdemo_n`, `rxdemo_f`) on an H200 GPU, from the checkout and runtime of the RxR runs (patch v16) and with the main runs' settings (seed 20260915, three processes per GPU, the RxR config with the 500-step limit; for RX-F layer-28 hidden states and the probe fitted on R2R val-seen for the stop gate). In all 18 runs, the actions, the outcome, the step count and the final distance equal those of the main run, so the videos show the main runs' episodes. `scripts/compose_probe_videos.py` scaled the three recordings to one height (540 px), added the column titles and set them side by side; a shorter recording holds its last frame until the longest ends. Playback is 6 frames per second, one action per frame, not real time; an episode that reaches the step limit lasts about 83 seconds.

## Evidence and limits

- Every video was decoded in full with FFmpeg, and its first, middle and last frames were reviewed in a contact sheet.
- The files were copied unchanged after review; their sizes and SHA-256 values are in [manifest.json](manifest.json) and in `scripts/check_publication.py`.
- RxR instructions are long; the text above each column is small and best read in full-screen playback.
- Maps, routes, text, the red collision border and the memory strip are displays for viewing; the navigator receives only its camera view and the instruction.

These recordings are derived from Matterport3D scenes and remain subject to the [Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf). They are provided for non-commercial academic research; the scene data, navigation meshes, model weights, and source datasets are not included. The instructions shown come from the RxR dataset (Ku et al., 2020) and remain subject to its terms.
