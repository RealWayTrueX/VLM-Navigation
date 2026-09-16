# R2R Navigation Research Videos (2026-09-16)

English | [简体中文](README.zh-CN.md)

These 8 recordings show StreamVLN running R2R-CE navigation in Habitat across 7 Matterport3D scenes, including successful and failed episodes. Open the files from the table below; if your browser does not offer a preview, download the MP4 files for playback.

## Source and interpretation

The recordings come from the fixed 20-episode `R2R_VLNCE_v1-3 / val_unseen` test `r2r_smoke20_20260916`. That 20-episode run achieved SR of 35% and SPL of 0.2805687782. The 8 recordings were selected by outcome type, observed failure behavior, and scene diversity: 1 success, 6 stops outside the success region, and 1 episode reaching the step limit. This is a deliberately selected set of cases; the collection's success proportion does not represent model performance.

The subsequent complete 1,839-episode evaluation achieved **SR of 56.2806%** and **SPL of 0.5004651**. See the [baseline report](../../experiments/2026-09-16_r2r_baseline.md) for the complete results, protocol, and limitations. The recordings remain labeled as artifacts of the 20-episode test; the corresponding episodes' actions, trajectories, and metrics were verified to match the subsequent full run.

The published files preserve the original MP4 bytes: no frames were edited and the policy was not rerun. See [manifest.json](manifest.json) for each file's SHA-256, size, seed, action summary, metrics, and frame count. The files total 61,650,484 bytes, use H.264 encoding, and have a height of 480 pixels; width varies with the map. **6 fps is the playback rate, not the model's inference speed.** Each recording includes the initial frame, so its frame count is the action-step count plus 1.

The rendered robot view is on the left; a map for post hoc analysis is on the right; the task instruction and action information appear at the top. The map, goal markers, and post hoc evaluation information are not policy inputs.

## Videos

| Episode | Outcome | Steps / frames | Final geodesic distance (m) | Video |
| --- | --- | ---: | ---: | --- |
| 433 | Step limit reached | 500 / 501 | 16.592594 | [Play / download](01_episode_433_QUCTc6BB5sX_step_limit.mp4) |
| 495 | Stop outside success region | 45 / 46 | 3.615244 | [Play / download](02_episode_495_2azQ1b91cZZ_stop_outside_success_region.mp4) |
| 1460 | Success | 56 / 57 | 2.260638 | [Play / download](03_episode_1460_2azQ1b91cZZ_success.mp4) |
| 211 | Stop outside success region | 55 / 56 | 3.265757 | [Play / download](04_episode_211_EU6Fwq7SyZv_stop_outside_success_region.mp4) |
| 730 | Stop outside success region | 66 / 67 | 22.086956 | [Play / download](05_episode_730_8194nk5LbLH_stop_outside_success_region.mp4) |
| 1121 | Stop outside success region | 65 / 66 | 16.370054 | [Play / download](06_episode_1121_TbHJrupSAjP_stop_outside_success_region.mp4) |
| 47 | Stop outside success region | 114 / 115 | 12.255424 | [Play / download](07_episode_47_X7HyMhZNoso_stop_outside_success_region.mp4) |
| 1590 | Stop outside success region | 36 / 37 | 17.927187 | [Play / download](08_episode_1590_Z6MFQCViBuw_stop_outside_success_region.mp4) |

## Completed checks and display limitations

- All 5 metrics for the original 20 episodes were independently recomputed on the CPU using the original navigation meshes; all errors were 0.
- Full-file decoding and frame-count checks passed for all 8 videos; the first, middle, and last frames of each video underwent two visual reviews.
- Before publication, file SHA-256 hashes were compared again, the container and video-stream metadata of every MP4 were checked, and each first frame was inspected. No private desktops, accounts, or local paths were found.

Scan textures may contain holes, some initial views face nearby walls, and two-dimensional maps may show large white areas or boundary clipping for routes across different heights. In episode 433, near-stationary forward movement is supported by the saved actions and poses; similar-looking frames alone do not justify attributing it to a stalled player. Passing the video checks means the recordings agree with the records, not that navigation succeeded.

## Sources, citations, and terms of use

These videos are for non-commercial academic research, and the scene imagery is derived from Matterport3D data. When using or resharing the imagery, retain the [Matterport3D academic Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) link and attribution. Sections 2.2 and 2.4 restrict use to non-commercial academic purposes; section 2.4(b) requires inclusion of the agreement or a link when publishing derived results, and distribution of substantial portions of the data is subject to additional agreement-acceptance and record-keeping requirements. This directory contains only these 8 research demonstrations, not scenes, navigation meshes, or model weights; access to the data itself requires the official application process.

- **Scenes: Matterport3D.** Angel Chang et al., *Matterport3D: Learning from RGB-D Data in Indoor Environments*, 3DV 2017. [Project and citation](https://niessner.github.io/Matterport/). The data and related rights remain with the original rights holders.
- **Task: R2R / VLN-CE.** Uses `R2R_VLNCE_v1-3` validation annotations. [VLN-CE data documentation](https://jacobkrantz.github.io/vlnce/data).
- **Simulation: Habitat.** [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) and [Habitat-Sim](https://github.com/facebookresearch/habitat-sim), using v0.2.4 for this run.
- **Policy: StreamVLN.** [Official project](https://github.com/InternRobotics/StreamVLN), pinned to source commit `e48f6ff7e9201d93aae003e8f64b04c00cec13bc` for this run; see the baseline report for weight sources and configuration.

See the [third-party notice](../../../THIRD_PARTY.md) for other third-party components and this project's license status. Public display of these videos does not change the license terms for the original data, models, or code.
