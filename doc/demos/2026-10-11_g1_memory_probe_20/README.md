# G1 Memory-Probe Comparison Videos (20-Episode Stage)

[English](README.md) | [简体中文](README.zh-CN.md)

Six side-by-side recordings from the completed 20-episode G1 diagnostic stage. The left column is the frozen upstream `uniform` memory rule, the middle column is `none`, and the right column is `foreign`. The strip below each frame shows the eight memory views actually supplied to the model at each 32-step session boundary. It is display-only and never enters the model.

The collection comes from `g1_20_uniform`, `g1_20_none`, and `g1_20_foreign`. All four 20-episode runs completed 20/20 episodes with no technical-error attempts. The paired 20-episode result was preliminary and underpowered: `none` changed SR from 35% to 15%, `oracle` from 35% to 50%, and `foreign` remained 35%; all episode-bootstrap SR intervals included zero. The full 1,839-episode runs are required before a G1 conclusion or method decision.

## Videos

| Rank | Scene | Episode | Source frame counts (`uniform`, `none`, `foreign`) | Video |
| ---: | --- | ---: | --- | --- |
| 1 | `2azQ1b91cZZ` | 495 | 46, 501, 59 | [Play / download](01_2azQ1b91cZZ_ep495_uniform_vs_none_vs_foreign.mp4) |
| 2 | `QUCTc6BB5sX` | 1421 | 103, 501, 38 | [Play / download](02_QUCTc6BB5sX_ep1421_uniform_vs_none_vs_foreign.mp4) |
| 3 | `oLBMNvg9in8` | 1736 | 56, 501, 54 | [Play / download](03_oLBMNvg9in8_ep1736_uniform_vs_none_vs_foreign.mp4) |
| 4 | `x8F5xyUWy9e` | 555 | 35, 501, 36 | [Play / download](04_x8F5xyUWy9e_ep555_uniform_vs_none_vs_foreign.mp4) |
| 5 | `zsNo4HB9uLZ` | 367 | 47, 161, 39 | [Play / download](05_zsNo4HB9uLZ_ep367_uniform_vs_none_vs_foreign.mp4) |
| 6 | `zsNo4HB9uLZ` | 53 | 84, 501, 36 | [Play / download](06_zsNo4HB9uLZ_ep53_uniform_vs_none_vs_foreign.mp4) |

The ranking prioritizes success flips, outcome-category changes, and earliest divergence after memory entered. Shorter recordings hold their final frame until the longest column ends. Playback is 6 fps and is not real inference speed.

## Evidence And Limits

- Every source and composed video passed full-file FFmpeg decoding; the reviewed contact sheet included the first, middle, and last frame of every video.
- The file bytes were copied unchanged after review. Sizes and SHA-256 values are recorded in [manifest.json](manifest.json).
- `foreign` and `oracle` use reference-path information and are diagnostic interventions, not deployable navigation methods.
- The maps, goal markers, outcome overlays, and memory strips are post-hoc displays. The policy receives only its recorded model input.
- The 20-episode set is a fixed engineering subset and must not be used as an unbiased performance estimate.

See the [bilingual HTML report](../../analysis/g1_memory_probe_20.html), [public analysis JSON](../../analysis/g1_memory_probe_20.json), and [frozen G1 protocol](../../experiments/2026-10-10_g1_memory_probe.md).

These recordings are derived from Matterport3D scenes and remain subject to the [Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf). They are provided for non-commercial academic research; the scene data, navigation meshes, model weights, and source datasets are not included.
