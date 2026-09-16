# Representative Baselines, Versions and Comparison Scope

English | [简体中文](2026-09-17_baseline_context.zh-CN.md)

Checked: 2026-09-17.

Our current contribution is **deployment, full-set reproduction and failure diagnosis of StreamVLN**. The general Dataset / Backend / Policy interfaces make future module replacement easier; they do not yet establish a new navigation algorithm that improves on the baseline. Across 1,839 R2R-CE `val_unseen` episodes, we measured **SR 56.28% and SPL 50.05%**: 1,035 successes and 804 failures.
[Our audited full R2R-CE baseline (2026-09-16)](https://github.com/RealWayTrueX/VLM-Navigation/blob/main/doc/experiments/2026-09-16_r2r_baseline.md)

## Reference methods

All rows below are **author-reported**; we have not rerun the other methods. SR and SPL are percentages: SPL 50.05% corresponds to a raw ratio of 0.5005. All rows refer to R2R-CE `val_unseen`, but their sensors, training and release versions differ. This is context for research design, not a controlled ranking.

| Method and version | Core method | Observation | SR % | SPL % | Primary source |
| --- | --- | --- | ---: | ---: | --- |
| Seq2Seq — paper, PM + DAgger + augmentation | A recurrent policy combines instruction and image features to predict the next action. | Single-view RGB + depth | 25.0 | 22.0 | [Beyond the Nav-Graph (Krantz et al., ECCV 2020)](https://arxiv.org/html/2004.02857v2) |
| CMA — official leaderboard-evaluated release | Cross-modal attention selects instruction and visual features for a recurrent action policy. | Single-view RGB + depth | 29.0 | 27.0 | [VLN-CE official repository: baseline performance](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/README.md#baseline-performance) |
| ETPNav — paper Table II | Builds an evolving graph of observed waypoints and plans across that graph. | Panoramic RGB + depth + odometry | 57.0 | 49.0 | [ETPNav (An et al., arXiv 2023 / TPAMI 2024)](https://arxiv.org/html/2304.03047v2) |
| NaVid — released checkpoint | A video-language model uses current and historical views to choose navigation commands. | Single-view RGB video | 41.9 | 36.5 | [NaVid / Uni-NaVid official evaluation repository](https://github.com/jzhzhang/NaVid-VLN-CE/blob/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4/README.md) |
| Uni-NaVid — released checkpoint | Shares one video-action model across navigation tasks and merges older visual tokens online. | Single-view RGB video | 51.8 | 47.7 | [NaVid / Uni-NaVid official evaluation repository](https://github.com/jzhzhang/NaVid-VLN-CE/blob/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4/README.md) |
| StreamVLN — v1_3 checkpoint / paper v2 | Reuses recent dialogue KV states and samples historical visual memory for streaming actions. | Single-view RGB video in the deployed non-pruning path | 56.4 | 50.2 | [StreamVLN pinned official README](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md) |
| DualVLN — paper, ICLR 2026 representative | Separates semantic planning from fast motion: a VLM predicts pixel goals and a smaller diffusion policy predicts trajectories. | First-person RGB for the reported VLN-CE policy | 64.3 | 58.5 | [DualVLN: Ground Slow, Move Fast (arXiv 2025; ICLR 2026)](https://arxiv.org/html/2512.08186v1) |

## Why does the same method have different scores?

| Method | Historical paper SR / SPL % | Version used above SR / SPL % |
| --- | ---: | ---: |
| CMA | 32.0 / 30.0 | 29.0 / 27.0 |
| NaVid | 37.4 / 35.9 | 41.9 / 36.5 |
| Uni-NaVid | 47.0 / 42.7 | 51.8 / 47.7 |
| StreamVLN | 56.9 / 51.9 (arXiv v1) | 56.4 / 50.2 (v1_3 / arXiv v2) |

The CMA authors document evaluation drift across hardware / Habitat builds and recommend the leaderboard-evaluated values. This CMA is the original single-view RGBD model, not the later panoramic waypoint adaptation. [VLN-CE official repository: baseline performance](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/README.md#baseline-performance)

The official NaVid release uses R2R/RxR training splits and the Uni-NaVid training strategy. Its newer checkpoint result must not be relabeled as the RSS 2024 paper result. Uni-NaVid also has separate release and paper numbers. [NaVid / Uni-NaVid official evaluation repository](https://github.com/jzhzhang/NaVid-VLN-CE/blob/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4/README.md)

Keep StreamVLN v1 (56.9 / 51.9), the updated README (56.4 / 50.2), and paper v2 dated 2026-07-09 explicitly versioned. Our pinned v1_3 checkpoint corresponds to the latter reference. Our differences are **−0.1194 percentage points SR and −0.1535 percentage points SPL**: close to the reference, not bit-identical reproduction. [StreamVLN, arXiv v1 (2025-07-07)](https://arxiv.org/html/2507.05240v1); [StreamVLN pinned official README](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md); [StreamVLN, arXiv v2 (2026-07-09; ICRA 2026)](https://arxiv.org/html/2507.05240v2)

## What is the deployed model doing?

**Backbone and size.** The paper uses Qwen2-7B through LLaVA-Video-7B; the pinned configuration uses SigLIP SO400M/14 and a two-layer GELU projector. Both local tensor-header and GPU-load checks counted **8,030,345,248 total parameters**, including vision components; raw checks remain in private runtime artifacts. The checkpoint name `qwen_1_5` is not evidence for a 1.5B model. [StreamVLN, arXiv v2 (2026-07-09; ICRA 2026)](https://arxiv.org/html/2507.05240v2); [StreamVLN v1_3 pinned checkpoint configuration](https://huggingface.co/mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3/blob/f1f76c66083c362ddfcd2610167f9c4e4a46c027/config.json)

**Observation → memory → action.** The model follows language instructions through a camera stream, reuses recent observation/action dialogue computation through a KV cache, and retains sampled historical visual memory. Our actions are forward 0.25 m, left/right 15°, and STOP. The next experiments will test whether particular failures involve goal recognition, route following, progress memory or local motion. [StreamVLN pinned official README](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md); [Our audited full R2R-CE baseline (2026-09-16)](https://github.com/RealWayTrueX/VLM-Navigation/blob/main/doc/experiments/2026-09-16_r2r_baseline.md)

**Paper design versus deployed path.** The paper also studies depth/pose-based voxel pruning; v2 Table 1 lists Prune-Mem separately at 57.4 / 51.1. Our pinned `encode_rgbd` actually encodes RGB and does not execute that voxel-pruning variant. The evaluator resets every 32 steps, using history 8 and future-action parameter 4. Neither 4096 nor 32768 is a verified hard cap on the entire KV cache, and future-action parameter 4 is not a hard action-queue truncation. [StreamVLN pinned model implementation](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/model/stream_video_vln.py); [StreamVLN pinned evaluation implementation](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py); [StreamVLN, arXiv v2 (2026-07-09; ICRA 2026)](https://arxiv.org/html/2507.05240v2)

## How to use these references in experiments

1. **Fix the evaluation protocol.** Reuse the 1,839-episode manifest, starts, original navmeshes, seeds, sensors, action definitions and 500-step budget; record any necessary adapter differences.
2. **Turn methods into testable hypotheses.** Memory compression (Uni-NaVid / StreamVLN), explicit graph planning (ETPNav), and separate planning/control (DualVLN) offer different directions. A stall or wrong STOP alone does not establish which architecture is needed.
3. **Compare cases before claiming aggregate gains.** Check actions, changes in goal distance and RGB replays on the same episodes; report recovered failures, newly broken successes, full SR/SPL, latency and memory.
4. **Keep independent evaluation.** Repeated method design from the current val_unseen failures introduces development-set bias. A final paper needs a separately frozen validation protocol or an appropriate test-set evaluation.

These are project experiment-design recommendations, not literature-proven fixes for our failures. DualVLN is a recent representative; this bounded review does not claim to cover every method available on the checked date.

Machine-readable metrics, versions and per-row evidence: [baseline JSON](../analysis/baselines_2026-09-17.json).
