# G1 memory-probe paired comparison

Generated 2026-10-12T05:17:34.455049+00:00 from recorded results; no policy was rerun.
Baseline run `r2r_baseline_20260916_full` (mode `uniform`, 1839 episodes).

Diagnostic interventions only. `oracle` and `foreign` use the reference path of this or another episode and are never navigation methods.

## `none` — run `g1_full_none`

Memory removed: no memory frames and no memory sentence; each 32-step session starts from the instruction and current view only.

Paired episodes: 1839 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 56.28 | 12.56 | -43.72 [-46.22, -41.11] | -43.72 [-48.48, -39.57] |
| SPL (×100) | 50.05 | 6.93 | -43.12 [-45.35, -41.09] | -43.12 [-48.73, -37.81] |
| Oracle SR (pp) | 63.89 | 76.73 | +12.83 [+10.49, +15.23] | +12.83 [+9.80, +15.88] |
| Final distance (m) | 4.86 | 7.09 | +2.23 [+1.92, +2.55] | +2.23 [+1.55, +3.19] |

Success flips: +66 / −870 (exact McNemar p = 0.0000).

**Memory-exposed episodes** (1804): SR 0.5649 → 0.1192, Δ -44.57 [-47.23, -41.91] pp, flips +66 / −870 (p = 0.0000).
Identical full action sequences despite the intervention: 9 (0.0050). First divergence after memory entered: median 0 actions; within the first 4-action chunk 1502, actions 4–31 281, 32+ 12.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 35). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 165 | 108 | 638 | 0 | 12 | 112 |
| stop_after_entering | 10 | 15 | 101 | 0 | 0 | 10 |
| limit_after_entering | 0 | 0 | 4 | 0 | 0 | 0 |
| stop_never_entered_near | 3 | 3 | 27 | 3 | 1 | 11 |
| stop_never_entered_far | 49 | 33 | 227 | 1 | 54 | 174 |
| limit_never_entered | 4 | 2 | 22 | 0 | 1 | 49 |

Mean wall seconds per episode 24.9 → 119.8; model calls 21.8 → 106.0.
Memory record: {"episodes_with_record": 1839, "sessions": 23063, "sessions_per_episode_mean": 12.541054921152801}

