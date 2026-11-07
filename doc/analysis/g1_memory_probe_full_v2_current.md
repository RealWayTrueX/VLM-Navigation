# G1 memory-probe paired comparison

Generated 2026-10-14T06:37:58.531836+00:00 from recorded results; no policy was rerun.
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

**STOP endpoints** (co-primary):

| | Baseline | Probe |
| --- | ---: | ---: |
| Limit hits (never stopped) | 82 | 1375 |
| Limit-hit rate | 0.0446 | 0.7477 |
| Episodes that stopped | 1757 | 464 |
| SR among stoppers | 0.5891 | 0.4978 |
| Stopped after entering, among stoppers | 136 | 161 |
| Median steps (all) | 60 | 500 |
| Median stop step (stoppers) | 58 | 159.5 |
| Median final distance among stoppers (m) | 1.992 | 3.056 |
| Forced-stop SR (limit scored at final position) | 0.5639 | 0.2610 |
| Reached goal but never stopped | 2 | 249 |

Paired Δ forced-stop SR -30.29 [-33.12, -27.57] pp; paired Δ limit-hit rate +70.31 [+68.08, +72.43] pp. Forced-stop scoring follows the JanusVLN evaluation protocol and is reported alongside, never instead of, Habitat scoring.

Subset `memory_critical_failures` (386 paired episodes): SR 0.0000 → 0.0881, Δ +8.81 [+5.96, +11.66] pp, flips +34 / −0 (p = 0.0000); limit-hit rate 0.0881 → 0.8005.

Mean wall seconds per episode 24.9 → 119.8; model calls 21.8 → 106.0.
Memory record: {"episodes_with_record": 1839, "sessions": 23063, "sessions_per_episode_mean": 12.541054921152801}

## `oracle` — run `g1_full_oracle`

Own earlier observations chosen with the ground-truth reference path: for each route node, the frame within 2 m whose heading best matches the route direction; remaining slots filled from the uniform frames. Diagnostic upper bound only.

Paired episodes: 1839 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 56.28 | 55.36 | -0.92 [-2.39, +0.65] | -0.92 [-2.39, +0.49] |
| SPL (×100) | 50.05 | 49.15 | -0.89 [-2.20, +0.41] | -0.89 [-2.06, +0.38] |
| Oracle SR (pp) | 63.89 | 64.38 | +0.49 [-0.76, +1.79] | +0.49 [-1.07, +2.08] |
| Final distance (m) | 4.86 | 4.99 | +0.13 [-0.01, +0.26] | +0.13 [-0.09, +0.32] |

Success flips: +105 / −122 (exact McNemar p = 0.2882).

**Memory-exposed episodes** (1804): SR 0.5649 → 0.5554, Δ -0.94 [-2.55, +0.72] pp, flips +105 / −122 (p = 0.2882).
Identical full action sequences despite the intervention: 465 (0.2578). First divergence after memory entered: median 3 actions; within the first 4-action chunk 761, actions 4–31 411, 32+ 167.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 35). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 913 | 59 | 3 | 8 | 37 | 15 |
| stop_after_entering | 39 | 91 | 1 | 0 | 3 | 2 |
| limit_after_entering | 2 | 1 | 1 | 0 | 0 | 0 |
| stop_never_entered_near | 12 | 2 | 0 | 25 | 7 | 2 |
| stop_never_entered_far | 47 | 7 | 1 | 6 | 467 | 10 |
| limit_never_entered | 5 | 0 | 0 | 1 | 11 | 61 |

**STOP endpoints** (co-primary):

| | Baseline | Probe |
| --- | ---: | ---: |
| Limit hits (never stopped) | 82 | 96 |
| Limit-hit rate | 0.0446 | 0.0522 |
| Episodes that stopped | 1757 | 1743 |
| SR among stoppers | 0.5891 | 0.5841 |
| Stopped after entering, among stoppers | 136 | 160 |
| Median steps (all) | 60 | 60 |
| Median stop step (stoppers) | 58 | 59 |
| Median final distance among stoppers (m) | 1.992 | 2.058 |
| Forced-stop SR (limit scored at final position) | 0.5639 | 0.5557 |
| Reached goal but never stopped | 2 | 4 |

Paired Δ forced-stop SR -0.82 [-2.34, +0.82] pp; paired Δ limit-hit rate +0.76 [-0.00, +1.58] pp. Forced-stop scoring follows the JanusVLN evaluation protocol and is reported alongside, never instead of, Habitat scoring.

Subset `memory_critical_failures` (386 paired episodes): SR 0.0000 → 0.1632, Δ +16.32 [+12.95, +19.95] pp, flips +63 / −0 (p = 0.0000); limit-hit rate 0.0881 → 0.0829.

Mean wall seconds per episode 24.9 → 25.9; model calls 21.8 → 23.0.
Memory record: {"episodes_with_record": 1839, "oracle_anchor_count_mean": 3.070241161320534, "oracle_sessions_without_anchor": 0, "oracle_uniform_overlap_mean": 5.390306719737766, "sessions": 4271, "sessions_per_episode_mean": 2.322457857531267}

## `foreign` — run `g1_full_foreign`

RGB of the 8 memory slots replaced by views rendered along the reference path of a different episode in the same scene (different route, goal at least 3 m away). Geometry tensors are the own uniform frames; the pinned encoder ignores them.

Paired episodes: 1839 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 56.28 | 44.43 | -11.85 [-13.92, -9.84] | -11.85 [-15.32, -7.09] |
| SPL (×100) | 50.05 | 40.01 | -10.04 [-11.77, -8.27] | -10.04 [-12.92, -6.28] |
| Oracle SR (pp) | 63.89 | 52.53 | -11.36 [-13.21, -9.62] | -11.36 [-15.17, -6.85] |
| Final distance (m) | 4.86 | 5.61 | +0.76 [+0.57, +0.95] | +0.76 [+0.47, +1.00] |

Success flips: +93 / −311 (exact McNemar p = 0.0000).

**Memory-exposed episodes** (1804): SR 0.5649 → 0.4440, Δ -12.08 [-14.14, -9.98] pp, flips +93 / −311 (p = 0.0000).
Identical full action sequences despite the intervention: 125 (0.0693). First divergence after memory entered: median 2 actions; within the first 4-action chunk 1145, actions 4–31 513, 32+ 21.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 35). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 724 | 69 | 8 | 38 | 188 | 8 |
| stop_after_entering | 45 | 66 | 1 | 4 | 18 | 2 |
| limit_after_entering | 3 | 0 | 0 | 0 | 1 | 0 |
| stop_never_entered_near | 8 | 0 | 0 | 18 | 22 | 0 |
| stop_never_entered_far | 33 | 5 | 0 | 10 | 479 | 11 |
| limit_never_entered | 4 | 0 | 0 | 1 | 35 | 38 |

**STOP endpoints** (co-primary):

| | Baseline | Probe |
| --- | ---: | ---: |
| Limit hits (never stopped) | 82 | 68 |
| Limit-hit rate | 0.0446 | 0.0370 |
| Episodes that stopped | 1757 | 1771 |
| SR among stoppers | 0.5891 | 0.4613 |
| Stopped after entering, among stoppers | 136 | 140 |
| Median steps (all) | 60 | 50 |
| Median stop step (stoppers) | 58 | 50 |
| Median final distance among stoppers (m) | 1.992 | 3.546 |
| Forced-stop SR (limit scored at final position) | 0.5639 | 0.4448 |
| Reached goal but never stopped | 2 | 1 |

Paired Δ forced-stop SR -11.91 [-13.97, -9.84] pp; paired Δ limit-hit rate -0.76 [-1.69, +0.11] pp. Forced-stop scoring follows the JanusVLN evaluation protocol and is reported alongside, never instead of, Habitat scoring.

Subset `memory_critical_failures` (386 paired episodes): SR 0.0000 → 0.1684, Δ +16.84 [+13.21, +20.73] pp, flips +65 / −0 (p = 0.0000); limit-hit rate 0.0881 → 0.0466.

Mean wall seconds per episode 24.9 → 22.1; model calls 21.8 → 19.3.
Memory record: {"episodes_with_record": 1839, "foreign_distinct_donors": 603, "foreign_pose_restore_max_abs_error": 0.0, "foreign_render_seconds_mean": 0.09055661274326075, "sessions": 3537, "sessions_per_episode_mean": 1.9233278955954323}

## `current` — run `g1_full_current`

Format-preserving null control: all 8 slots hold the observation at the session start (the current view), so the memory block carries no information about the past.

Paired episodes: 1839 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 56.28 | 39.53 | -16.75 [-19.20, -14.30] | -16.75 [-20.95, -13.28] |
| SPL (×100) | 50.05 | 30.19 | -19.85 [-21.79, -17.84] | -19.85 [-24.00, -16.28] |
| Oracle SR (pp) | 63.89 | 72.16 | +8.27 [+6.58, +9.95] | +8.27 [+6.11, +10.12] |
| Final distance (m) | 4.86 | 6.92 | +2.07 [+1.76, +2.38] | +2.07 [+1.13, +3.18] |

Success flips: +130 / −438 (exact McNemar p = 0.0000).

**Memory-exposed episodes** (1804): SR 0.5649 → 0.3941, Δ -17.07 [-19.40, -14.58] pp, flips +130 / −438 (p = 0.0000).
Identical full action sequences despite the intervention: 89 (0.0493). First divergence after memory entered: median 2 actions; within the first 4-action chunk 1063, actions 4–31 591, 32+ 61.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 35). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 597 | 258 | 118 | 4 | 34 | 24 |
| stop_after_entering | 25 | 84 | 23 | 0 | 3 | 1 |
| limit_after_entering | 1 | 1 | 2 | 0 | 0 | 0 |
| stop_never_entered_near | 11 | 10 | 4 | 12 | 9 | 2 |
| stop_never_entered_far | 87 | 59 | 32 | 7 | 280 | 73 |
| limit_never_entered | 6 | 4 | 5 | 0 | 5 | 58 |

**STOP endpoints** (co-primary):

| | Baseline | Probe |
| --- | ---: | ---: |
| Limit hits (never stopped) | 82 | 342 |
| Limit-hit rate | 0.0446 | 0.1860 |
| Episodes that stopped | 1757 | 1497 |
| SR among stoppers | 0.5891 | 0.4856 |
| Stopped after entering, among stoppers | 136 | 416 |
| Median steps (all) | 60 | 96 |
| Median stop step (stoppers) | 58 | 84 |
| Median final distance among stoppers (m) | 1.992 | 3.152 |
| Forced-stop SR (limit scored at final position) | 0.5639 | 0.4138 |
| Reached goal but never stopped | 2 | 34 |

Paired Δ forced-stop SR -15.01 [-17.51, -12.61] pp; paired Δ limit-hit rate +14.14 [+12.45, +15.88] pp. Forced-stop scoring follows the JanusVLN evaluation protocol and is reported alongside, never instead of, Habitat scoring.

Subset `memory_critical_failures` (386 paired episodes): SR 0.0000 → 0.1736, Δ +17.36 [+13.73, +21.24] pp, flips +67 / −0 (p = 0.0000); limit-hit rate 0.0881 → 0.2383.

Mean wall seconds per episode 24.9 → 51.8; model calls 21.8 → 47.5.
Memory record: {"episodes_with_record": 1839, "sessions": 9583, "sessions_per_episode_mean": 5.210984230560087}

