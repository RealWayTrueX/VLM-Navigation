# G1 memory-probe paired comparison

Generated 2026-10-10T19:31:51.534531+00:00 from recorded results; no policy was rerun.
Baseline run `r2r_smoke20_20260916` (mode `uniform`, 20 episodes).

Diagnostic interventions only. `oracle` and `foreign` use the reference path of this or another episode and are never navigation methods.

## `none` — run `g1_20_none`

Memory removed: no memory frames and no memory sentence; each 32-step session starts from the instruction and current view only.

Paired episodes: 20 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 35.00 | 15.00 | -20.00 [-50.00, +10.00] | -20.00 [-35.00, -5.00] |
| SPL (×100) | 28.06 | 7.93 | -20.13 [-41.19, -0.22] | -20.13 [-28.42, -11.13] |
| Oracle SR (pp) | 45.00 | 75.00 | +30.00 [+10.00, +50.00] | +30.00 [+14.98, +42.86] |
| Final distance (m) | 7.54 | 7.64 | +0.10 [-2.45, +2.59] | +0.10 [-1.84, +2.31] |

Success flips: +3 / −7 (exact McNemar p = 0.3438).

**Memory-exposed episodes** (20): SR 0.3500 → 0.1500, Δ -20.00 [-50.00, +10.00] pp, flips +3 / −7 (p = 0.3438).
Identical full action sequences despite the intervention: 0 (0.0000). First divergence after memory entered: median 0.0000 actions; within the first 4-action chunk 19, actions 4–31 1, 32+ 0.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 0). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 0 | 1 | 6 | 0 | 0 | 0 |
| stop_after_entering | 0 | 0 | 2 | 0 | 0 | 0 |
| limit_after_entering | 0 | 0 | 0 | 0 | 0 | 0 |
| stop_never_entered_near | 0 | 0 | 1 | 0 | 0 | 0 |
| stop_never_entered_far | 3 | 0 | 2 | 0 | 1 | 3 |
| limit_never_entered | 0 | 0 | 0 | 0 | 0 | 1 |

Mean wall seconds per episode 30.0 → 128.5; model calls 23.9 → 105.6.
Memory record: {"episodes_with_record": 20, "sessions": 250, "sessions_per_episode_mean": 12.5}

## `oracle` — run `g1_20_oracle`

Own earlier observations chosen with the ground-truth reference path: for each route node, the frame within 2 m whose heading best matches the route direction; remaining slots filled from the uniform frames. Diagnostic upper bound only.

Paired episodes: 20 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 35.00 | 50.00 | +15.00 [-5.00, +35.00] | +15.00 [-5.00, +36.84] |
| SPL (×100) | 28.06 | 40.44 | +12.38 [-4.39, +29.99] | +12.38 [-4.29, +30.20] |
| Oracle SR (pp) | 45.00 | 60.00 | +15.00 [+0.00, +30.00] | +15.00 [+4.43, +29.43] |
| Final distance (m) | 7.54 | 6.72 | -0.82 [-2.54, +0.76] | -0.82 [-2.39, +0.64] |

Success flips: +4 / −1 (exact McNemar p = 0.3750).

**Memory-exposed episodes** (20): SR 0.3500 → 0.5000, Δ +15.00 [-5.00, +35.00] pp, flips +4 / −1 (p = 0.3750).
Identical full action sequences despite the intervention: 6 (0.3000). First divergence after memory entered: median 2.5000 actions; within the first 4-action chunk 8, actions 4–31 5, 32+ 1.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 0). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 6 | 1 | 0 | 0 | 0 | 0 |
| stop_after_entering | 1 | 1 | 0 | 0 | 0 | 0 |
| limit_after_entering | 0 | 0 | 0 | 0 | 0 | 0 |
| stop_never_entered_near | 1 | 0 | 0 | 0 | 0 | 0 |
| stop_never_entered_far | 2 | 0 | 0 | 0 | 7 | 0 |
| limit_never_entered | 0 | 0 | 0 | 0 | 0 | 1 |

Mean wall seconds per episode 30.0 → 28.9; model calls 23.9 → 23.4.
Memory record: {"episodes_with_record": 20, "oracle_anchor_count_mean": 2.3469387755102042, "oracle_sessions_without_anchor": 0, "oracle_uniform_overlap_mean": 6.224489795918367, "sessions": 49, "sessions_per_episode_mean": 2.45}

## `foreign` — run `g1_20_foreign`

RGB of the 8 memory slots replaced by views rendered along the reference path of a different episode in the same scene (different route, goal at least 3 m away). Geometry tensors are the own uniform frames; the pinned encoder ignores them.

Paired episodes: 20 in 11 scenes. Protocol differences: none.

| Metric | Baseline | Probe | Δ (episode bootstrap 95% CI) | Δ (scene-cluster 95% CI) |
| --- | ---: | ---: | --- | --- |
| SR (pp) | 35.00 | 35.00 | +0.00 [-25.00, +25.00] | +0.00 [-23.81, +25.00] |
| SPL (×100) | 28.06 | 31.25 | +3.20 [-19.16, +25.54] | +3.20 [-17.85, +26.50] |
| Oracle SR (pp) | 45.00 | 35.00 | -10.00 [-30.00, +10.00] | -10.00 [-27.78, +10.00] |
| Final distance (m) | 7.54 | 8.35 | +0.81 [-0.58, +2.36] | +0.81 [-0.28, +2.01] |

Success flips: +3 / −3 (exact McNemar p = 1.0000).

**Memory-exposed episodes** (20): SR 0.3500 → 0.3500, Δ +0.00 [-25.00, +25.00] pp, flips +3 / −3 (p = 1.0000).
Identical full action sequences despite the intervention: 0 (0.0000). First divergence after memory entered: median 1.0000 actions; within the first 4-action chunk 17, actions 4–31 3, 32+ 0.

**Determinism check**: 0 episodes differ before action 32 (unexposed episodes differing: 0 of 0). Non-zero values bound replay noise and must be reported.

| Baseline \ probe | success | stop_after_entering | limit_after_entering | stop_never_entered_near | stop_never_entered_far | limit_never_entered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| success | 4 | 0 | 0 | 0 | 3 | 0 |
| stop_after_entering | 2 | 0 | 0 | 0 | 0 | 0 |
| limit_after_entering | 0 | 0 | 0 | 0 | 0 | 0 |
| stop_never_entered_near | 1 | 0 | 0 | 0 | 0 | 0 |
| stop_never_entered_far | 0 | 0 | 0 | 0 | 8 | 1 |
| limit_never_entered | 0 | 0 | 0 | 0 | 1 | 0 |

Mean wall seconds per episode 30.0 → 25.8; model calls 23.9 → 20.4.
Memory record: {"episodes_with_record": 20, "foreign_distinct_donors": 20, "foreign_pose_restore_max_abs_error": 0.0, "foreign_render_seconds_mean": 0.08784976683673448, "sessions": 42, "sessions_per_episode_mean": 2.1}

