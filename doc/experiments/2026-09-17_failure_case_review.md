# Failure Case Review — 2026-09-17

English | [简体中文](2026-09-17_failure_case_review.zh-CN.md)

## What we can conclude

The complete run has **804 failed episodes out of 1,839**. This review examines **7 selected failures and 1 successful control**, using 136 individually inspected decoded frames and the complete saved action, position-displacement and independently audited goal-distance sequences for those eight episodes. It identifies concrete behavioral bottlenecks: prolonged failure to move, a missed stopping window, a near-threshold miss, failure to perform an instructed ascent, and route/endpoint mismatches. Internal causes such as visual misunderstanding, loss of history or poor action planning remain hypotheses.

These examples are deliberately selected, not a random failure sample. Their semantic labels cannot supply prevalence estimates for all 804 failures. For population counts and reproducible geometric rules, use the [full-run quantitative analysis](../analysis/failure_modes_2026-09-17.json). For precise case records, reviewed frame indices, selected generation outputs and goal-distance curves, use the [case evidence JSON](../analysis/case_reviews_2026-09-17.json).

The distinction between *ever reaching* and *successfully stopping* is important: 140 failed episodes were once inside the success region; the full analysis separates 138 that later left from 2 that reached the 500-step limit while still inside without STOP. Case 211 belongs to the first category. Case 495 never entered the region, despite passing within about 1 cm of its boundary.

## Evidence and interpretation

- **Metric rule:** success requires an executed STOP at geodesic distance strictly less than 3 m. Distances follow the original navigation mesh, not straight-line image estimates.
- **Step convention:** frame 0 is the initial observation; frame k follows action k. A generation at observation step k proposes the subsequent action sequence.
- **Video provenance:** the videos come from the earlier 20-episode test. Their corresponding actions, trajectories and metrics matched the complete run. The complete run itself recorded no video. This review sampled frames, rather than watching every frame of every full-run episode.
- **Motion indicator:** a near-stationary forward attempt has saved position displacement below 0.025 m. This is a measurable motion outcome; it does not identify a collision object or explain the model decision.
- **No oracle inputs:** goal-distance curves, target markers and maps are for offline diagnosis. Proposed online interventions must use the inputs allowed by the experimental protocol; adding depth, odometry or a new sensor is a separate, declared setting.
- **Rendering limitations:** scan holes, cropped maps and height-dependent map displays are visible in some recordings. No causal link between these display issues and navigation failure has been verified.

## Case overview

| Episode | Outcome | Steps | Closest / final distance (m) | Bottleneck for review |
| --- | --- | ---: | ---: | --- |
| [433](#episode-433) | Step limit | 500 | 15.726 / 16.593 | No translation after step 19; recovery never succeeds |
| [495](#episode-495) | STOP outside 3 m | 45 | 3.011 / 3.615 | Near miss at the boundary, followed by movement away |
| [1460](#episode-1460) | Success | 56 | 0.235 / 2.261 | Successful stairs control; stopping is still not exact |
| [211](#episode-211) | STOP outside 3 m | 55 | 2.686 / 3.266 | A valid stopping window is crossed inside the last action block |
| [730](#episode-730) | STOP outside 3 m | 66 | 10.879 / 22.087 | Early staircase branch leads to an unrelated room |
| [1121](#episode-1121) | STOP outside 3 m | 65 | 8.419 / 16.370 | The required stair subtask is never executed |
| [47](#episode-47) | STOP outside 3 m | 114 | 6.499 / 12.255 | A mirror is reached, but the annotated destination is not |
| [1590](#episode-1590) | STOP outside 3 m | 36 | 9.686 / 17.927 | The first forward choice starts sustained movement away |

<a id="episode-433"></a>

## 433 · No translation after step 19; recovery never succeeds

[Video](../demos/2026-09-16/01_episode_433_QUCTc6BB5sX_step_limit.mp4) · Scene `QUCTc6BB5sX` · Review focus: action steps 20–500.

**Frames actually inspected:** 0, 4, 8, 12, 16, 19, 20, 24, 32, 48, 64, 100, 150, 200, 208, 250, 300, 400, 500.

### Observed evidence

- All 326 FORWARD attempts from action step 20 onward have exactly zero saved position displacement. The last translation is at step 19; 326 of all 331 FORWARD attempts move less than 0.025 m.
- The sampled late frames show the same lounge, furniture and plant arrangement, with repeated red overlay borders. Turns continue between the failed forward attempts; this is not 481 consecutive FORWARD actions.
- Only 0.9735 m of path is accumulated, the closest goal distance is the initial 15.7258 m, and the episode reaches the 500-action limit without STOP.

### Hypothesis to test

- The controller may lack a persistent no-progress state and an effective alternate-heading recovery policy. This could be a collision or navigability constraint; the exact obstructing geometry is unverified.

### What remains unknown

- These observations cannot distinguish furniture collision, a navmesh boundary, or perception-induced repeated heading choices. Red borders and repeated RGB frames alone do not identify the causal object.

### Next experiment

- Replay from before step 20 with the same initial conditions. Compare the baseline against a recovery trigger after several low-motion forward attempts, allowing turns between attempts. Use only deployable motion or visual-progress estimates online; compare recovery rate, added steps, SR and SPL on a held-out set.


<a id="episode-495"></a>

## 495 · Near miss at the boundary, followed by movement away

[Video](../demos/2026-09-16/02_episode_495_2azQ1b91cZZ_stop_outside_success_region.mp4) · Scene `2azQ1b91cZZ` · Review focus: action steps 37–45.

**Frames actually inspected:** 0, 4, 8, 12, 16, 20, 23, 24, 28, 32, 36, 37, 38, 40, 44, 45.

### Observed evidence

- The minimum geodesic distance is 3.010723 m at step 37, about 1.07 cm outside the strict 3 m success threshold. The episode never enters the success region.
- The video shows passage through a bedroom toward one of two nearby archways; the terminal view faces an alcove or doorway. Subsequent motion increases distance to 3.615244 m before STOP at step 45.
- All 26 FORWARD actions produce at least 0.025 m displacement; prolonged local stagnation is not observed.

### Hypothesis to test

- Fine endpoint localization or choosing the correct adjacent doorway may be the limiting factor. The frames do not establish which internal landmark interpretation drove the choice.

### What remains unknown

- A nearby visual doorway is not enough to prove entry into the annotated en suite target. Increasing the success threshold would change the benchmark rather than demonstrate a navigation improvement.

### Next experiment

- Compare a visual endpoint verifier and short action horizon near a predicted destination, without supplying true goal distance. Inspect both neighboring doorway choices and report strict-threshold SR alongside distance, retaining the original 3 m criterion.


<a id="episode-1460"></a>

## 1460 · Successful stairs control; stopping is still not exact

[Video](../demos/2026-09-16/03_episode_1460_2azQ1b91cZZ_success.mp4) · Scene `2azQ1b91cZZ` · Review focus: action steps 40–56.

**Frames actually inspected:** 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56.

### Observed evidence

- The video shows traversal of a curved staircase, and saved poses gain 3.036604 m in height. The robot first enters the 3 m success region at step 23.
- The closest distance is 0.235073 m at step 40; further actions end at 2.260638 m at step 56. STOP remains inside the region, so the benchmark marks success, with SPL 0.671490.
- No FORWARD action has displacement below 0.025 m.

### Hypothesis to test

- The model can execute this staircase geometry, while endpoint precision leaves room for improvement even among successful episodes. This single success does not prove general stair competence.

### What remains unknown

- The success threshold permits a final position over 2 m from the goal; benchmark success alone does not establish exact compliance with the requested stopping step.

### Next experiment

- Keep this case as a positive control for any recovery or stopping modification. Report final distance and path efficiency as well as SR, so a change that harms successful routes is visible.


<a id="episode-211"></a>

## 211 · A valid stopping window is crossed inside the last action block

[Video](../demos/2026-09-16/04_episode_211_EU6Fwq7SyZv_stop_outside_success_region.mp4) · Scene `EU6Fwq7SyZv` · Review focus: action steps 43–55.

**Frames actually inspected:** 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 43, 44, 48, 52, 53, 54, 55.

### Observed evidence

- Steps 43 through 52 are inside the strict 3 m region. The closest point is 2.685623 m at step 48; step 53 leaves the region and STOP is executed at step 55, at 3.265757 m.
- At observation step 52, with post hoc goal distance 2.888295 m, the saved generation is [FORWARD, FORWARD, STOP]. The two forward actions are executed before STOP.
- The frames show continued forward travel toward the railing and wall area. All 43 FORWARD actions move at least 0.025 m, so this failure is not explained by local stagnation.

### Hypothesis to test

- Endpoint recognition and action-block execution interact here: a stop verifier before each queued action or a shorter action horizon may prevent crossing the window. The baseline already had several in-region generation opportunities, so action-block length is not established as the sole cause.

### What remains unknown

- The true distance is available only for offline diagnosis. It cannot be used as an online stopping rule in a fair vision-and-language navigation comparison.

### Next experiment

- Ablate baseline action blocks versus one-action execution and a learned visual stop verifier, keeping model weights, seeds and task protocol fixed. Measure conversion of entered-then-left failures and false early stops on originally successful episodes.


<a id="episode-730"></a>

## 730 · Early staircase branch leads to an unrelated room

[Video](../demos/2026-09-16/05_episode_730_8194nk5LbLH_stop_outside_success_region.mp4) · Scene `8194nk5LbLH` · Review focus: action steps 4–32.

**Frames actually inspected:** 0, 4, 8, 12, 16, 20, 24, 28, 32, 33, 36, 40, 44, 48, 52, 56, 60, 64, 66.

### Observed evidence

- The task seeks a kitchen destination past a sitting area. Sampled frames show a staircase ascent followed by a room containing gym equipment; final pose height is 2.832726 m above the start.
- The first generated block rotates right, followed at observation step 4 by four FORWARD actions toward the stairs. Goal distance is never lower than the initial 10.879157 m and ends at 22.086956 m.
- All 45 FORWARD actions move at least 0.025 m. The route diverges despite successful physical movement.

### Hypothesis to test

- Early branch selection and instruction-to-room grounding are candidates. A staircase is traversable but is not sufficient evidence that it advances the kitchen subgoal.

### What remains unknown

- The exact correct branch has not been visually replayed from the reference route. Stair ascent is observed, but a general wrong-floor detector and the role of scan holes remain unvalidated.

### Next experiment

- At the first branch, compare active visual inspection plus subgoal consistency checking with the baseline. Use instruction and images, not goal coordinates; evaluate all early-divergence cases on an independent split.


<a id="episode-1121"></a>

## 1121 · The required stair subtask is never executed

[Video](../demos/2026-09-16/06_episode_1121_TbHJrupSAjP_stop_outside_success_region.mp4) · Scene `TbHJrupSAjP` · Review focus: action steps 8–24.

**Frames actually inspected:** 0, 4, 8, 12, 16, 20, 24, 28, 32, 33, 36, 40, 44, 48, 52, 56, 60, 64, 65.

### Observed evidence

- The instruction requires a multi-part stair ascent before the final bedroom doorway. Frames 8–16 visibly contain the upward staircase; later frames instead follow a corridor beside a descending stair opening.
- The saved trajectory never rises above its initial height and ends 0.110164 m lower. This directly supports non-execution of the instructed ascent; it does not rely on the cropped top-down map.
- The best goal distance is 8.418573 m at step 20; the final distance is 16.370054 m at STOP step 65. All 42 FORWARD actions have at least 0.025 m displacement.

### Hypothesis to test

- The policy may lose or prematurely mark completion of the stair subtask when choosing between the staircase and corridor. Explicit subtask state or consistency checks may help.

### What remains unknown

- This evidence does not distinguish language parsing, visual stair recognition, local heading estimation, or history-state failure. It is not proof that StreamVLN is unable to climb stairs generally.

### Next experiment

- Evaluate a route-progress state that keeps the ascent subtask active until supported by visual or deployable motion evidence. Pair this case with successful stairs case 1460 and a larger stair-task set; never provide reference goal height online.


<a id="episode-47"></a>

## 47 · A mirror is reached, but the annotated destination is not

[Video](../demos/2026-09-16/07_episode_47_X7HyMhZNoso_stop_outside_success_region.mp4) · Scene `X7HyMhZNoso` · Review focus: action steps 50–114.

**Frames actually inspected:** 0, 8, 16, 24, 32, 40, 48, 56, 57, 64, 72, 78, 80, 88, 96, 104, 112, 114.

### Observed evidence

- The task includes an ordered bedroom/closet/bathroom route ending at a mirror. The sampled video shows a bedroom, a later hallway, and a bathroom mirror at the terminal view.
- Despite the visible mirror, goal distance never reaches 3 m: the best is 6.498658 m at step 78 and the final distance is 12.255424 m at STOP step 114.
- The route is 18.675157 m long. All 74 FORWARD actions move at least 0.025 m, and the saved height gain is about 0.6113 m.

### Hypothesis to test

- Matching the destination object category may be insufficient when multiple similar rooms exist. Ordered route memory and room identity may be more useful than mirror detection alone.

### What remains unknown

- The exact incorrect doorway and whether the instructed closet was skipped have not been established by a reference-route visual replay. The step-78 minimum marks later geometric divergence, not a proven first semantic mistake.

### Next experiment

- Annotate doorway transitions and required subgoal order for this case and matched successful routes, then test a subgoal-completion verifier. Evaluate similar endpoint objects in different rooms to detect false semantic completion.


<a id="episode-1590"></a>

## 1590 · The first forward choice starts sustained movement away

[Video](../demos/2026-09-16/08_episode_1590_Z6MFQCViBuw_stop_outside_success_region.mp4) · Scene `Z6MFQCViBuw` · Review focus: action steps 1–23.

**Frames actually inspected:** 0, 1, 4, 8, 12, 16, 18, 20, 24, 28, 32, 36.

### Observed evidence

- The task requires orienting toward a curtained-bed destination before walking to its doorway. The video instead starts straight along the visible red carpet through a decorated room.
- The first 23 actions are FORWARD. Goal distance increases on every forward action, from 9.685689 m at the start to 17.927187 m at final STOP; the minimum is at the start.
- All 33 FORWARD actions move at least 0.025 m and height remains constant. This is movement in an unproductive route direction, not immobility.

### Hypothesis to test

- The initial orientation or target-landmark confirmation may be skipped in favor of a visually prominent corridor/carpet cue. The model internal attention is not observed.

### What remains unknown

- Increasing distance does not by itself prove an invalid detour; here it becomes a confirmed task failure only with the distant STOP. The correct initial heading needs reference-route or interactive validation.

### Next experiment

- Compare a brief initial visual scan and explicit landmark confirmation against immediate forward action. Keep the action budget and online inputs comparable, and measure both early-divergence failures and delays on easy successes.

## Recommended experiment order

1. **Detect and recover from lack of movement.** Case 433 provides a clear starting point. The population analysis links all 82 step-limit cases to repeated low-motion forward attempts, but this association is not proof that one recovery rule will solve them. Compare motion-based and RGB-only progress signals as separate settings if their inputs differ.
2. **Check stopping at a finer temporal scale.** Case 211 exposes the exact final generated block, while case 495 is a useful near-threshold counterexample and case 1460 a successful control. Measure false early stops as well as rescued failures; an oracle-distance stopping rule is only an offline bound.
3. **Maintain instruction subgoal order and room identity.** Cases 1121, 730, 47 and 1590 motivate explicit state for stairs, route branches, initial orientation and destination landmarks. Collect human annotations for the correct branch before assigning fine-grained semantic labels across the full run.

These are proposed experiments, not implemented improvements or measured gains. Use the diagnosed cases to develop hypotheses, then freeze the intervention and evaluate on a held-out development split and the complete benchmark under a declared protocol. Optimizing repeatedly on these validation examples can overfit them. Report per-category recovery, regressions on original successes, SR/SPL, final distance, steps and compute cost; preserve the original baseline artifacts.

## Related material

- [Complete baseline report](2026-09-16_r2r_baseline.md)
- [Published recordings and their provenance](../demos/2026-09-16/README.md)
- [Quantitative failure classification](../analysis/failure_modes_2026-09-17.json)
- [Machine-readable case evidence](../analysis/case_reviews_2026-09-17.json)
