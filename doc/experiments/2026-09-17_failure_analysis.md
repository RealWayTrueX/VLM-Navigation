# Full R2R Failure Analysis and Next Experiments

English | [简体中文](2026-09-17_failure_analysis.zh-CN.md)

- Date: 2026-09-17.
- Scope: all 1,839 episodes in the completed `R2R_VLNCE_v1-3 / val_unseen` baseline, including 804 navigation failures and 1,035 successes.
- Status: saved trajectories and generation traces rechecked; original-navmesh CPU distances recomputed at every recorded step. No policy rerun or score change.
- Interactive report: [bilingual HTML](../dashboard/index.html). Download/open the file in a browser; the GitHub source view does not execute HTML.
- Public numerical evidence: [failure summary and 804 case records](../analysis/failure_modes_2026-09-17.json).

## Main findings

The baseline remains **SR 56.2806%, SPL 0.500465**, with 100% coverage and zero technical errors. The 804 failures are navigation outcomes, not installation failures or missing records. The independent recheck again found **zero error in all 9,195 metric comparisons**. This analysis locates observable behavior and decision points; it does not establish an internal model cause for every episode.

### Exhaustive outcome partition

Success requires STOP at geodesic distance **strictly below 3 m**. These five categories are mutually exclusive and sum to 804.

| Observed outcome | Count | Share of failures |
| --- | ---: | ---: |
| Entered the success radius, then executed STOP outside it | 136 | 16.92% |
| Entered the success radius, but reached the 500-action limit | 4 | 0.50% |
| Never entered; executed STOP at final distance in [3, 4) m | 48 | 5.97% |
| Never entered; executed STOP at final distance ≥4 m | 538 | 66.92% |
| Never entered; reached the 500-action limit | 78 | 9.70% |

The last three categories contain **664 episodes that never entered the goal region**. The first two contain **140 episodes that entered but failed**. Of those 140, 138 later left the region; episodes **530 and 1604 remained inside until the limit but never executed STOP**. They must not be labeled as overshooting the goal.

A hindsight oracle able to stop at an already visited successful position could rescue at most those 140 recorded failures, increasing SR by **7.6128 percentage points**, from 56.2806% to 63.8934%. Every first entry occurred before action 500 (latest: step 385), so a subsequent STOP could fit the action budget. This is an oracle ceiling on fixed recorded paths, not an implementable policy or a measured gain. The policy may not use ground-truth goal distance. Entering a 3 m radius also does not prove correct semantic execution of every instruction clause.

### Overlapping behavioral observations

The denominators differ deliberately: 804 failed episodes and 1,035 successful episodes. A row indicates whether an episode contains the observation at least once, not the number of actions. Rows overlap and must not be summed as causes.

| Observation | Failed episodes | Successful episodes | Interpretation |
| --- | ---: | ---: | --- |
| At least one near-stationary forward attempt | 150 / 804 (18.66%) | 36 / 1,035 (3.48%) | Forward displacement <0.025 m; no directly recorded collision cause |
| At least 8 consecutive low-motion forward attempts, allowing turns between attempts | 99 / 804 (12.31%) | 8 / 1,035 (0.77%) | Contains all 82 step-limit failures and 17 STOP failures |
| Return to a previous location after travel | 146 / 804 (18.16%) | 94 / 1,035 (9.08%) | Can be useful corrective backtracking, not necessarily a loop |
| Entered and subsequently left the success radius | 138 / 804 (17.16%) | 9 / 1,035 (0.87%) | Some successful trajectories also leave before returning |
| At least 50 actions after the earliest closest point, final distance ≥2 m worse | 169 / 804 (21.02%) | 0 / 1,035 (0.00%) | Observable late distance regression, not proof of memory loss |
| At least 24 consecutive turns in the same direction | 1 / 804 (0.12%) | 0 / 1,035 (0.00%) | Episode 118; does not detect every possible circling pattern |
| Generated action queue longer than 4 | 0 / 804 | 0 / 1,035 | No such output observed, even though the parser has no hard cap at 4 |
| Unparseable model action output | 0 / 804 | 0 / 1,035 | Invalid-output fallback does not explain these failures |

**341 failures match none of these secondary indicators.** This does not mean their behavior was correct; the indicators cannot automatically recognize wrong rooms, wrong target instances, skipped stairs or misunderstood instructions. Another 463 failures match at least one indicator. The success controls show why a behavior flag cannot be treated as a causal label.

## Exact observation rules

- Step 0 is the initial observation. Step N is the state after action N; STOP counts as an action.
- Goal entry is the first sampled geodesic distance <3 m. An exit crosses from <3 m to ≥3 m. The earliest minimum is used when several steps have the same minimum distance.
- Forward displacement is the Euclidean distance between saved 3D positions before and after a forward action. A low-motion segment allows intervening turns and ends on STOP or a forward displacement ≥0.025 m. Its length counts forward attempts, not all actions or elapsed seconds.
- A revisit requires a return within 0.5 m of a previous eligible position, separated by at least 20 actions and at least 2 m of accumulated travel. Both endpoints must follow a movement ≥0.025 m, except that the initial point is eligible. This excludes pure turns in place and can include intentional backtracking.
- The analysis does not derive causal labels for collision, visual recognition, language grounding, memory, or planning from these proxies.
- Public distances are rounded to six decimal places for display; classification uses the full-precision recomputed values. The private artifact retains complete curves and event lists. Representative public curves preserve event steps but can be downsampled.

### Threshold sensitivity

These thresholds define exploratory descriptions on an already inspected evaluation set. They are not tuned intervention settings.

| Rule varied | Thresholds | Failed episodes flagged | Successful episodes flagged |
| --- | --- | --- | --- |
| Near-stationary displacement | 1 / 2.5 / 5 cm | 132 / 150 / 164 | 29 / 36 / 47 |
| Low-motion forward-attempt streak | 4 / 8 / 16 / 32 attempts | 114 / 99 / 91 / 79 | 20 / 8 / 8 / 4 |
| Same-direction turn streak | 12 / 24 / 36 actions | 113 / 1 / 0 | 114 / 0 / 0 |
| Revisit radius, with gap/travel rules unchanged | 0.25 / 0.5 / 1 m | 112 / 146 / 192 | 60 / 94 / 132 |
| Upper bound for never-entered near STOP | 3.5 / 4 / 5 m | 16 / 48 / 94 | Not applicable |

For example, 12 consecutive turns corresponds to a 180° orientation change under 15° actions and appears in many successful episodes too. Changing thresholds changes the observed counts; it does not establish which intervention would help.

## Concrete inspection points

The [case review](2026-09-17_failure_case_review.md) inspects 136 distinct frames from seven selected failures and one success control, plus their full recorded movement and distance curves. Semantic labels on these selected clips are **not** estimates of prevalence among all 804 failures.

| Episode | Measurable bottleneck | Next hypothesis to test |
| --- | --- | --- |
| 433 | Last translation at step 19; all 326 later forward attempts have zero saved displacement | Detect persistent lack of progress and interrupt/reconsider the action queue |
| 211 | Steps 43–52 are inside 3 m; at step 52 the model emits forward, forward, STOP; step 53 leaves, step 55 stops | Re-observe or check completion between actions near a suspected endpoint |
| 495 | Closest distance 3.010723 m at step 37; never enters the success radius | Improve fine stopping/target localization while retaining the 3 m evaluation rule |
| 1121 | A multi-stair instruction is not executed as an ascent; maximum height increase is 0 m | Track ordered route subgoals and explicitly verify stair completion |
| 730 | The path ascends into a gym-like area while the task target is a kitchen; goal distance worsens | Test floor/branch and instruction-subgoal grounding |
| 47 | The ending view contains a mirror, but the goal remains 12.26 m away | Verify the correct landmark instance in the context of the instructed route |
| 1590 | Distance grows from the first forward action, from 9.69 to 17.93 m | Inspect initial-direction interpretation and early route verification |
| 530 / 1604 | Ends inside 3 m at the action limit without STOP; 465 / 291 low-motion attempts in the longest segment | Separate completion recognition from stall recovery; distance is unavailable to the policy |

These hypotheses are not confirmed causes or tested fixes. The video source is the 20-episode pilot, whose corresponding trajectories and metrics match the full run. No full-run video was recorded.

## Recommended experiment sequence

1. **Stagnation and action-queue recovery.** Compare a fixed action chunk with a policy-visible motion/change trigger that interrupts the queue and requests a fresh observation or recovery action. Measure recovered failures, newly broken successes, false triggers, time in stagnation, inference calls, SR and SPL. Adding depth or odometry changes the sensor setting and must be labeled.
2. **Route completion and STOP verification.** Test an ordered subgoal record and a candidate-STOP verification step using RGB/instruction/history only. Separate missed stopping opportunities from stopping near the wrong object or in the wrong room. Measure both failed entries and false STOPs on success controls. Ground-truth goal distances must remain diagnostic labels only.
3. **Memory and route grounding.** Isolate one memory change at a time, such as subgoal history or a revisit cue. Compare against the same frozen baseline and account for intentional backtracking. The reviewed stairs, wrong-branch and object-instance cases provide qualitative checks; full results determine whether they generalize.

Develop prompts, thresholds and model changes on **separate development data**. Because this `val_unseen` set is now inspected in detail, it is a diagnostic baseline rather than an untouched final holdout. Use paired episode comparisons, report uncertainty at the scene level (11 scenes), and reserve appropriate independent data for final generalization claims. Do not report scores on a selected set of recovered failures as whole-benchmark gains. Training requires additional data and a resource audit; the existing deployment verifies frozen-model inference.

## Reproduction and evidence identity

Run the CPU analysis in the installed optional Habitat environment. Use a new output directory and a new public-export path: the script refuses to overwrite either.

```bash
source scripts/activate.sh
python scripts/analyze_r2r_failures.py \
  --runtime-root "$VLN_RUNTIME_ROOT" \
  --run-dir "$VLN_RUNTIME_ROOT/outputs/r2r_baseline_20260916_full" \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/r2r_failure_analysis_repeat" \
  --public-output .local/failure_modes_repeat.json
```

The recorded run took **10.54 seconds** on CPU. The tool verifies the full manifest, merged/rank-record equality, source identities, original starts, original navmesh hashes, trace action queues, and all recomputed metrics before summarizing. It creates no simulator, replacement navmesh, or model run. Full private results are in the external runtime directory under `outputs/r2r_failure_analysis_20260917/`; those are not public repository paths.

The public JSON records the configuration fingerprint, source-file hashes, annotation hash, original navmesh hashes, and analysis/helper script hashes. The report fingerprint is `a93c25c702026b56c25424980b1cf828e61b0b72ee951982879949b43d3fd265`. These hashes allow members with authorized raw-asset access to check that they are analyzing the same run. They do not substitute for access to the raw evidence.
