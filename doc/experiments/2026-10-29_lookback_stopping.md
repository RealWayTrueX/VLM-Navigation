# Experiment: look-back stopping on the frozen StreamVLN (follow-up to the stop verifier)

English | [简体中文](2026-10-29_lookback_stopping.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-29 (Asia/Dubai)
- Experiment IDs: `SV2-dev` (development on all of val-seen), `SV2-R`, `SV2-E` and `SV2-L` (full runs); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md)
- Category: `comparison` (method against the baseline)
- Status: **complete for val-unseen: every look-back variant null** (2026-10-30 10:55). On val-unseen (offline, with returns executed in the simulator): R(1.0) −0.16, E(0.1) −0.22, learned correction −0.49, hidden-state probe −0.16 points, all CIs including 0. On val-seen the 1 m retreat gains +3.73 points online (online check passed). Three SV2 jobs (E online check, L runs) remain held. Extension 4 (probe gate, online, all of val-unseen): +0.60 points [0.00, +1.20], p = 0.07, not an improvement by the rule (2026-10-31 06:10). **Extension 5 (probe gate and collision recovery, online, all of val-unseen): SR 59.11, +2.72 points [+1.74, +3.70], p = 2.9 × 10⁻⁹, an improvement by the rule** (2026-10-31 06:41). Extension 5b (up to three rejections): +2.56 points, −0.16 against extension 5, so the final system keeps extension 5's configuration (2026-10-31 07:07). Extension 6 (warm-up) stopped by its futility rule: −20.23 points on third a (2026-10-31 07:12). Extension 7 running
- Review status: draft
- Background: the [stop verifier](2026-10-28_stop_verifier.md) did not change SR on val-unseen. On 2026-10-29 the user asked for a way to raise SR
- Maintenance: protocol below written before any SV2 development run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.

## Question and protocol fixed in advance

**Question.** Can a training-free change of *where* the frozen StreamVLN stops raise SR on R2R-CE val-unseen against M1? The changes considered are: going back a short way along its own path at its final stop; stopping as soon as its own STOP probability rises; and going back to an earlier view that the frozen judge picks among keyframes thinned by V-JEPA 2.1.

**Why this mechanism (an exploratory look, written down as such).** After the stop-verifier full runs, the gate-off development run `sv_dev_none` (121 val-seen episodes) was examined with per-step geodesic distances from the navmesh:

- 13 of its 30 failures had been inside the 3 m goal circle. 11 of these 13 stopped 2–12 steps after they last left it, 3.0–4.8 m from the goal, and each had a keyframe inside the circle.
- Scored offline, going back 0.75–1.0 m along the path would have turned 6 failures into successes and 1 success into a failure. Going back 2 m or more gained nothing.
- Stopping at the first decision where the navigator's STOP probability exceeds 0.1–0.2 would have gained 4–5 episodes and lost 1–2.

These numbers chose the mechanism, not its settings. The settings are chosen below on all of val-seen, which contains these 121 episodes. In M1, 134 val-unseen episodes stopped outside the goal circle after being inside it (7.3 points). The stop verifier could not help them, because a rejected stop sends the agent onward.

### Compared systems (same frozen StreamVLN, episodes, seeds and hardware as M1)

| ID | System | Acts at |
| --- | --- | --- |
| B | Baseline, gate off | HPC-M1, not rerun |
| R | Retreat: go back d metres along the own path, then stop | the executed STOP |
| E | Early stop: stop at the first decision whose STOP probability exceeds θ | every decision call |
| L | Judge-chosen look-back: go back to an earlier keyframe if the judge picks it in both presentation orders | the executed STOP |

### Fixed design

- **R.** At the executed STOP at step T, the target is the latest earlier step t whose path length to the stop, summed over the agent's own pose record, is at least d. The agent returns to the pose of step t (see "Return") and stops. If the whole path is shorter than d, the agent stops where it is.
- **E.** At every navigator decision call, if the probability of STOP as the chunk's first action exceeds θ, the agent stops at that step instead of executing the chunk. The probability is the one the evaluator already records (`decision_logprobs.action_at_first_action`); decoding is unchanged.
- **L.** At the executed STOP at step T, the candidates are the current view and the keyframes (the views at earlier decision calls, as in the stop verifier) whose path length to the stop is at most W. Earlier keyframes are taken latest first. A keyframe is dropped if its V-JEPA 2.1 cosine similarity to the current view or to a kept keyframe exceeds 0.90 (encoder and embedding as in the stop verifier). At most the 3 latest kept keyframes stay. If none remains, the agent stops where it is. Otherwise the judge (Qwen2.5-VL-7B, as in the stop verifier) gets the instruction and the views labelled A, B, … in time order. It answers which view best matches the place where the instruction tells the robot to stop (prompt `lb-prompts-v1`, a JSON answer with one letter). A second call shows the same views in reverse time order, with the letters reassigned. If both calls name the same earlier view, the agent returns to its pose and stops there. Otherwise, or if either answer cannot be parsed, it stops where it is.
- **Return.** The agent turns around in place (12 left turns of 15°). It then replays its own actions from step T back to step t in reverse order, with left and right swapped and forward kept, and stops. A forward action whose recorded displacement was below 2.5 cm (blocked) is skipped. Only the agent's own action and pose record is used, the poses the navigator already receives. No map, goal or simulator state is used. If the return does not fit into the 500-step limit, the agent stops where it is.
- **Evaluation-side record.** For analysis only, the evaluator records the true geodesic distance to the goal where look-back acts (the executed STOP, or the early stop) and at the landing pose of a return. The distance at the target pose, which is a pose the agent recorded, comes from the navmesh, as in the offline scoring. None of these reaches the agent or the judge.

### Development (fixed before any SV2 development run)

- **Episodes.** All 778 val-seen episodes in 53 scenes, in numeric order (`prepare_sv2_dev.py`, manifest `sv2_dev.json` `c04373b8…`, annotation `7fc94841…` as in the stop verifier). The gate-off run `sv2_dev_none` uses patch v6 with the gate off and the M1 layout.
- **Offline scoring for R and E.** Both are scored on `sv2_dev_none`. An early stop truncates the recorded trajectory, so its outcome is exact. A return is scored by the geodesic distance at the target pose; the online check below tests that the agent really lands there.
- **L online.** L needs the judge's answers, so it runs online on val-seen, once per window.
- **Tuned, with these candidates only:** d ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} m; θ ∈ {0.05, 0.1, 0.15, 0.2, 0.3}; W ∈ {1.0, 2.0} m.
- **Criterion.** In each family the candidate with the highest ΔSR against `sv2_dev_none` wins. Ties go to the smaller intervention (smaller d, larger θ, smaller W). The primary system X* is the family winner with the highest ΔSR. Ties go to E, then R, then L, so a system without the judge is preferred.
- **Online check before any full run.** The R and E winners run online on val-seen. Three conditions must hold. In every episode, the actions before the first intervention equal `sv2_dev_none`'s. At least 95% of returns land within 0.25 m of the target pose. The online ΔSR is within 0.5 points of the offline estimate. If any condition fails, no full run starts until this record is amended.

### Full evaluation

- Each family winner runs on all 1,839 val-unseen episodes, three runs in all. The layout is M1's: one H200 and three navigator processes, with the judge service on the same GPU for L. Every run is paired episode by episode with M1.
- Determinism check: in every episode the actions before the first intervention equal M1's.

### Endpoints and interpretation

- **Primary:** ΔSR(X* − B), with the paired 95% bootstrap CI over episodes (2,000 resamples, seed 20261028), the CI clustered by scene, and exact McNemar.
- **Secondary:** ΔSR of the other two family winners against B; ΔSPL (a return adds path, an early stop removes some); episodes changed, gained and lost; return length, extra steps and landing error; for L, the agreement of the two calls and the judge's seconds per episode.
- **Improvement** is claimed only if the CI lower bound of ΔSR(X* − B) is above 0 and McNemar p < 0.05. Otherwise the result is reported as null.
- **Bound.** R and L return to poses the agent visited, and E stops earlier on the same path. A failed episode can therefore only become a success if the agent was inside the goal circle at some step: in M1 these are the 134 episodes that stopped outside it, plus the few that hit the step limit after entering. All three systems can also turn successes into failures.

### Settings chosen in development: R and E (2026-10-29 22:12, before any full run)

`analyze_lookback.py --offline --select` on `sv2_dev_none` (report `analysis_checks/sv2_dev_offline_20261029T221016.json` in the look-back root; the script ran a second time at 22:10:46 by mistake, with a byte-identical report):

- **R: d = 1.0 m**, ΔSR +3.73 points, the highest of the six distances (0.75 m: +3.60).
- **E: θ = 0.1**, ΔSR +0.64 points, the highest of the five thresholds.
- **Primary so far: R.** X* is fixed once the two L runs are scored; L must exceed +3.73 points to replace R.
- The online checks of both winners were submitted at 22:13 (`sv2_dev_retreat_d10`, job 1516100; `sv2_dev_early_t01`, job 1516101).

### Extension: a stronger judge on top of R (added 2026-10-29 22:45, after the R and E development results)

At 22:13 the user asked for a clearly larger improvement over the baseline and allowed weak modules to be replaced by stronger ones. This extension was designed after the R and E development scores were known. It is developed on val-seen only, and its val-unseen test below runs once.

- **Why.** On val-seen, 64 failures had been inside the goal radius (8.23 points). R(1.0) recovers 37 of them and loses 8 successes. A judge that always picked a view inside the radius, among staying, the R target and keyframes within 3 m of path, would recover 24 more and lose none (+6.81 points in all; within 2 m: +5.53). Judge-free rules that return to the keyframe with the highest STOP probability within W reach at most +2.57 points. The remaining headroom therefore needs a judge that tells the views apart (`analysis_checks/sv2_headroom_20261029.txt`).
- **System RJ(W).** At the executed STOP the judge sees the stop view, the view at the R target (1.0 m back) and up to 2 earlier keyframes within W metres of path, each at least 0.75 m further back than the previous candidate. The views are shown in time order with the look-back prompt `lb-prompts-v1`, then in reverse order. If both answers name the same view, the agent goes there (it stays if that is the stop view). Otherwise it returns to the R target, as R does.
- **System LJ(W)**, for comparison with L: the stop view and up to 3 keyframes within W, spaced by path length (at least 0.5 m before the stop and 0.75 m apart) instead of by V-JEPA similarity. Default: stay.
- **Judges.** Qwen2.5-VL-7B-Instruct (the stop verifier's judge) and Qwen3.5-27B (February 2026, Apache-2.0, revision `fc05dae…`), in non-thinking mode, greedy, with the 640×480 views unresized. Qwen3.5-9B (revision `c202236…`) is downloaded as a fallback in case 27B is too slow on CPU. Own environment with Transformers 5.22 (`/dpc/kuin0164/fangming/judge35`).
- **Development (offline).** On `sv2_dev_none`, the candidate views are rendered at the recorded poses on CPU nodes (Mesa llvmpipe). The online frames come from the GPU renderer, so pixels can differ slightly; this is measured on the stop views against the judge thumbnails saved by the stop-verifier runs. The judge answers offline. The outcome is the navmesh distance at the chosen pose, as in R's offline scoring; the online check of R tests that a return lands on its target. Variants: RJ(2), RJ(3), LJ(2) and LJ(3) for each judge.
- **Choice.** The variant with the highest development ΔSR. It replaces R as the system tested only if it exceeds R(1.0)'s +3.73 points. Ties go to the smaller judge, then to the smaller W.
- **Test.** The chosen system runs once on all 1,839 val-unseen episodes against M1, with the endpoints and the improvement rule of the main protocol. It runs online if a GPU is available in time (this needs a patch v8 with RJ). Otherwise it is scored offline on M1's recorded trajectories with the same renderer and judge, and reported as offline.
- **Caveats, stated in advance.** The variants were chosen after the R and E results, and picking the best of 8 on the development episodes inflates its development estimate. The val-unseen test runs once and is not affected by this.

### Val-unseen scores offline while the GPU queue is blocked (amended 2026-10-29 22:50, before any val-unseen look-back score)

At 22:45 every usable H200 was allocated, and five higher-priority 1–2-CPU jobs of other users waited for the next free one, so the online checks and full runs may not start for many hours. They stay queued. In addition, the val-unseen outcome of R(1.0) and of the extension's chosen system is scored offline on M1's recorded trajectories, once that choice is fixed: R from the navmesh distance at its target pose, the judge systems on the same CPU-rendered views and with the same scoring as in development. These scores are reported as offline. When the online runs finish, they are reported next to them, with the online-against-offline difference. The offline scores rest on three checks: the actions before an intervention are deterministic (121 of 121 episodes identical with 3 and 12 CPUs), the CPU renders match the GPU frames (PSNR median 44.6 dB), and a return lands on its target pose (CPU replay harness; the online check of R measures this on val-seen).

### Extension 2: a learned stop correction (user decision 2026-10-29 23:40, fixed before any of its runs)

After the null val-unseen result of R, the user chose to allow a small amount of training. The navigator stays frozen; a small model is trained to choose where the episode ends. This was designed after the val-unseen result of R, so its test is a cross-validation over unseen houses, not the pre-registered split.

- **Task.** At the executed STOP, choose among the candidates already rendered and simulated: stay, the R target and the keyframes within 3 m of path (5.7 per episode on average). With perfect choices this would add 4.51 points on val-unseen (83 failures) and 6.81 on val-seen.
- **Model.** One classifier over (episode, candidate) rows predicts the probability that the candidate's landing pose is within 3 m of the goal: scikit-learn `HistGradientBoostingClassifier` (max depth 3, learning rate 0.05, at most 300 iterations, L2 1.0, early stopping on 15% of the training rows, seed 0).
- **Policy.** Move to the candidate with the highest predicted probability if it exceeds the probability of staying by a margin m; otherwise stay. m is chosen from {0, 0.05, 0.1, 0.2, 0.3} by house-wise inner cross-validation on the training data (highest ΔSR; ties to the larger m).
- **Features**, per candidate: path length back to it and steps back, whether it is the stop or the R target; SigLIP 2 (`google/siglip2-so400m-patch14-384`) cosine of its view with the whole instruction and with the instruction's last sentence, the same minus the episode's maximum, and the cosine of its view with the stop view; the navigator's first-action STOP probability at the latest decision call at or before it and the maximum within 1 m of path around it (v6 traces: `sv2_dev_none` for val-seen, `sv_full_v6_recent` for val-unseen, whose actions equal M1's up to the stop); per episode, the path length, the number of steps and of candidates. No feature uses the goal.
- **Training and test.** Training rows: all val-seen episodes that ended with STOP, plus the val-unseen houses not held out. Test: leave one house out over the 11 val-unseen houses; the held-out outcomes of all 11 folds are combined and paired with M1 over all 1,839 episodes, with the endpoints and the improvement rule of the main protocol. Landing poses from habitat-sim as before.
- **Caveats, stated in advance.** Designed after the R test; the 11 val-unseen houses are both training and test data across folds (never within one fold). The result answers whether a correction learned in other houses helps in a new house.

### Extension 3: a probe on the navigator's hidden states (user request 2026-10-30 00:30; fixed before any probe data)

The user asked for a method that improves the result, not an analysis. The external signals above (views, image–text similarity, the STOP probability) did not tell the agent where the goal was; this extension reads the navigator's own state.

- **Data.** Patch v8 re-runs M1's setting on val-unseen in three thirds (`probe_m1_a`, `_b`, `_c`: every third episode in M1's order, 613 each, all 11 houses; one H200, three navigator processes, 3 CPUs). At every decision call it keeps the hidden state of the forward pass that generated the first action token, at decoder layers 12, 18, 24 and 28 (float16). Determinism check: every episode's actions must equal M1's.
- **Label.** Whether the decision pose lies within 3 m (geodesic) of the goal.
- **Probe.** Logistic regression (scikit-learn, L2) on the standardized hidden state of one layer, reduced by PCA to 256 dimensions. The layer and C ∈ {0.01, 0.1, 1} are chosen by house-wise inner cross-validation (log loss).
- **Policies**, scored on the recorded trajectory (the actions before an intervention equal M1's), with returns executed in habitat-sim:
  - P-E: stop at the first decision call before the executed STOP whose probe probability exceeds θ.
  - P-L: at the executed STOP, go to the keyframe within 3 m of path with the highest probe probability if it exceeds the probability at the stop by a margin m; otherwise stay.
  - P-EL: P-E, and P-L at the executed STOP if P-E did not act.
  θ ∈ {0.5, 0.6, 0.7, 0.8, 0.9} and m ∈ {0, 0.1, 0.2, 0.3}. The family and its parameter are chosen together by house-wise inner cross-validation (highest ΔSR; ties to the smaller intervention: larger θ or m, then P-E over P-L over P-EL), so the test outcome is one number.
- **Test.** Leave one val-unseen house out (11 folds), as in extension 2. The held-out outcomes are combined and paired with M1 over all 1,839 episodes, with the endpoints and the improvement rule of the main protocol.
- **Caveats.** Designed after the results above. Its cost is one GPU re-run of the baseline, which is also an online determinism check of M1.
- **Contingency (added 2026-10-30 02:50, before any probe analysis).** If `probe_m1_b` and `probe_m1_c` have not both finished by 06:00, the probe is analysed on the thirds that have finished; the test then pairs only their episodes with M1, and the record states which thirds were used. Third a finished at 02:43: 613 of 613 episodes, every action sequence equal to M1's, 613 hidden-state files.
- **Amended 02:55, before any probe analysis.** The scheduler expects `probe_m1_b` and `_c` to start at about 17:00, so the probe is analysed now on third a (613 episodes), as a preliminary result. When b and c finish, the same procedure on all three thirds gives the final result; both are reported. A blind engineering run of `probe_lookback.py` on third a (job 1516792: exit 0 in 292 s, 11 folds; outcome lines discarded) preceded this.

### Extension 4: the stop verifier with the probe as its judge (user request to optimize the method; fixed 2026-10-30 11:00, before any of its runs)

The stop verifier failed because its judge could not tell wrong stops from correct ones. The hidden-state probe can (AUROC 0.716 at the executed STOP against 0.54 for the navigator's STOP probability). This extension puts the probe in the verifier's place and tests it online, because a rejected stop changes the trajectory.

- **Probe per house.** For each val-unseen house, the probe (layer 28, standardize, PCA 256, L2 logistic regression with C 0.01) is fitted on the decision calls of the other ten houses (all three probe thirds) and folded into one linear map on the 3,584-dimensional hidden state. Its threshold τ is the score below which 2% of the correct stops of those ten houses fall. An episode uses its own house's probe, so no episode is scored by a probe that saw its house.
- **Gate (patch v9, mode `probe`).** At a proposed STOP, the score of the decision call that proposed it is compared with τ; below it, the stop is rejected as in the stop verifier: the navigator's most probable movement action is executed instead, STOP is masked for the next 16 steps, at most one rejection per episode (N 16, R 1, as chosen for the stop verifier). While STOP is masked, the agent stops at the first decision call whose score exceeds 0.9.
- **Test.** One online run on all 1,839 val-unseen episodes (three thirds, M1's layout, 3 CPUs per job), paired with M1, with the endpoints and the improvement rule of the main protocol. Determinism check: actions before the first rejection equal M1's.
- **Expectation, stated in advance.** On third a the threshold would reject about 21% of the wrong stops and 3% of the correct ones; the stop-verifier runs found that about one in four to one in nine rejected wrong stops later succeeds, so a gain of about 0.2–1.4 points is plausible and a null result is possible.
- **Amended 2026-10-30 21:05, before third c ran.** Thirds a and b show that the gate's first rejection is predicted exactly by the probe runs' saved hidden states: the episodes with a rejection are the episodes whose executed stop in M1 scores below τ (48 of 613 and 65 of 613, the same episodes in both thirds), the online and offline scores of the first proposed stop agree to 4 × 10⁻⁷ (closest stop to τ: 1.1 × 10⁻⁵), and every episode without a rejection repeats M1's actions. The scheduler puts the full third c at about 11-01 01:30 behind higher-priority jobs, so third c runs on its 61 predicted rejections only (`pgate_m1_c_rej`, manifest `pgate_c_rejected.json` written by `scripts/subset_manifest.py`, sha256 `5f028558…`); its other 552 episodes keep M1's outcome, as they would in the full run. The analysis and the determinism check are unchanged.

### Extension 5: collision recovery added to the probe gate (user request to improve the result; fixed 2026-10-30 21:20, before any of its runs)

Thirds a and b of extension 4 showed that the gate's gain is limited by what follows a rejection: the rejected wrong stops lie a median 10 m from the goal (the agent took a wrong route), and only 14 of 97 later succeeded. The baseline's own records point to a separate failure that no stop decision can fix. 88 of the 1,839 val-unseen episodes of M1 end at the step limit, all failures. In 81 of them the agent made eight or more forward moves in a row that did not move it (median 425 blocked forward moves per episode), first at a median step 46 and a median 8 m from the goal. The evaluator lets the agent slide along obstacles (`allow_sliding` true), so a forward move leaves it in place only when it pushes straight into an obstacle or into a corner, and the navigator, seeing the same view, keeps proposing forward moves (P(↑) up to 1.0) or turns back and forth in place. (Corrected 21:27, before any run of this extension started: the first version said that R2R-CE does not slide. `collision_recovery.py` repeats that remark in its docstring; it is corrected after the runs, because the module's hash is in their fingerprint.) The other memory variants of the navigator get stuck in most of the same episodes (52–72 of the 88).

- **Collision recovery (patch v10, `--recovery escape`, `collision_recovery.py`).** The agent's own pose record counts forward moves that moved it less than 2.5 cm; turns in between keep the count, and a forward move that moves ends it. At a decision call where the count has reached K = 4 and the navigator's chunk again contains a forward move (and does not start with STOP), the chunk is replaced by two turns of 15° and two forward moves (an escape), cut at the next step of the 4-step decision grid. The turn side is the one the navigator prefers as the chunk's first action (left on a tie). It is kept until a forward move succeeds, so that repeated escapes turn further (30°, 60°, 90°, …) instead of back. Nothing else changes: the navigator's context keeps its own reply, as with the gate's rejections, and the goal is never used.
- **System tested.** The probe gate exactly as in extension 4 (per-house probe and τ, N 16, R 1, high threshold 0.9) together with collision recovery.
- **Episodes run.** Up to its first intervention (a rejected stop or an escape) the system takes M1's actions, so only episodes in which the gate rejects M1's executed stop (174, predicted exactly as in the extension 4 amendment) or in which M1 made K blocked forward moves in a row (139, among them all 88 step-limit episodes and 24 successes) can change. These 297 episodes run online (`rec_m1_a`, `_b`, `_c`: 89, 111 and 97 episodes of the three thirds, manifests `rec_a/b/c.json` from `subset_manifest.py --rejected-by --stuck-in`; M1's layout, 3 CPUs per job). The other 1,542 episodes keep M1's outcome. Determinism check: the actions before the first intervention equal M1's.
- **Test.** Paired with M1 over all 1,839 episodes, with the endpoints and the improvement rule of the main protocol (`analyze_probe_gate.py`). Secondary: the change against the probe gate alone (extension 4), that is, the share of the result that comes from the recovery.
- **Caveats.** Designed after examining M1's failures on val-unseen (its step-limit episodes) and after thirds a and b of extension 4. No outcome of any recovery run was seen, and K, the escape and the side rule were fixed without tuning.
- **Expectation, stated in advance.** Of the 139 episodes with a trigger, 115 failed in M1. If an escape frees the agent and the navigator then reaches the goal in 15–30% of them, at a cost of 10–20% of the 24 successes, recovery adds about 0.7–1.8 points to the gate's. A null result is possible if the navigator turns back into the obstacle after each escape.

### Extension 5b: up to three rejections (user request to keep improving; fixed 2026-10-30 21:55, before any run of extensions 5 or 5b)

In thirds a and b of extension 4, the second stop after a rejection was again wrong in most episodes, and the probe scored most of those wrong second stops below τ (19 of 35 in third a) but only 1 of 13 correct ones. The gate's limit of one rejection per episode therefore leaves recoverable episodes on the table.

- **System tested.** Extension 5 with at most three rejections per episode (`--gate-max-rejections 3`); everything else unchanged.
- **Episodes run.** Only episodes with a first rejection can differ from extension 5, so the 174 predicted rejections run (`rec3_m1_a`, `_b`, `_c`: 48, 65 and 61 episodes, manifests `rej_a/b/c.json`, the same episodes as the extension 4 subsets); the other episodes take extension 5's outcome (its stuck episodes) or M1's.
- **Test.** As extension 5, against M1 over all 1,839 episodes; secondary: against extension 5.
- **Expectation, stated in advance.** About 0.2–0.6 points over extension 5; a null result is possible.

### Extension 6: a full turn in place before the first decision (user request to keep improving; fixed 2026-10-30 22:00, before any of its runs)

M1's route errors (580 wrong stops that never came within 3 m of the goal, 31.5 points of SR) often start in the wrong direction. By the sixth decision call, 208 of them were at least 0.5 m further from the goal than at the start, against 68 of the 1,037 successes. Over all episodes, SR is 64% when the start heading is within 30° of the reference path's first direction and 52% when it is 120° or more off. Among the 67 episodes whose start heading is at least 60° off and in which the navigator made at most three turns in its first 12 actions, SR is 6%. The navigator chooses its first moves from a single view of the start room. Neither its hidden state (held-out AUROC 0.67–0.73 for "moving away" at decision calls 2 and 4) nor a path-length prior from the instruction (R² 0.04) flags these starts reliably, so this extension changes what the navigator sees instead.

- **Warm-up (patch v11, `--warmup spin`, `warmup.py`).** Before the navigator's first decision the agent turns left 24 times (a full turn), then left 4 times and right 4 times, 32 actions that end at the start heading. The navigator is not asked during these steps. At step 32 it starts its first session by the upstream memory rule, so its eight memory frames (steps 0, 4, …, 28) show the start position from six headings 60° apart, and its first decision sees the whole start room. Because the agent ends at the start heading, instructions that begin with a relative turn ("turn around", "turn left") keep their meaning. The turns add no path length and count toward the 500-step limit.
- **System tested.** M1 with the warm-up, without the gate or the recovery, so that its effect is measured alone.
- **Test, sequential.** Every episode changes, so the full split runs, third a first (`spin_m1_a`, 613 episodes, M1's layout). If ΔSR on third a is below −1 point, the extension stops there as a loss; otherwise thirds b and c run, and the test is all 1,839 episodes paired with M1, with the endpoints and the improvement rule of the main protocol. Check: the first 32 actions of every episode are the warm-up.
- **Caveats.** Designed after examining M1's failures on val-unseen. Memory content strongly affects this navigator (in the G1 memory probe, replacing the memory frames with black frames lowered SR to 38%), and a pure rotation is unlike the travel it saw in training, so a loss is possible.
- **Expectation, stated in advance.** Uncertain in sign: a gain of about 1–3 points if the panoramic memory repairs part of the wrong starts, a loss if the unusual memory disturbs later decisions.
- **Amended 2026-10-31 00:27, before any run of this extension started.** The scheduler places our jobs about a day ahead, so thirds b and c are submitted now (`spin_m1_b`, `spin_m1_c`) instead of after third a. Their outcomes are read only if third a passes the rule above; otherwise they are cancelled, or discarded unread if they already ran.

### Extension 7: a mirror ensemble at every decision (user request to combine methods and raise SR; fixed 2026-10-31 00:22, before any of its runs)

The memory ladder of the HPC record shows how much the frozen navigator's outcome depends on small changes of its input. Re-selecting the memory frames along the true route (`oracle`) leaves SR about where it was (55.41 against 56.39) but turns 108 failures into successes and 126 successes into failures. VLN methods average out such variance with ensembles of agents (EnvEdit, for example, ensembles agents trained on edited environments). Test-time augmentation gets a second opinion from the same model instead. Indoor scenes have no preferred handedness, so the same episode mirrored left to right, with left and right swapped in the instruction, is as valid a navigation problem as the original.

- **Mirror ensemble (patch v12, `--ensemble mirror`, `mirror_ensemble.py`).** At every decision call the navigator is asked twice: as usual, and in the mirrored world. There every image of the call (memory frames and current frame) is flipped left to right, and the words left and right are swapped in the instruction. "Right" after stop, wait, are or is ("stop right there") and "left" after just, have, has or had ("the door you just left") keep their word: 32 of the 2,578 occurrences in val-unseen. The pinned encoder reads only the images, so depth, pose and intrinsics are passed unchanged. The mirrored reply is mapped back, with TURN LEFT and TURN RIGHT exchanged.
- **Which reply runs.** If both replies start with the same action, the usual reply is executed. Otherwise the reply whose first action has the higher mean probability over the two calls is executed, the usual one on a tie. The probabilities are those at the first action, as the evaluator records them.
- **Conversations.** Each world keeps its own conversation (the model's per-env input cache and its generation cache). After each call both continue from the executed reply: the other world's reply is cut from its generation cache and replaced by the executed one, mirrored for the mirrored world. So the navigator never sees a reply it did not act on. The goal is never used.
- **System tested.** M1 with the mirror ensemble alone, without the gate, the recovery or the warm-up.
- **Test, sequential, as for extension 6.** Every episode can change, so the full split runs, third a first (`ens_m1_a`, 613 episodes, M1's layout). If ΔSR on third a is below −1 point, the extension stops there. Otherwise thirds b and c run, and the test is all 1,839 episodes paired with M1, with the endpoints and the improvement rule of the main protocol.
- **Check.** In every episode the actions before the first executed mirrored reply equal M1's. The mirrored call adds about a third to an episode's time, since inference takes 33% of M1's episode time.
- **Caveats.** The navigator was not trained on mirrored scenes. The mirrored call alone may be weaker than the usual one, and an ensemble with a weaker member can lose. Swapping words cannot mirror every instruction ("the rightmost door" stays). The design was chosen after examining M1's failures, without tuning.
- **Expectation, stated in advance.** A gain of about 1–3 points if the errors of the two worlds are partly independent. A loss is possible if the mirrored call is clearly weaker.
- **Next.** The final system combines the components of extensions 4–7 that raise SR and runs on all 1,839 episodes.
- **Amended 2026-10-31 00:27, before any run of this extension started.** As for extension 6, thirds b and c are submitted together with third a (`ens_m1_b`, `ens_m1_c`). Their outcomes are read only if third a passes the rule above; otherwise they are cancelled, or discarded unread if they already ran.
- **Amended 2026-10-31 06:08, after a technical failure and before any outcome of this extension was used.** `ens_m1_a` (job 1520875, patch v12) stopped 2.5 minutes after it started. All three processes ended with a `TypeError` when the mirrored world's reply was cut from the generation cache of a session's first call (episodes 76 and 262 at step 0, episode 16 at step 32). At that call Transformers 4.45.1 returns the legacy tuple with a pair for every decoder layer of the configuration. StreamVLN's `config.json` names 32 layers in a leftover `text_config` while its model has 28, so four pairs are empty lists, which v12's cut did not expect. Later calls of a session return a `DynamicCache`, and these were cut correctly. Patch v13 (`9c9b504`) keeps the empty pairs and changes nothing else. The replay model now returns such a tuple at every session's first call; with it the replay tests fail on v12 with the same `TypeError` and pass on v13. One episode had completed; its outcome appeared in the run summary printed while the error was read and is not used. `ens_m1_b` and `_c` (jobs 1520876 and 1520877, still pending, same code) were cancelled, the attempt was moved to `outputs/attempts/ens_m1_a_1520875`, and the three thirds are resubmitted on a v13 checkout under the same rules.
- **Amended 2026-10-31 06:31, before any outcome of this extension was read.** On the first 27 episodes of `ens_m1_a` that M1 also ran, the ensemble takes 1.92 times M1's episode time, not the third more expected. That puts third a at about 2.5 hours per process, the job's limit. A resume job (job 1521023: same arguments with `--resume`, started after job 1521013 ends) completes any episodes left; resuming skips completed episodes and requires an unchanged fingerprint. Thirds b and c were resubmitted with a 3.5-hour limit (jobs 1521024 and 1521025); the jobs of 06:09 (1521014 and 1521015) were cancelled before they started.

### Final system: the components that raise SR, together (fixed 2026-10-31 06:31, before any outcome of extensions 5–7 was read)

The final system is M1 with the components of extensions 4–7 that raise SR on their own tests. Each rule uses the point estimate of ΔSR against M1 over all 1,839 val-unseen episodes.

- **Stop gate and recovery.** Of the three configurations on M1 (the probe gate alone, extension 4; with collision recovery, extension 5; with recovery and up to three rejections, extension 5b), the one with the highest ΔSR; on a tie, the earlier one (4, then 5, then 5b). All three keep the gate, whose test gave a positive point estimate (+0.60 points).
- **Warm-up (extension 6) and mirror ensemble (extension 7).** Each is included if it passes the futility rule on third a and its ΔSR over all 1,839 episodes is above 0.
- **No further run without them.** If neither is included, the final system is the chosen configuration on M1, whose test is already exact over all episodes.
- **Otherwise one full run** on all 1,839 episodes (`fin_m1_a/b/c`, v13 checkout, M1's layout, 3 CPUs per job, 4-hour limit), with the probe file and gate settings of extension 4 and recovery K 4. It is paired with M1, with the endpoints and the improvement rule of the main protocol. Checks: with the warm-up, the first 32 actions of every episode are the warm-up; without it, the actions before the first intervention equal M1's. Secondary: the final system against its components' own tests.
- **Timing.** To save a round of the queue, the final run is submitted once the third-a rules of extensions 6 and 7 are known, with the configuration chosen by then and the components that passed their third-a rule. It is read only if the full tests select exactly these components and this configuration; otherwise it is cancelled, or discarded unread, and the final system is run again.
- **Caveat.** The components are selected on the same val-unseen episodes on which the final system is tested, so its ΔSR is optimistic by the selection. The selection is limited to these rules; nothing else is tuned.

## Reproducible setup

- The gate-off baseline `sv2_dev_none` runs in the stop verifier's checkout `VLM-Navigation-verifier` with runtime root `vln-runtime-verifier` (patch v6). Patch v7 of the evaluator adds R, E and L, and the service adds the look-back prompt. It runs in its own checkout `VLM-Navigation-lookback` with runtime root `vln-runtime-lookback` (amended 2026-10-29 15:20, before any SV2 result; engineering only). That root is built like the verifier root: env, weights, data, Habitat config, model records and manifests are shared through symlinks (`sv2_dev.json` links to the verifier root's file), and only the patched StreamVLN checkout is its own. This lets v7 runs queue while the v6 baseline waits, and keeps the verifier checkout at v6 for the stop-verifier record. With all three modes off, v7 must reproduce v6, which the CPU replay harness checks. The comparability check of the analysis compares annotation, Habitat config, model files, GPU type and the navigation parameters, not source files, so v7 runs pair with the v6 baseline and with M1 (patch v4).
- Data: the other 47 val-seen scenes are downloaded with the official script into a staging folder (`mp3d-staging-sv2`), then moved into the shared scene folder. No existing file changes. The val-unseen runs hash only their own annotation and scenes.

## Run log

| Time (2026-10-29) | Step | Record |
| --- | --- | --- |
| 10:30–10:47 | Exploratory look at `sv_dev_none` after the stop-verifier full runs: per-step geodesic distances from the navmesh, the overshoot pattern and the offline retreat and early-stop scores under "Why this mechanism". Scratch analysis, not used to choose settings | `analysis_checks/wb_opportunity_sv_dev_none.json` |
| 10:48 | Development manifest written: all 778 val-seen episodes in 53 scenes (`prepare_sv2_dev.py` at `f6d2a63`). Download of the 47 missing scenes started | `configs/manifests/sv2_dev.json`; `mp3d-staging-sv2/download.log` |
| 11:09 | The 47 scenes downloaded (3.5 GB in 18 minutes, no error) and moved into the shared scene folder, which now holds 64 scenes. Preflight of `sv2_dev.json` passed (778 episodes). Gate-off run `sv2_dev_none` submitted with patch v6, the M1 layout and a 4-hour limit | job 1514688 |
| 11:10–11:18 | Patch v7 written (`81e500b`): look-back modes retreat, early and judge (`lookback.py`), the service's look-back operation and prompt `lb-prompts-v1` (hash `0358684b…`; the stop verifier's prompt hash `26b6174d…` is unchanged) and `analyze_lookback.py`. On Madar, from a scratch copy: 202 unit tests pass in the evaluation environment and 29 stop-verifier tests in the verifier environment. The CPU replay harness (v6 against v7, 19 tests) passes. It shows that v7 with look-back off reproduces v6's model inputs and actions, and that a return lands on its target pose. Not deployed yet: the verifier checkout stays at v6 while job 1514688 is queued or running | — |
| 13:37–13:55 | `sv2_dev_none` (job 1514688) started on `gpu-0912-03` and aborted after 17 minutes with the faulty-node signature of HPC B7 and B11: all three processes ended with SIGABRT and no message; 4 of 778 episodes attempted, 1 completed (in 860 s, single model calls up to 18 s). Only engineering fields were read | `outputs/attempts/sv2_dev_none_1514688`; `logs/slurm/sv-sv2_dev_none-1514688.out` |
| 13:55–14:00 | HPC B12: `gpu-0912-03` added to the default node exclusion. The failed attempt moved to `outputs/attempts/`, and `sv2_dev_none` resubmitted fresh with unchanged arguments, so that no episode from the faulty GPU enters the run. Kernel-log probe queued on the node. Record corrected before any SV2 result: the evaluator records the goal distance where look-back acts and at the landing pose; the distance at the target pose comes from the navmesh ("Evaluation-side record"). The analysis field that counts returns landing inside the goal circle is renamed `landing_inside_radius` | jobs 1515073 and 1515074 |
| 14:15 | Time limit of `sv2_dev_none` (job 1515073) lowered from 4 to 2.5 hours, so that it fits into gaps of the full GPU queue. At M1's rate the 778 episodes take about 1.5 hours; a run that hits the limit is resumed | job 1515073 |
| 15:05–15:30 | Look-back checkout and runtime root built at `f6bc11e` ("Reproducible setup"); patch v7 applied and verified by `bootstrap_legacy.py --check-only`. In the new checkout: 202 unit tests pass in the evaluation environment, 29 stop-verifier tests in the verifier environment, and the CPU replay harness (v6 against v7) passes 19 tests. File preflight passes for `sv2_dev.json` (778 episodes) and the full val-unseen manifest (1,839). The two L development runs submitted, `sv2_dev_judge_w10` and `sv2_dev_judge_w20`, with a 3.5-hour limit (about 2 hours expected). They do not depend on the baseline's outcome; their analysis pairs them with `sv2_dev_none` once it exists. They were meant to be dry-run first, but the dry-run switch did not reach the remote shell, so they were submitted directly; their arguments were then checked against the intended ones (`sacct` SubmitLine) | jobs 1515369 and 1515370 |
| 17:05 | Engineering check of the offline scoring on a real run: `analyze_lookback.py --offline` on `sv_dev_none` (the 121-episode run of the exploratory look), from the look-back checkout. Exit 0 in 14 s; the navmesh distance at the final pose equals the recorded final distance in every episode (maximum error 0.0 m); 11 candidates, each on 121 episodes. Only these fields were read; the script's printout of the candidates' outcomes was discarded | `analysis_checks/engineering_offline_sv_dev_none.json` (look-back root) |
| 20:33–20:50 | The gpu partition stayed full: 109 jobs pending, with more than 700 higher-priority array tasks of other users ahead of ours. One H200 on `gpu-0912-02` stayed free, because only 3 CPUs were left on that node, fewer than any pending job asked for. `sv2_dev_none` (job 1515073, never started) was cancelled and resubmitted with unchanged arguments except 3 CPUs instead of 12 and a 4-hour limit. It started at 20:38 on that GPU. With 3 CPUs each navigator process gets one OpenMP thread instead of four. The model runs on the GPU, so no action should change. Check: the 121 episodes shared with `sv_dev_none` (12 CPUs) must have identical actions. Speed over the first 20 episodes (engineering fields only): 0.306 s per step against 0.252 s in `sv_dev_none`; inference time per call unchanged (0.317 against 0.323 s). The two L runs (jobs 1515369 and 1515370, never started) were resubmitted the same way (3 CPUs, 4-hour limit), so they can take such a GPU too. The online checks and the full runs will use the same request | jobs 1515699, 1515704 and 1515705 |
| 22:07–22:12 | `sv2_dev_none` (job 1515699) completed in 1 h 28 min: exit code 0, 778 of 778 episodes, no technical error, no invalid output, 25 at the step limit. Determinism with 3 CPUs: the 121 episodes it shares with `sv_dev_none` (12 CPUs) have identical action sequences. Offline scores and selection ("Settings chosen in development"); the scoring ran twice by mistake, with byte-identical reports | `outputs/sv2_dev_none`; `analysis_checks/sv2_dev_offline_20261029T221016.json` (look-back root) |
| 22:13–22:15 | Online checks submitted (3 CPUs, 3.5-hour limit): `sv2_dev_retreat_d10` and `sv2_dev_early_t01`. The two L runs set to `nice 50`, so that the checks, which gate the full runs, start first. Meanwhile another user's job had taken the free GPU on `gpu-0912-02` | jobs 1516100 and 1516101 |
| 22:16–22:45 | Extension prepared ("Extension: a stronger judge on top of R"): headroom analysis on val-seen (`analysis_checks/sv2_headroom_20261029.{py,txt}`); judge environment `judge35` (Transformers 5.22, torch 2.9.1) with Qwen3.5-27B and Qwen3.5-9B at pinned revisions; scripts `render_lookback_views.py` and `judge_lookback_offline.py` (`87af374`, `9d7bf1b`, `8d12d49`, `dae095a`; 5 unit tests) in a separate code folder `VLM-Navigation-judge`, so that the queued v7 jobs keep their checkout. The interactive L40S partition is reserved for administrators, so the offline judge runs on CPU nodes (AMD EPYC 9655, 192 cores) | — |
| 22:30–22:40 | Candidate views of `sv2_dev_none` rendered on a CPU node in 65 s: 753 episodes that ended with STOP, 4,352 views. CPU against GPU frames: on 363 stop views, compared with the judge thumbnails that `sv_dev_v6_recent_r1_accept` saved from the GPU renderer, PSNR median 44.6 dB (minimum 38.7) and mean absolute difference 0.82 of 255. Keyframes now come from every decision call in the traces; on `sv2_dev_none` this gives the same steps in all 778 episodes, and it also works for M1 (patch v4), which records no first-action STOP probability. Plain R scored on this index reproduces the offline R result (+37/−8, ΔSPL −3.24) | jobs 1516127 and 1516129; `judge35/views/sv2_dev_none` |
| 22:33–22:45 | Qwen2.5-VL-7B on CPU, test on 6 episodes: 5–14 s per call after a 64-s warm-up. In both presentation orders it named the last picture, so the two answers disagreed and the default applied. Informative episodes (the shown views differ in success): RJ(2) 54, RJ(3) 165, LJ(2) 62 and LJ(3) 165 of 753. The judge is asked only there, which leaves SR exact. Development run of the 7B judge started (about 20 s per call). M1's candidate views rendered for the val-unseen test; not inspected | jobs 1516130 (test, cancelled when redundant), 1516141 and 1516142 |
| 22:43–22:48 | First Qwen3.5-27B development run (jobs 1516240–1516243): even in non-thinking mode the model explained in free text before the JSON, and the 64-token limit cut off every answer (13 episodes judged, none parsed, 60–146 s per call). It was cancelled together with the 9B run (job 1516249), and their answers were moved to `answers/sv2_dev_none/void_truncated/`. Fix (`0a27cf0`): the reply starts with the JSON prefix `{"view": "`, as the 7B judge's own replies do, and 8 new tokens suffice. Resubmitted (jobs 1516253–1516257): every answer parses, 13–38 s per call | jobs 1516240–1516257 |
| 22:49–22:52 | Returns executed in habitat-sim (`simulate_lookback_returns.py`, `80bcd6b`; jobs 1516258 and 1516259), because a return does not consult the navigator. The recorded actions replayed from the start pose reproduce every recorded trajectory exactly (maximum error 0.0 m in 2,504 episodes). Of the 753 R(1.0) returns on val-seen, 748 (99.3%) land within 0.25 m of the target pose (maximum 1.58 m), and success at the landing pose equals success at the target pose in every episode, so R's offline score is unchanged (+3.73 points, 37 gained, 8 lost). Of all 11,908 candidate returns of both indexes, 97.1% land within 0.25 m. The offline judge scoring now uses the simulated landing poses | jobs 1516258 and 1516259; `judge35/views/*/returns_*.json` |
| 22:52–23:28 | Judge development runs completed (jobs 1516141 and 1516253–1516257; 7B 46 min on one node, 27B 14–32 min on four, 9B 21 min on one). Scores and choice under "Extension: stronger judges on top of R": no judge variant exceeds R's +3.73 (7B: equal to R, because its two orders almost never agree), so R(1.0) remains the system tested | `judge35/answers/sv2_dev_none` |
| 23:28–23:33 | R(1.0) scored on val-unseen offline (returns executed in habitat-sim): −0.16 points [−1.25, +0.87], 49 gained, 52 lost, McNemar p = 0.84, ΔSPL −5.06. Consistency check: the stop-pose distance gives the recorded success in all 1,751 stopped episodes | `judge35/views/hpc_m1_uniform_full` |
| 23:35–23:58 | User decision: allow a small amount of training ("Extension 2", specified at 23:40 before any run). SigLIP 2 (revision `e8e4872…`) and scikit-learn 1.7.2 added to `judge35`; embeddings of all candidate views (jobs 1516319 and 1516320, 13 min); leave-one-house-out test (job 1516442, 25 s): −0.49 points [−1.14, +0.11], 13 gained, 22 lost | `judge35/analysis/learned_lookback_20261029T235352.json` |
| 00:30–00:50 (10-30) | Extension 3 prepared: patch v8 (`6b3e47c`, `94f4318`; hidden states at decoder layers 12, 18, 24, 28 via forward hooks, decoding unchanged) in its own checkout `VLM-Navigation-probe` and runtime root `vln-runtime-probe` (same symlink pattern as v7); 210 unit tests pass (one timing test of the benchmark pipeline failed once on NFS and passed on two reruns), the CPU replay harness passes 19 tests after a fix for evaluators built without `eval_action`, file preflight passes for the three thirds `probe_a/b/c` (613 episodes each). Analysis scripts `probe_geometry.py` and `probe_lookback.py` (`7bf9986`, 5 unit tests). The four queued SV2 jobs (online checks, L runs) held so that the probe runs take the next free GPUs | jobs 1516772–1516774 submitted |
| 01:25–01:40 (10-30) | `probe_m1_a` (job 1516772) started on `gpu-0912-02`. First 16 episodes: every decision call kept (235 of 235, 4 layers × 3,584, all finite), and all 16 action sequences equal M1's | `vln-runtime-probe/outputs/probe_m1_a` |
| 10:44–11:10 (10-30) | Network restored. Online check of R passed (see "Online check of R(1.0) on val-seen"); probe thirds b and c complete; final probe analysis null (see "Extension 3 … final"). Extension 4 specified (11:00) and implemented: patch v9 (`14e0ef9`; stop gate mode `probe`, the probe file's hash in the fingerprint, `run_eval.sh` accepts `probe`), 7 new unit tests; in the probe checkout 217 unit tests pass (the NFS timing test failed once and passed on rerun), 29 verifier tests and the 19 replay tests pass | — |
| 11:10–11:20 (10-30) | Per-house probes exported (`export_probe_gate.py`; job 1517158 after a first attempt that failed on a JSON type, job 1517156): the folded linear maps reproduce the fitted pipelines to 7 × 10⁻⁷; τ 0.19–0.24. On the baseline's own stops of each held-out house the threshold falls below about 21% of the wrong stops and 2% of the correct ones. Online runs submitted (`pgate_m1_a/b/c`, probe file `c2c099b8…`) | jobs 1519490–1519492 |
| 19:19–19:26 (10-30) | `pgate_m1_a` (job 1519490) started on `gpu-0911-02`, ahead of the scheduler's estimate. First 32 episodes: 3 with a rejection (for example a stop scored 0.039 against τ 0.222; the next stop of that episode accepted at the rejection cap), no stop by the high threshold yet, and the actions before the first rejection equal M1's in every episode. Report updated meanwhile (Overleaf `a287207`: section "Improving the Stop Decision", Table 3, two figures; the online probe gate marked TBD) | `vln-runtime-probe/outputs/pgate_m1_a` |
| 20:40–21:25 (10-30) | `pgate_m1_a` and `_b` finished (jobs 1519490 and 1519491; 613 of 613 episodes each, exit 0, no technical errors; actions before the first rejection equal M1's in all 1,226 episodes). All GPUs of the partition were then held by higher-priority jobs, and the scheduler placed the full third c at about 11-01 01:30, so job 1519492 was replaced by the 61 predicted rejections of third c (job 1520091; amendment 21:05, `dcb098f`). Extension 5 specified (21:20) and implemented: patch v10 (`e5f6bcc`; collision recovery, `collision_recovery.py`; `analyze_probe_gate.py` treats an escape as an intervention), 12 new unit tests and 2 replay tests; v10 checkout `VLM-Navigation-v10` and runtime root `vln-runtime-v10` (same symlink pattern; the patched evaluator equals the reviewed copy); 238 unit tests, 11 integration tests and 21 replay tests pass; file preflight passes for `rec_a/b/c` (89, 111 and 97 episodes) | jobs 1520091, 1520483–1520485 |
| 21:25–21:28 (10-30) | Mechanics check of the escape without the navigator (CPU, habitat-sim with the evaluator's action space and sliding): M1's actions replayed to the first trigger, then escapes as if the navigator kept proposing forward moves. In 130 of the 139 episodes the trigger falls on a decision call; in all 130 the agent moves again after 1–7 escapes (after one in 61), and eight forward moves then take it a median 0.71 m (at least 1 m in 60). All 88 step-limit episodes are among them. Exploratory; the design is unchanged | `judge35/tmp/escape_check.json` |
| 21:30–22:05 (10-30) | User request: avoid a null result and keep improving without changing the navigator. Breakdown of M1's 802 failures (134 stops after leaving the goal radius, 3 step-limit episodes after entering it, 85 step-limit and 580 STOP failures that never came within 3 m); checks without effect: a path-length prior from the instruction (R² 0.04 on val-unseen) and the hidden state as an early wrong-direction detector (held-out AUROC 0.67–0.73) were dropped. Extension 5b specified (21:55) and submitted on the v10 checkout (manifests `rej_a/b/c`, the extension 4 subsets). Extension 6 specified and implemented (22:00): patch v11 (`ea9f3d0`; `warmup.py`), 4 unit tests and 2 replay tests; v11 checkout `VLM-Navigation-v11` and runtime root `vln-runtime-v11`; 242 unit tests and 23 replay tests pass, file preflight passes for third a. Times in the records of extensions 4–6 corrected to the commit times (the first versions were written from memory) | jobs 1520610–1520612, 1520688 |
| 00:00–00:30 (10-31) | User request: combine methods to raise SR. All 72 H200s of the partition were allocated, with about 35 higher-priority jobs pending ahead of ours (scheduler estimate for our jobs: 11-01 00:03). Extension 7 specified (00:22) and implemented: patch v12 (`4e551f4`, `0654d55`; `mirror_ensemble.py`; `analyze_probe_gate.py` treats an executed mirrored reply as an intervention), 12 new unit tests and 4 replay tests. The replay model now checks that every generation cache it receives holds a prefix of its own conversation record. v12 checkout `VLM-Navigation-v12` and runtime root `vln-runtime-v12` (same symlink pattern; the patched evaluator equals the reviewed copy); 255 unit tests and 27 replay tests pass, and Transformers 4.45.1's `DynamicCache` crops as the evaluator assumes. File preflight passes for the three thirds. Submitted `ens_m1_a/b/c` (2.5-hour limit) and, by the amendment of 00:27, `spin_m1_b/c`. The three extension 5b jobs set to nice 100, so that the third-a checks of extensions 6 and 7 start before them. Times corrected to the commit times before this row was committed | jobs 1520875–1520879 |
| 05:50–06:10 (10-31) | Five jobs started on `gpu-0911-02` between 05:50 and 06:05: `spin_m1_a`, `pgate_m1_c_rej`, `ens_m1_a`, `rec_m1_a` and `rec_m1_b`. `ens_m1_a` (job 1520875) failed after 2 min 24 s (exit 1, `TypeError` in all three processes, one episode completed); cause and fix in the amendment of 06:08 to extension 7. Patch v13 (`9c9b504`); v13 checkout `VLM-Navigation-v13` and runtime root `vln-runtime-v13` (same symlink pattern; the patched evaluator equals the reviewed copy); 255 unit tests and 27 replay tests pass, and with the new replay model the replay tests fail on v12 with the production `TypeError`. `ens_m1_b/c` on v12 cancelled; file preflight passes for the three thirds on v13; `ens_m1_a/b/c` resubmitted at 06:09 (2.5-hour limit; b and c at nice 25, `spin_m1_b/c` moved to nice 35, so that third a of extension 7 starts first). `pgate_m1_c_rej` completed (12.6 minutes, 61 of 61, exit 0); final extension 4 analysis under "Extension 4: the probe gate on all of val-unseen" | jobs 1520688, 1520091, 1520875, 1520483, 1520484, 1521013–1521015 |
| 06:10–06:31 (10-31) | `rec_m1_a` completed (job 1520483, 24 minutes, 89 of 89 episodes, exit 0, no technical errors; outcomes not read). `rec_m1_c` started at 06:19 and `ens_m1_a` (v13, job 1521013) at 06:23. After 5.5 minutes `ens_m1_a` had 25 episodes, no technical errors and 503 ensemble calls, 323 with differing replies, so the cut of the first-call cache now works. Two replay tests run the warm-up, ensemble, stop gate and recovery together (`26c6932`; 29 replay tests pass on v13, from a copy outside the checkout). Time limits and the resume job of extension 7 (amendment of 06:31); the three extension 5b jobs set to nice 0, so that the gate configuration is known before the final run. Final system specified | jobs 1520483, 1520485, 1521013, 1521023–1521025 |
| 06:31–06:45 (10-31) | `rec_m1_b` and `rec_m1_c` completed (jobs 1520484 and 1520485; 27 and 21 minutes, 111 and 97 episodes, exit 0, no technical errors); final extension 5 analysis under "Extension 5: the probe gate with collision recovery". `rec3_m1_a` and `_b` started at 06:33 and 06:40 | jobs 1520484, 1520485, 1520610, 1520611 |
| 06:45–07:07 (10-31) | `rec3_m1_a/b/c` completed (jobs 1520610–1520612; 13, 16 and 16 minutes, 48, 65 and 61 episodes, exit 0, no technical errors); `spin_m1_b` and `_c` started at 06:58 and 07:02. Final extension 5b analysis and the gate configuration of the final system under "Extension 5b: up to three rejections" | jobs 1520610–1520612, 1520878, 1520879 |
| 07:07–07:20 (10-31) | `spin_m1_a` completed (job 1520688, 1 h 20 min, 613 of 613 episodes, exit 0, no technical errors). Its futility rule stopped extension 6 (−20.23 points on third a); `spin_m1_b` and `_c` (jobs 1520878 and 1520879) cancelled after 14 and 10 minutes, partial outputs moved unread to `outputs/discarded/`. Results under "Extension 6" | jobs 1520688, 1520878, 1520879 |

## Results

### Development (SV2-dev: 778 val-seen episodes, 2026-10-29)

Gate-off baseline `sv2_dev_none`: SR 67.61% (526 of 778), SPL 0.618, OSR 75.84%; 25 episodes reached the step limit. Offline scores of R and E, ΔSR in points against it, paired by episode, with the 95% bootstrap CI over episodes and the CI clustered by scene:

| Candidate | Episodes changed | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | SPL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R d = 0.5 m | 753 | 70.05 | +2.44 [+1.29, +3.73] | [+1.13, +3.92] | 22 / 3 | 1.6 × 10⁻⁴ | 0.606 |
| R d = 0.75 m | 753 | 71.21 | +3.60 [+2.06, +5.14] | [+2.04, +5.35] | 33 / 5 | 4.3 × 10⁻⁶ | 0.600 |
| **R d = 1.0 m** | 753 | 71.34 | **+3.73 [+2.06, +5.53]** | [+1.88, +5.73] | 37 / 8 | 1.5 × 10⁻⁵ | 0.586 |
| R d = 1.25 m | 753 | 69.67 | +2.06 [+0.13, +4.11] | [+0.13, +4.13] | 36 / 20 | 0.044 | 0.555 |
| R d = 1.5 m | 753 | 68.38 | +0.77 [−1.29, +2.96] | [−1.33, +2.93] | 38 / 32 | 0.55 | 0.531 |
| R d = 2.0 m | 753 | 64.78 | −2.83 [−5.40, −0.13] | [−6.05, +0.14] | 43 / 65 | 0.043 | 0.477 |
| E θ = 0.05 | 224 | 67.48 | −0.13 [−1.54, +1.16] | [−1.60, +1.29] | 15 / 16 | 1.0 | 0.625 |
| **E θ = 0.1** | 152 | 68.25 | **+0.64 [−0.51, +1.67]** | [−0.37, +1.66] | 12 / 7 | 0.36 | 0.629 |
| E θ = 0.15 | 111 | 67.99 | +0.39 [−0.52, +1.41] | [−0.64, +1.39] | 9 / 6 | 0.61 | 0.625 |
| E θ = 0.2 | 78 | 67.99 | +0.39 [−0.51, +1.29] | [−0.61, +1.35] | 8 / 5 | 0.58 | 0.624 |
| E θ = 0.3 | 34 | 67.61 | 0.00 [−0.39, +0.39] | [−0.38, +0.37] | 1 / 1 | 1.0 | 0.619 |

Under R every episode that ended with STOP (753) returns, so all of them change.

**Reading (development, offline).** Going back 0.75–1.0 m recovers about half of the 64 failures that had been inside the goal radius (OSR − SR = 8.23 points) and costs 5–8 successes. Going back further turns more successes into failures than it recovers. SPL falls by 1.8–3.2 points, because every stop adds the way back. Early stopping changes few episodes and gains about as many as it loses. Both are development estimates on the episodes that chose the settings; the val-unseen runs test them.

### Test: E(0.1) on all 1,839 val-unseen episodes (offline, 2026-10-30 03:05)

M1's trajectories with the first-action STOP probabilities of `sv_full_v6_recent`, whose actions equal M1's up to the stop in all 1,751 stopped episodes; an early stop truncates the trajectory, so the score is exact. 500 episodes change: SR 56.39 → 56.17, ΔSR −0.22 [−0.92, +0.49] (scene CI [−0.84, +0.53]), 20 gained, 24 lost, McNemar p = 0.65, ΔSPL +0.61. **Null.**

### Extension: stronger judges on top of R (development, offline, 2026-10-29 23:25)

All 778 val-seen episodes, paired with `sv2_dev_none`; returns executed in habitat-sim; the judge asked only on informative episodes (SR exact; the default stands in for SPL elsewhere). ΔSR in points with the 95% bootstrap CI over episodes:

| System | Judge | ΔSR [95% CI] | Gained / lost | McNemar p | ΔSPL | Informative asked / agreed |
| --- | --- | --- | --- | --- | --- | --- |
| **R (d = 1.0 m)** | — | **+3.73 [+2.18, +5.40]** | 37 / 8 | 1.5 × 10⁻⁵ | −3.24 | — |
| RJ(2) | Qwen2.5-VL-7B | +3.73 [+2.18, +5.40] | 37 / 8 | 1.5 × 10⁻⁵ | −3.24 | 54 / 0 |
| RJ(3) | Qwen2.5-VL-7B | +3.73 [+2.18, +5.40] | 37 / 8 | 1.5 × 10⁻⁵ | −3.25 | 165 / 3 |
| RJ(2) | Qwen3.5-9B | +3.34 [+1.80, +5.01] | 34 / 8 | 6.9 × 10⁻⁵ | −3.55 | 54 / 8 |
| RJ(3) | Qwen3.5-9B | +2.96 [+1.41, +4.63] | 33 / 10 | 6.1 × 10⁻⁴ | −3.75 | 165 / 45 |
| RJ(2) | Qwen3.5-27B | +2.96 [+1.41, +4.63] | 31 / 8 | 2.9 × 10⁻⁴ | −3.81 | 54 / 13 |
| RJ(3) | Qwen3.5-27B | +2.83 [+1.29, +4.50] | 34 / 12 | 0.0016 | −3.84 | 165 / 49 |
| LJ(2) | Qwen2.5-VL-7B | 0.00 | 0 / 0 | 1.0 | 0.00 | 62 / 1 |
| LJ(3) | Qwen2.5-VL-7B | 0.00 | 0 / 0 | 1.0 | 0.00 | 165 / 0 |
| LJ(2) | Qwen3.5-9B | +0.64 [+0.13, +1.29] | 5 / 0 | 0.062 | +0.48 | 62 / 10 |
| LJ(3) | Qwen3.5-9B | +0.39 [−0.26, +1.16] | 5 / 2 | 0.45 | +0.13 | 165 / 33 |
| LJ(2) | Qwen3.5-27B | +0.77 [+0.26, +1.41] | 6 / 0 | 0.031 | +0.53 | 62 / 15 |
| LJ(3) | Qwen3.5-27B | +0.39 [−0.26, +1.16] | 6 / 3 | 0.51 | +0.04 | 165 / 49 |

**Judge behaviour** (RJ(3), 165 informative episodes): the two presentation orders agreed in 3 episodes with the 7B judge, 45 with 9B and 49 with 27B. The same picture position was named in both orders, so that the answers pointed to different views (position bias), in 136, 92 and 94 episodes. Of the agreed views, 3 of 3, 36 of 45 and 39 of 49 lay inside the goal radius. Median seconds per call on CPU: 17.5, 6.2 and 15.3.

**Reading and choice (written before any val-unseen look-back score).** The newer judges agree far more often than the 7B one, which almost always names the last picture, and most of their agreed views are inside the radius. That is not enough to beat the fixed retreat. Where the R target is inside and the stop outside, they often agree on the stop view and so undo R's gains (27B RJ(2): 31 gained instead of 37); the keyframes further back that they pick are often outside. Views 1–2 m apart look alike, and whether the agent is within 3 m of the goal cannot be read off them. No judge variant reaches R's +3.73, so by the rule **R(1.0) remains the system tested**.

### Online check of R(1.0) on val-seen (2026-10-30, job 1516100)

`sv2_dev_retreat_d10` (patch v7, 3 CPUs, 1 h 34 min; 778 of 778 episodes, exit 0), analysed with `analyze_lookback.py --run` against `sv2_dev_none` (report `analysis_checks/sv2_dev_online_check_r_20261030T104447.json`, look-back root). All three conditions hold:

- actions before the first intervention equal `sv2_dev_none`'s in every episode (0 mismatches);
- 753 returns, 99.3% land within 0.25 m of the target pose (maximum 1.58 m), the same as the simulated returns;
- online ΔSR +3.73 points [+2.06, +5.53] (37 gained, 8 lost, McNemar p = 1.5 × 10⁻⁵), 0.00 points from the offline estimate.

The online run reproduces the offline score exactly, which also confirms the offline method used for the val-unseen tests (deterministic prefix, returns executed in the simulator).

### Test: R(1.0) on all 1,839 val-unseen episodes (offline, 2026-10-29 23:30)

Scored on M1's recorded trajectories as amended at 22:50: the return to every R target executed in habitat-sim (1,715 of 1,751 returns, 97.9%, land within 0.25 m of the target pose; maximum 3.12 m; success at the landing pose equals success at the target pose in every episode), success from the navmesh distance at the landing pose. Consistency: in all 1,751 episodes that ended with STOP, the distance at the recorded stop pose gives the recorded success.

| System | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| M1 (baseline) | 56.39 | — | — | — | — | — |
| R (d = 1.0 m) | 56.23 | −0.16 [−1.25, +0.87] | [−1.87, +1.83] | 49 / 52 | 0.84 | −5.06 |

**Primary result: no improvement.** The CI includes 0 and McNemar p = 0.84, so by the rule fixed in advance the result is null. The development gain (+3.73 points on val-seen) does not carry over to unseen houses.

**Why (analysis written after the test).** The navigator stops less precisely in unseen houses. Of its successful stops, 14.6% are 2–3 m from the goal on val-unseen against 8.0% on val-seen, so going back 1 m leaves the goal radius in 52 of 1,037 successes (5.0%) against 8 of 526 (1.5%). And it overshoots further: R recovers 49 of the 136 failures that had been inside the radius (36%) against 37 of 64 (58%). Development on val-seen, where the navigator was trained, therefore overstated the benefit; the pre-registered split caught this before any claim.

### Extension 2: learned stop correction, leave one val-unseen house out (2026-10-29 23:54)

`learned_lookback.py` (`c6760eb`; job 1516442; report `judge35/analysis/learned_lookback_20261029T235352.json`), SigLIP 2 embeddings of all 14,412 candidate views (jobs 1516319 and 1516320). The held-out outcomes of the 11 folds, paired with M1 over all 1,839 episodes:

| System | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL | Episodes moved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 (baseline) | 56.39 | — | — | — | — | — | — |
| Learned correction | 55.90 | −0.49 [−1.14, +0.11] | [−1.42, +0.30] | 13 / 22 | 0.18 | −1.85 | 626 |

**Null.** The margin chosen by inner cross-validation ranged from 0 to 0.3 across folds; in 4 of 11 held-out houses the policy never moved, and where it moved often (margin 0 in the three largest houses) it lost more than it gained. Image–text similarity, the navigator's STOP probability and the path geometry together do not tell an overshoot from a stop near the edge of the radius in an unseen house, at this amount of data.

### Extension 3: hidden-state probe on third a (preliminary, 2026-10-30 02:55)

`probe_lookback.py` (job 1516793, 3 min; report `judge35/analysis/probe_lookback_third_a_20261030T025112.json`) on the 613 episodes of `probe_m1_a` (13,601 decision calls), leave one house out; the other episodes keep M1's outcome.

| | ΔSR [95% CI] over 1,839 | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- |
| Probe stopping policy (third a) | +0.00 [−0.27, +0.22] | [−0.26, +0.36] | 3 / 3 | 1.0 | +0.05 |

**The probe reads the goal from the hidden state, but no stopping policy gains.** On held-out houses the probe tells decision poses within 3 m of the goal from the others with AUROC 0.85–0.95 (layer 28 in 10 folds, layer 24 in one; C 0.01). The inner cross-validation still chose the most cautious setting in most folds (P-E with θ 0.9 in 7 folds), and the policy moved 110 of 613 episodes with 3 gained and 3 lost. As a stop verifier (`probe_stop_check.py`, job 1516794), the score at the executed STOP separates correct from wrong stops with AUROC 0.716, against 0.54 for the navigator's own STOP probability: with the threshold set on the training houses to reject 2% of their correct stops, it rejects 49 of 230 wrong stops (21.3%) and 12 of 352 correct ones (3.4%) on held-out houses; at 5%, 80 (34.8%) and 28 (8.0%). What a rejection gains depends on the agent finding the goal afterwards, which the stop-verifier development runs put at about 1 in 9 rejected wrong stops.

### Extension 3: hidden-state probe on all of val-unseen (final, 2026-10-30 10:50)

Thirds b and c finished at 04:53 and 04:46 (jobs 1516773 and 1516774; 613 of 613 episodes each, exit 0). Over all three thirds, every one of the 1,839 action sequences equals M1's, and every episode has its hidden states (40,475 decision calls). `probe_lookback.py` on all thirds (job 1517148, 4 min; report `judge35/analysis/probe_lookback_all_thirds_20261030T104531.json`), leave one house out:

| | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| M1 (baseline) | 56.39 | — | — | — | — | — |
| Probe stopping policy | 56.23 | −0.16 [−0.71, +0.33] | [−0.99, +0.58] | 10 / 13 | 0.68 | −0.43 |

**Final: null.** The probe (layer 28, C 0.01 in every fold) separates decision poses within 3 m of the goal on held-out houses with AUROC 0.83–0.95, yet the inner cross-validation chose look-back with a margin of 0.2–0.3 in 8 folds and the most cautious early stop in 3, and the policy moved 235 episodes with 10 gained and 13 lost. The navigator's hidden state knows when it is near the goal, but near the edge of the goal radius not well enough to place the stop better than the navigator does.

### Extension 4: the probe gate on all of val-unseen (online, final, 2026-10-31 06:10)

Thirds a and b ran in full (`pgate_m1_a`, `pgate_m1_b`: 613 of 613 episodes each). Third c ran on its 61 predicted rejections, as amended (`pgate_m1_c_rej`, job 1520091, 12.6 minutes, 61 of 61 episodes, exit 0, no technical errors); the gate rejected the first stop online in all 61, as predicted. The other 552 episodes of third c keep M1's outcome. In all 1,287 episodes run, the actions before the first rejection equal M1's. `analyze_probe_gate.py` from the v13 checkout (report `judge35/analysis/pgate_final_abc_20261031T061042.json`), paired with M1 over all 1,839 episodes:

| System | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| M1 (baseline) | 56.39 | — | — | — | — | — |
| Probe gate (N 16, R 1, high 0.9) | 56.99 | +0.60 [0.00, +1.20] | [−0.20, +1.43] | 21 / 10 | 0.071 | −0.09 |

The gate rejected 174 stops: 147 wrong ones and 27 correct ones. 21 of the 147 episodes then succeeded, and 10 of the 27 then failed. The high threshold stopped the agent once, inside the radius.

**Not an improvement by the rule fixed in advance**: the CI's lower bound is 0.00, not above 0, and p = 0.07. The point estimate is positive and lies within the 0.2–1.4 points expected before the runs. The gain is bounded by what follows a rejection: only 21 of the 147 rejected wrong stops (14%) end in success, because most of them lie far from the goal (a median 10 m in thirds a and b).

### Extension 5: the probe gate with collision recovery (online, final, 2026-10-31 06:41)

`rec_m1_a/b/c` (jobs 1520483–1520485; 89, 111 and 97 episodes, all completed in 24, 27 and 21 minutes, exit 0, no technical errors). In all 297 episodes, the actions before the first intervention equal M1's; the other 1,542 episodes keep M1's outcome. `analyze_probe_gate.py` from the v13 checkout (report `judge35/analysis/rec_final_abc_20261031T064100.json`), paired with M1 over all 1,839 episodes:

| System | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| M1 (baseline) | 56.39 | — | — | — | — | — |
| Probe gate (extension 4) | 56.99 | +0.60 [0.00, +1.20] | [−0.20, +1.43] | 21 / 10 | 0.071 | −0.09 |
| **Probe gate and collision recovery** | **59.11** | **+2.72 [+1.74, +3.70]** | [+1.35, +4.22] | 62 / 12 | 2.9 × 10⁻⁹ | +1.31 |

**Improvement by the rule fixed in advance**: the CI's lower bound is above 0 and p < 0.05. Secondary, against the gate alone (`compare_systems.py`, sha256 `7b7a76aa…`, kept with its report `judge35/analysis/rec_vs_gate_20261031T064141.json`; same bootstrap and test): +2.12 points [+1.41, +2.88] (scene CI [+0.66, +3.89]), 43 gained and 4 lost, p = 2.8 × 10⁻⁹, ΔSPL +1.40. The recovery's share is above the 0.7–1.8 points expected in advance.

The recovery escaped in 142 episodes (1,009 escapes); against M1, 43 of them gained and 5 lost. 72 of M1's 88 step-limit episodes now end with a stop. The gate rejected 202 stops, more than in extension 4 because escaped episodes reach new stops: 170 wrong ones and 32 correct ones; 28 of the wrong ones then succeeded and 13 of the correct ones then failed.

### Extension 5b: up to three rejections (online, final, 2026-10-31 07:07)

`rec3_m1_a/b/c` (jobs 1520610–1520612; 48, 65 and 61 episodes, all completed in 13, 16 and 16 minutes, exit 0, no technical errors). Their episodes take the outcome of these runs, the other episodes of extension 5 that of extension 5, and the rest M1's. In all 297 episodes run in extensions 5 and 5b, the actions before the first intervention equal M1's. Report `judge35/analysis/rec3_final_abc_20261031T070655.json`; secondary against extension 5 with `compare_systems.py` (report `judge35/analysis/rec3_vs_rec_20261031T070655.json`):

| System | SR | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| Gate and recovery, R 3, against M1 | 58.95 | +2.56 [+1.58, +3.53] | [+1.37, +3.90] | 63 / 16 | 9.4 × 10⁻⁸ | +1.19 |
| R 3 against R 1 (extension 5) | — | −0.16 [−0.60, +0.27] | [−0.65, +0.24] | 7 / 10 | 0.63 | −0.12 |

**The extra rejections do not help.** Against extension 5 the change is null, below the 0.2–0.6 points expected in advance: a second or third rejection turned 7 more episodes into successes and 10 successes into failures. **Gate configuration of the final system**, by its rule (highest ΔSR of extensions 4, 5 and 5b: +0.60, +2.72 and +2.56 points): **extension 5**, the probe gate with N 16, R 1 and high threshold 0.9, with collision recovery K 4.

### Extension 6: a full turn in place before the first decision (online, third a, 2026-10-31 07:12)

`spin_m1_a` (job 1520688, 1 h 20 min; 613 of 613 episodes, exit 0, no technical errors; the first 32 actions are the warm-up in every episode). Paired with M1 within third a (report `judge35/analysis/spin_third_a_20261031T071219.json`):

| System | SR, third a | ΔSR [95% CI] | Scene CI | Gained / lost | McNemar p | ΔSPL |
| --- | --- | --- | --- | --- | --- | --- |
| M1 (baseline) | 57.42 | — | — | — | — | — |
| M1 with the warm-up | 37.19 | −20.23 [−24.63, −15.50] | [−23.61, −16.81] | 58 / 182 | 4.3 × 10⁻¹⁶ | −19.44 |

**Stopped by the futility rule as a loss** (ΔSR below −1 point on third a). `spin_m1_b` and `_c` (jobs 1520878 and 1520879), already running, were cancelled after 14 and 10 minutes, and their partial outputs were moved unread to `outputs/discarded/`. The warm-up is not part of the final system.

**Why (analysis after the result, exploratory).** The warm-up misleads the route rather than the stop. The oracle success rate falls from 64.27% to 42.41%, while the agent stops about as often (575 against 582 episodes) and travels about as far (a median of 56 against 59 own steps). Instructions that start with a turn lose more (−24.8 points in 161 episodes, against −18.6 in 452), consistent with the navigator reading its memory as its own history and acting as if it had already turned; the loss is large either way. As the caveat stated, the navigator depends strongly on what its memory shows, and a pure rotation is unlike the travel it saw in training.

## Evidence, conclusions and limitations

None yet.
