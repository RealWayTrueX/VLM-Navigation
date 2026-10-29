# Experiment: look-back stopping on the frozen StreamVLN (follow-up to the stop verifier)

English | [简体中文](2026-10-29_lookback_stopping.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-29 (Asia/Dubai)
- Experiment IDs: `SV2-dev` (development on all of val-seen), `SV2-R`, `SV2-E` and `SV2-L` (full runs); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md)
- Category: `comparison` (method against the baseline)
- Status: **development runs started** (2026-10-29 20:50): the gate-off baseline `sv2_dev_none` runs (job 1515699, patch v6; its first attempt aborted on a faulty node, [HPC record](2026-10-27_hpc_madar_streamvln.md) B12, and its second queue entry was replaced, see the run log at 20:33). The two L development runs (jobs 1515704 and 1515705, patch v7 in its own checkout) wait for a GPU. No SV2 development result exists yet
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

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
