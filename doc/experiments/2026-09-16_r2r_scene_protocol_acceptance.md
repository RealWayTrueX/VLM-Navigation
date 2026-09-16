# Acceptance Checks for R2R Scenes and the Scoring Protocol

English | [简体中文](2026-09-16_r2r_scene_protocol_acceptance.zh-CN.md)

## Identity and Status

- Author: Codex.
- Date: 2026-09-16, Australia/Brisbane.
- Category: `diagnostic`; the scene preflight checks the benchmark task's scenes, starts, and sensors without running a navigation policy.
- Status: checks passed for the protocol source, all 1,839 starts in 11 scenes, all trajectories from the formal single-episode, 20/200/full runs, and 8 example videos.
- Workstream: [Navigation baseline](../workstreams/navigation_baseline/README.md).
- Review status: awaiting team review.
- Evidence paths under `outputs/` refer to the external, controlled runtime directory; they are not artifacts included in this public repository.

## Fixed Protocol and Source Verification

The target task is `R2R_VLNCE_v1-3 / val_unseen`. The first episode fixed in advance was
`1460`, in scene `2azQ1b91cZZ`. The existing manifest was read from the controlled runtime directory;
episode selection was not changed in response to results. The annotation SHA256 is
`d173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8`.

| Item | Verified behavior |
| --- | --- |
| Benchmark success | STOP has been executed and the final geodesic distance to the goal is strictly less than 3.0 m |
| Exactly 3.0 m | Does not satisfy the success criterion |
| STOP | Sets the task's stop flag and returns the observation at the current position; does not move the robot |
| Oracle success | The trajectory reaches a geodesic distance to the goal strictly less than 3.0 m at least once; STOP is not required at that point |
| DistanceToGoal | With the `POINT` configuration, uses geodesic distance to the goal point, not Euclidean distance |
| Actions | Move forward 0.25 m; turn left/right 15° |
| Camera | RGB/depth are both 640 × 480, HFOV 79°, camera height 1.25 m |
| Termination limit | 500 steps in the formal evaluation configuration |
| Inputs constructed by the evaluation entry point | RGB, depth, camera pose derived from GPS/compass and height, and camera intrinsics; the model's actual use of these inputs is described below |

In the pinned [Habitat-Lab v0.2.4 navigation task implementation](https://github.com/facebookresearch/habitat-lab/blob/v0.2.4/habitat-lab/habitat/tasks/nav/nav.py),
`Success.update_metric` checks both the stop flag and the strict distance comparison;
`StopAction.step` does not perform motion; and `DistanceToGoal` calls the geodesic distance calculation.
The comment for StreamVLN's `OracleSuccess` says `<=`, but the pinned implementation actually evaluates
`d < 3.0`. This acceptance check and subsequent interpretation follow the implementation.

StreamVLN input processing retains the original order: normalized depth passes through the original filtering function, is restored to metric depth,
and then enters the model through the upstream image preprocessing. GPS/compass and height form the camera pose.
Goal points, the reference path, and oracle paths are used for task scoring or visualization; they have not been added to the model inputs.
The pinned model's `encode_rgbd` visual feature computation uses RGB only and does not use the supplied depth, pose, or intrinsics.
This acceptance check covers those sensors and input transformations; it does not establish that the model performs geometric fusion.

## Scene Acceptance Procedure

Script: [check_mp3d_scene.py](../../scripts/check_mp3d_scene.py).

1. Check the manifest count, episode identities, and annotation hash.
2. Access only the local GLB and original navmesh specified by the manifest; verify the GLB container header and file length.
3. Load the task through an actual Habitat Env, preserving the official starting position and orientation.
4. Check that the start is navigable, has not been replaced, and that sensor values and initial scores are finite.
5. Check the actual NVIDIA EGL context and the physical GPU required by the configuration.
6. Save raw observations, file hashes, and the report, and compare navmesh hashes before and after the check.

The scene preflight does not download data, generate a replacement navmesh, or load the model. Raw scenes, observations, and complete logs
are stored only in the controlled runtime directory; the public scene-preflight materials consist of the code and this report.

```bash
source scripts/activate.sh
CUDA_VISIBLE_DEVICES=1 python scripts/check_mp3d_scene.py \
  --runtime-root "$VLN_RUNTIME_ROOT" \
  --manifest "$VLN_RUNTIME_ROOT/configs/manifests/1.json" \
  --gpu-device-id 0 --expected-physical-gpu 1 \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/mp3d_scene_one_check"
```

## Measured Results for the First Scene

`outputs/mp3d_scene_one_check/report.json` records the actual execution results:

| Check | Result |
| --- | --- |
| Episode and scene from the official dataset | `1460 / 2azQ1b91cZZ` |
| Original navmesh | Loaded successfully; SHA256 unchanged before and after the check |
| Original start | Unmodified; `is_navigable=True`; distance to the nearest mesh point is 0 m |
| Initial geodesic distance to the goal | 5.3725433349609375 m |
| Sensors | RGB `(480,640,3)`, depth `(480,640,1)`, GPS `(2,)`, compass `(1,)`; all values finite |
| Image inspection | The original first RGB frame was viewed and showed a recognizable textured indoor scene; RGB pixel standard deviation 54.75 |
| Rendering device | NVIDIA EGL 1.5 / RTX 4090; physical GPU 1 verified |
| Total acceptance-check time | 5.085 s; the process exited and released the GPU afterward |

Start navigability uses Habitat-Sim's default `max_y_delta=0.5 m`. The report also records each start's
three-axis offset from the mesh and its exact distance. This tolerance must not be interpreted as enforced ground snapping or a position correction.
The nearest mesh point is computed read-only for diagnosis and never used to replace the official start.

## Independent Checks of Completed Trajectories

[audit_r2r_trace.py](../../scripts/audit_r2r_trace.py) runs after the formal evaluation exits and requires
complete valid coverage and both exit codes to be 0. It loads only the original navmesh into a CPU PathFinder,
recomputes geodesic distances, Oracle success, STOP-based success, and SPL from the saved actual positions, and compares the generated text,
complete action queues, per-step trajectories, and episode summaries. The navmesh SHA256 must match the run identity record.
For resumed runs, it segments records at the first-generation boundaries, preserves historical failed segments, and accepts only trajectories that strictly match the completion record.
Mixed identities, missing boundaries, an unfinished attempt after completion, or multiple non-equivalent matches all produce errors.
The calculation reproduces Habitat-Lab's position-update tolerance and float32 step distances; comparison errors are saved on the runtime data disk.

Optional video checks decode existing MP4 files only, verify that the frame count equals executed steps plus the initial frame, and extract first,
middle, and last frames for inspection. Goals and maps shown in the visualization do not enter the model inputs.

The first formal baseline episode, `r2r_one_20260916 / 1460`, completed with both exit codes equal to 0.
`outputs/r2r_one_20260916_audit/report.json` and `visual_review.json` record:

| Check | Measured result |
| --- | --- |
| Termination and actions | 56 steps, ending with STOP; 14 generations, no invalid outputs |
| Benchmark metrics | Success 1; SPL 0.6714902053970067; final geodesic distance 2.2606375217437744 m |
| Oracle | Success 1; minimum geodesic distance to the goal 0.23507310450077057 m |
| Independent CPU recomputation | Absolute errors for all five metrics above against the saved results were 0 |
| Actual path length | Accumulated length used for Habitat SPL: 8.000925838947296 m |
| Original poses and action records | Official start matched; 56 action records and 14 generation records were consistent with the complete action queues and episode trajectory |
| Original video | H.264, 1456 × 480 (RGB and map combined), 6 fps, 57 frames, 9.5 s; complete decoding passed |
| First/middle/last frames | Frames 0 / 28 / 56 were viewed; the start, moving viewpoint on the stairs, and termination captions matched the trajectory |

Navigation success uses the official STOP requirement and strict 3 m criterion. This result does not establish that the agent stopped precisely on the particular stair specified by the instruction.
The 6 fps playback rate is not the model's actual inference speed. A single successful episode is not an estimate of performance on the complete val_unseen split.
Checks of the complete set are reported in the final section of this page.

## Acceptance Checks for All 1,839 Starts

`outputs/mp3d_all_starts_check/report.json` records the complete acceptance check: all 1,839 starts in 11 scenes
passed in 43.101 s, with physical GPU 0 / NVIDIA EGL verified. All original starts remained unmodified
and were navigable. RGB/depth/GPS/compass and initial task metrics were all finite. Initial geodesic distances to the goal
ranged from 3.849664 to 21.044659 m, with no unreachable goals.

For 15 starts, the nearest mesh point differed only at floating-point precision, with a maximum distance of
`4.214685e-8 m`; the report preserves the three-axis offsets. Original navmesh SHA256 values were unchanged before and after the check.
This preflight enabled a guard rejecting in-memory recomputation, and no recomputation was triggered. The process exited and released the GPU.

Only one set of raw observations was saved per scene, and all 11 RGB images were actually viewed. Nine showed indoor structures or furniture.
The official starting views for `X7HyMhZNoso / 46` and `TbHJrupSAjP / 4` mainly faced nearby surfaces with little texture;
metric depths were approximately 0.539–0.551 m and 0.446–1.266 m, respectively. Data were finite and positions were navigable.
Starts were not changed to obtain clearer images. Visual appearance was sampled once per scene; numerical checks covered every start.

## Fixed 20-Episode Results and Acceptance Checks

Both exit codes for `r2r_smoke20_20260916` were 0, with 20/20 coverage and no technical errors,
recovery reruns, or duplicate completion records. This fixed subset had SR `0.35` and SPL
`0.28056877819660325`: 7 successes, 12 STOPs outside the success region, and 1 episode reaching the 500-step limit.
Two failed trajectories had entered the success region earlier. This is an observed behavior and does not, by itself, establish the cause of failure.

`outputs/r2r_smoke20_20260916_audit/report.json` independently recomputed all 20 episodes on the CPU.
Absolute errors for all 100 metric comparisons (5 per episode) were 0. Every navmesh matched the SHA256 in the run identity record,
and all generation queues, actual actions, poses, and termination records were consistent.

All 20 expected original videos were present. Eight original videos selected by outcome category, observed failure behavior, and scene diversity
passed complete decoding. Every frame count equaled the number of action steps plus 1, at 6 fps. This demonstration set consists of deliberately selected cases;
its success fraction cannot estimate overall performance, and the 20 episodes themselves cannot replace the full set of 1,839.

Two agents actually viewed all 24 first, middle, and last frames from the 8 videos and checked them against actions, poses,
termination captions, and metrics. The complete record is `visual_review.json` in the same audit directory.
The demonstration directory, `outputs/demos/20260916/`, contains hard links to the 8 original MP4 files, `index.json`,
and `README.md`. It covers 7 scenes, 1 successful case, 6 STOPs outside the success region, and 1 step-limit case.
Each index entry contains the source video SHA256, action SHA256, seed, metrics, sampled frame numbers, and report references.
The hard links share inodes with the originals and reference 61,650,484 bytes of original video in total. Frames were not edited and navigation was not rerun for demonstration purposes.

| Episode | Steps / frames | Outcome |
| --- | --- | --- |
| 1460 | 56 / 57 | Success |
| 495 | 45 / 46 | STOP outside the success region |
| 47 | 114 / 115 | STOP outside the success region |
| 1590 | 36 / 37 | STOP outside the success region |
| 433 | 500 / 501 | Step limit |
| 211 | 55 / 56 | Entered the success region, then eventually executed STOP outside it |
| 1121 | 65 / 66 | STOP outside the success region |
| 730 | 66 / 67 | STOP outside the success region |

Visual limitations have been retained: scan textures contain local holes, some initial views face a nearby wall,
2D maps for routes spanning different heights may show large white areas, and some map markers are partially cropped at the edge.
The middle and last frames of episode 433 have similar views, corresponding to the same recorded position with different orientations;
sampled frames alone cannot establish that the video froze.
Of this episode's 331 forward actions, 326 displaced the agent by less than 0.025 m. This is observed near-stationary behavior,
not a directly established failure cause. Complete decoding and sampled-frame checks also do not amount to a pixel-by-pixel proof against every original RGB frame, which was not saved.

## Audits of the Fixed 200 Episodes and the Complete 1,839 Episodes

The 200-episode stage had both exit codes equal to 0 and 200/200 coverage. Errors for all 1,000 metric comparisons in the independent CPU check were 0.
The full stage likewise had both exit codes equal to 0 and 1,839/1,839 coverage, with zero technical errors, missing episodes, duplicates, or conflicts.

`outputs/r2r_baseline_20260916_full_audit/report.json` reports `passed` and took 7.963 s:

- Absolute errors for all 1,839 × 5 = 9,195 metric comparisons were 0.
- All 1,839 official starts were unmodified; all trajectories, generated action queues, episode identities, and termination records passed verification.
- All 11 original navmesh SHA256 values matched the formal baseline run identity; the CPU PathFinder did not generate replacement meshes.
- The full stage did not record videos. The 8 examples on this page retain their provenance from the fixed 20-episode run.

Full-set SR was 56.2806% and SPL was 0.500465. See the [baseline report](2026-09-16_r2r_baseline.md) for complete per-scene scores, failure observations, and resource analysis.
