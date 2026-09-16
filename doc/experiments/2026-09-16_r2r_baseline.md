# StreamVLN R2R Baseline Deployment and Evaluation

English | [简体中文](2026-09-16_r2r_baseline.zh-CN.md)

- Date: 2026-09-16, Australia/Brisbane.
- Status: actual single-episode, 20-episode, 200-episode, and complete 1,839-episode evaluations finished; independent CPU scoring and trajectory checks passed for the full set.
- Workstream: [Navigation baseline](../workstreams/navigation_baseline/README.md).
- Raw evidence: `outputs/` and `docs/` in the external runtime directory; these paths do not refer to artifacts included in this Git repository.
- Review status: awaiting team review.

## Configuration and Sources

| Item | Fixed value |
| --- | --- |
| StreamVLN source | `e48f6ff7e9201d93aae003e8f64b04c00cec13bc` |
| Benchmark checkpoint | `mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` |
| Checkpoint revision | `f1f76c66083c362ddfcd2610167f9c4e4a46c027` |
| Vision encoder | `google/siglip-so400m-patch14-384`, revision `9fdffc58afc957d1a03a25b10dba0329ab15c2a3` |
| Data | `R2R_VLNCE_v1-3 / val_unseen`, 1,839 episodes, 11 scenes |
| Annotation SHA256 | `d173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8` |
| Scenes | Authorized MP3D Habitat GLBs and their original navmeshes; ZIP CRC verified and local SHA256 values retained |
| Environment | Python 3.9.23; Torch 2.1.2+cu118; Transformers 4.45.1; FlashAttention 2.6.3; Habitat Sim/Lab 0.2.4 |
| Hardware | 2 × RTX 4090; physical GPU 1 for the single-episode and 20-episode stages; one model copy per GPU for the 200/full stages |
| Observations and actions | 640 × 480, HFOV 79°, camera height 1.25 m; forward 0.25 m, turn 15°, maximum 500 steps |
| Context | `num_frames=32`, `num_history=8`, `num_future_steps=4`; no shortened history or quantization |
| Randomness | Manifest seed 20260915; per-episode seeds are stably derived from the base seed and canonical episode key |

The 20/200 manifests were fixed before scores were inspected, with selection balanced across scenes, and 1 ⊂ 20 ⊂ 200 ⊂ full.
These subsets are suitable for engineering acceptance checks; they are not unbiased estimates of full-set success rate.

## Final Measurements

| Stage | Valid coverage | SR | Failure rate | SPL | Unresolved technical errors |
| --- | --- | --- | --- | --- | --- |
| Single episode `r2r_one_20260916` | 1 / 1 | 100% | 0% | 0.6715 | 0 |
| 20 episodes `r2r_smoke20_20260916` | 20 / 20 | 35% | 65% | 0.2806 | 0 |
| 200 episodes `r2r_baseline_20260916_200` | 200 / 200 | 50.5% | 49.5% | 0.4433 | 0 |
| Full set `r2r_baseline_20260916_full` | 1,839 / 1,839 | 56.2806% | 43.7194% | 0.5005 | 0 |

For the full set, `expected`, `attempted`, `completed`, and `unique_count` were all 1,839, giving 100% coverage.
Attempts with technical errors, unresolved technical errors, missing episodes, incomplete episodes, duplicate completions, and conflicting records were all 0.
The evaluation entry point, launcher, and stage supervisor exited normally. There were 1,035 successful episodes and 804 failures.
Mean SPL was `0.5004650984642854`, Oracle Success was `0.6389342033713975`,
and the mean final geodesic distance to the goal was `4.85503643718581 m`.

The raw `summary.json` retains an old subset-related message from the generator in `author_reference.comparison`.
Coverage for this run is established by the fixed full manifest, deduplicated episode results, and completeness checks:
`metric_scope=full_manifest` and `full_val_unseen_complete=true`. Raw records were not rewritten merely to change that text.

### Full-Set Scores by Scene

Aggregation weights each episode equally; it does not take an unweighted average of scene percentages or of the two GPUs' percentages.
The table is sorted by scene hash. Episode counts vary by scene, so scores from scenes with few episodes cannot, by themselves, represent generalization to new scenes.

| Scene | Episodes | Successes | SR | Failure rate | SPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2azQ1b91cZZ` | 252 | 127 | 50.40% | 49.60% | 0.4428 |
| `8194nk5LbLH` | 39 | 22 | 56.41% | 43.59% | 0.5008 |
| `EU6Fwq7SyZv` | 132 | 65 | 49.24% | 50.76% | 0.3989 |
| `QUCTc6BB5sX` | 255 | 130 | 50.98% | 49.02% | 0.4382 |
| `TbHJrupSAjP` | 264 | 191 | 72.35% | 27.65% | 0.6676 |
| `X7HyMhZNoso` | 141 | 94 | 66.67% | 33.33% | 0.5855 |
| `Z6MFQCViBuw` | 159 | 81 | 50.94% | 49.06% | 0.4758 |
| `oLBMNvg9in8` | 177 | 91 | 51.41% | 48.59% | 0.4242 |
| `pLe4wQe7qrG` | 18 | 4 | 22.22% | 77.78% | 0.1669 |
| `x8F5xyUWy9e` | 102 | 56 | 54.90% | 45.10% | 0.5160 |
| `zsNo4HB9uLZ` | 300 | 174 | 58.00% | 42.00% | 0.5322 |
| **Total** | **1,839** | **1,035** | **56.28%** | **43.72%** | **0.5005** |

### Acceptance Checks by Stage

The first episode, `1460 / 2azQ1b91cZZ`, executed 56 steps and 14 model calls before ending with STOP.
The final geodesic distance was 2.26064 m, satisfying the formal benchmark's 3 m success threshold. Episode time was 17.155 s
including video overhead, of which synchronously measured model generation took 3.630 s. Model weight loading is excluded from episode time.
Peak Torch allocated memory was 18,651,122,176 bytes and peak reserved memory was 20,715,667,456 bytes.
These values do not include all GPU memory allocated independently by the driver and Habitat.

Independent CPU scoring on the original navmesh had zero error for this episode; actions, generation queues, and trajectory were consistent.
The video contains actual simulation frames. Complete decoding and first/middle/last-frame checks passed; see [scene and scoring acceptance checks](2026-09-16_r2r_scene_protocol_acceptance.md).
Completing this episode does not establish that the agent stopped precisely on the particular stair specified by the instruction, nor does it represent performance across the dataset.

The 20-episode stage had 7 successes, 12 STOPs outside the success region, and 1 episode reaching the 500-step limit.
Two failed episodes had entered the success region earlier, and 3 episodes included forward actions with displacement below 0.025 m.
These are observations that can be inspected again; they do not establish a unique cause of failure.
CPU recomputation errors for all five metrics across all 20 episodes were 0, and original navmesh hashes matched the run identity.
The 8 selected videos passed complete decoding, with each frame count equal to the number of actions plus the initial frame.

The 20 episodes totaled 1,879 steps, averaging 93.95 steps. Episode times including video summed to 600.096 s,
and synchronous generation times summed to 119.785 s. Peak Torch allocated memory was 18,792,180,736 bytes,
and peak reserved memory was 23,741,857,792 bytes. Evaluation throughput without recording overhead should be measured from the 200/full stages, which did not record videos.

The 200-episode stage had 101 successes, 89 STOPs outside the success region, and 10 episodes reaching the step limit.
Seventeen failed episodes had entered the success region earlier, and 22 episodes included near-stationary forward actions.
Each GPU completed 100 episodes and exited normally. The complete run took 2,739.989 s (45.67 min).
Per-episode times summed to 5,253.537 s and generation times to 1,101.260 s; both are sums across ranks, not wall-clock time.
Peak Torch allocated memory was 18,818,501,120 bytes and peak reserved memory was 23,397,924,864 bytes.
CPU recomputation errors for all 200 × 5 metrics were 0, and all trajectory and original-mesh checks passed.
For the 20 overlapping episodes, seeds, actions, trajectories, and metrics were identical between the single-GPU run with video and the two-GPU run without video.

Before starting the full run, the supervisor saved `outputs/pipelines/r2r_baseline_20260916/full_estimate.json`.
Linear extrapolation from the complete 200-episode measurements estimated about 6.91 h for the full set and approximately 146 MB of raw episode/trajectory logs.
The full run actually took 6.54 h, about 22 min less than the pre-launch time estimate; 146 MB is the pre-launch estimate of log volume.
This estimate was for resource planning, not a performance guarantee. Scene distribution, caching, and workload affect actual run time.
The 20- and 200-episode manifests differ, so the difference between their scores does not represent a method improvement.

### Full-Set Timing, Resources, and Independent Verification

The full run did not record videos. Ranks 0/1 processed 920/919 episodes, respectively, with the model and simulation assigned to each rank's GPU.
The stage's wall-clock time was **23,551.730 s (6 h 32 min 31.7 s)**, including startup and shutdown,
from 2026-09-16 05:05:37 to 11:38:09 Brisbane time, or approximately 281.10 episodes/hour.
Per-episode timing excludes model weight loading. All times below come from actual run records.

| Measurement | Sum | Mean per episode | Median | P90 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Action steps | 158,158 | 86.002 | 60 | 113 | 500 |
| Episode time (s) | 45,802.819 | 24.906 | 17.596 | 32.934 | 161.106 |
| Synchronous model generation time (s) | 10,049.525 | 5.465 | 3.618 | 7.251 | 32.786 |

Episode and generation times are summed across both ranks and therefore do not equal the two-GPU wall-clock time.
Generation timing covers synchronized `model.generate` calls, including the first call, with no warmup subtraction.
It does not include all simulation, observation processing, logging, or startup costs.
Throughput on this machine also cannot directly establish responsiveness for dynamic obstacle avoidance on a real robot.

The maximum peak Torch allocated memory in the full-set records was **18,857,218,048 bytes (17.562 GiB)**,
and the maximum peak reserved memory was **23,920,115,712 bytes (22.277 GiB)**.
These are per-process Torch allocator statistics; they exclude some Habitat, driver, and other-process GPU memory.
Summing peaks across episodes does not yield a device memory requirement.
The full two-GPU run had no OOM under this fixed protocol, but that does not establish that every additional module or training setup will fit in 24 GB of GPU memory.

A separate resource observer sampled every 30 seconds from 05:15:02 to 11:38:02 Brisbane time, starting after the run was underway.
It collected 767 samples with 0 sampling errors. Sampled maxima of total device GPU memory usage on physical GPUs 0/1 were
23,934/23,729 MiB, respectively; sampled maximum temperatures were 73/65 °C. Minimum available system RAM was
54,046,257,152 bytes. Device totals include other processes. The observation window omitted roughly the first 9 minutes,
and discrete sampling may miss brief peaks. These values therefore do not measure this task's exclusive resource use or continuous peaks over the entire run.
The evidence is `outputs/r2r_deployment_20260916/resource_observer_full_20260916/summary.json`.

`outputs/r2r_baseline_20260916_full_audit/report.json` reports `passed`.
It independently checked all 1,839 episodes on the CPU using the 11 original navmeshes matching the run identity.
Five metrics were recomputed per episode: **all 9,195 comparisons had absolute error 0**.
Action queues, trajectories, all official starts, and termination records passed verification, without rebuilding any navmesh.
The audit took 7.963 s. Because the full run did not record videos, this audit checked 0 videos; video acceptance evidence comes from the 20-episode stage described below.

For all 200 episodes shared by the fixed 200-episode run and the full run, seeds, actions, trajectories, and metrics were identical.
The evidence is `outputs/r2r_deployment_20260916/pilot_full_overlap_final.json`. Timing and rank identity were not required to match.

### Full-Set Failure Observations

Each of the following two dimensions partitions the 804 navigation failures separately; counts must not be added across dimensions:

| Observation dimension | Category | Episodes |
| --- | --- | ---: |
| Goal proximity | Never entered the success region defined by distance strictly less than 3 m | 664 |
| Goal proximity | Entered the success region but did not ultimately succeed | 140 |
| Termination type | Executed STOP outside the success region | 722 |
| Termination type | Reached the 500-step limit | 82 |

Across all 1,839 episodes, 186 included a forward-action displacement below 0.025 m, and 1 included at least
24 consecutive turns in the same direction. These indicators may overlap and may also occur in successful episodes.
They identify behavior requiring trajectory inspection; they do not prove that collision, getting lost, stop decisions, or memory limitations are the sole cause.
STOP outside the success region does not automatically mean “premature stopping”; a single consecutive-turn indicator also does not detect every form of repeated circling.
A more detailed causal classification should consider each instruction, observation sequence, and complete trajectory, retaining an uncertain category when appropriate.

### Representative Videos

The 8 accepted actual MP4 recordings are in `outputs/demos/20260916/` in the external runtime directory.
They cover episodes **433, 495, 1460, 211, 730, 1121, 47, and 1590**, spanning 7 scenes:
1 success, 6 STOPs outside the success region, and 1 step-limit case.
They come from the fixed 20-episode run `r2r_smoke20_20260916` and are hard links to the original videos.
The policy was not rerun for presentation and frames were not changed. They must not be described as recordings of the full run.
Complete video decoding, frame-count verification against action count plus the initial frame, and viewing of all 24 first/middle/last frames passed.
`index.json` records sources, hashes, seeds, and metrics. The 6 fps rate is playback speed and is reported separately from the actual inference times above.
Cases were selected for outcome and scene diversity; their success fraction is not an estimate of overall performance.

These 8 videos have now been copied byte-for-byte to the [public demonstration directory](../demos/2026-09-16/README.md),
with relative links after removing local-machine paths, individual results, and a `manifest.json` verification manifest.
The videos retain the original recorded content and the 20-episode provenance described above. Publishing the copies did not rerun navigation or re-encode the videos.

### Comparison with the Authors' Reference Scores

The pinned upstream README reports SR 56.4% and SPL 0.502 for this v1_3 checkpoint.
This complete benchmark obtained SR 56.2806%, lower by **0.1194 percentage points**, and SPL 0.500465,
lower by **0.001535** (equivalent to 0.1535 percentage points when expressed on a percentage scale).
Scores are close to the reference. Subsets, prompts, and observation configuration were not changed to chase the reference scores.
Differences in the environment, tokenizer repair, and per-episode seeds are documented below, so this is not a bit-for-bit reproduction of the authors' run.

## Engineering Differences and Comparability

- CUDA 11.8 / FlashAttention 2.6.3 were used to match the local driver. This does not claim bit-for-bit reproduction of the authors' runtime environment.
- The official v1_3 checkpoint lacks companion tokenizer files. Six small files were supplied from the earlier official Benchmark
  revision `1a96b9d37a45b28d1acf3135d0bda3a39803b264`.
  Neither model weights nor model configuration were replaced. This is a documented engineering repair that has not been confirmed by the authors.
- Stable per-episode seeds, device assignment, separate logs, and deduplicated recovery are local evaluation engineering conventions.
  Upstream prompts, action parsing, generation parameters, and observation processing are preserved. This does not claim to recover the authors' unpublished random state.
- The first background launch returned a PID but the process then disappeared without producing evaluation records. A launch handshake and independent-session verification were added.
  The single episode completed through a foreground run; the subsequent 20-episode stage used the repaired background entry point.
  For overlapping episode 1460, the seed, actions, trajectory, and metrics were identical. The wrapper hash is part of the run fingerprint.
  Resuming a pre-repair run requires checking out its historical code, rather than modifying an existing fingerprint.
- Evaluation constructs and passes depth, camera pose, and intrinsics. The pinned model's `encode_rgbd` does not use those arguments internally.
  Passing these arguments therefore cannot be described as verified geometric fusion capability.
- The wrapper retains the official `--model_max_length 4096`, which is passed to the tokenizer. Custom prompt construction does not explicitly enable truncation.
  The checkpoint's `tokenizer_model_max_length=32768` slices the concatenated multimodal input for a single call; this logic also runs during inference.
  Subsequent appends to the embedding cache across calls have no equivalent whole-cache truncation. Neither 4096 nor 32768 can therefore be described as a hard limit on the entire cache.
  These behaviors come from the pinned upstream source and were not changed here. Model state is still reset every 32 steps according to the original evaluation logic.
- Benchmark scores come from the fixed StreamVLN entry point. The generic `vln_robot` entry point remains diagnostic.
  Migration comparisons on public scenes do not establish equivalence to the complete actual R2R protocol.

## Feasibility of Further Experiments

The two-GPU environment, model loading, public scenes, all starting positions, and the complete 1,839-episode R2R set have now been verified.
A fixed baseline with independent scoring verification is available for comparisons of inference methods that follow the same protocol.
Future methods can use the established Dataset / Backend / Policy interfaces.
Real robots and other simulators still require adapters and checks of coordinates, sensor units, and action semantics.
The generic runner currently provides single-process, sequential episode diagnostics with forward, left-turn, right-turn, and stop actions.
Formal R2R scoring and recovery across multiple GPUs have not yet been migrated into it.

All 4 tests in this round's actual Habitat adapter rerun passed, including 3 using a GPU.
Across 13 observations, the maximum absolute differences for RGB/depth/GPS/compass were all 0.
The generic entry point also completed a diagnostic loop on actual R2R episode 1460: STOP after 65 steps, 17 generations, no invalid outputs,
and episode time 13.211 s. It used the original navmesh with the recomputation guard enabled.
This run uses the generic seed rule, differs from the formal baseline seed, and has no goal scoring.
The difference between 65 and 56 steps therefore cannot establish a regression or formal protocol equivalence.
See [additional acceptance checks for the generic interfaces](2026-09-16_generic_runtime_hardening.md) for complete evidence.

Only val_unseen annotations and 11 scenes are currently available; training trajectories, DAgger data, and joint-training data are absent.
Observation logs contain summaries and hashes and cannot directly serve as a video training dataset. Training requires a separate data collection and loading workflow.
JEPA was not downloaded, deployed, or verified in this phase. Initial independent strategy experiments could consider offline frozen features, history-frame selection, or stop verification.
Methods should be tuned on separately designated development data, preserving val_unseen for evaluation.
Running a copy of a frozen model on each GPU establishes inference deployment capability.
Memory, losses, and optimizers for full fine-tuning or JEPA training require separate measurements for the chosen setup.
The current results do not establish sufficient training resources or navigation improvements from those methods.

## Reproduction Entry Points

See the [fixed baseline integration guide](../../integrations/streamvln/README.md) for installation, download, staged execution, recovery, and video analysis commands.
The runtime directory retains original manifests, configuration fingerprints, per-episode records, exit codes, and independent audit reports.
Future result updates must be computed from these artifacts rather than inferred solely from a successful launch or console progress.
