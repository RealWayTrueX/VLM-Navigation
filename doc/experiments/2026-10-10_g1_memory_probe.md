# Experiment: G1 counterfactual memory-utilization diagnostic on frozen StreamVLN

English | [简体中文](2026-10-10_g1_memory_probe.zh-CN.md)

## Identity and status

- Date: 2026-10-10 (Asia/Dubai)
- Experiment ID: G1 / `memory-probe-v1` (`streamvln-memory-probe-v1`)
- Category: `diagnostic` (`modified_config` relative to the formal protocol: memory-slot content only)
- Status: **partially complete, protocol amended 2026-10-12**. Code, offline validation, single-episode smoke tests, all three 20-episode interventions, and full `none` / `oracle` / `foreign` / `current` are complete; `black`, both `shuffle` seeds, and `reverse` remain pending. G1 is not complete, so do not merge `main`.
- Background: Gap 1 in the [memory-retrieval survey](../papers/memory_retrieval/2026-10-10_survey_and_gaps.zh-CN.md).
- Review status: draft

## Question and pre-specified protocol

**Question.** Does the frozen StreamVLN checkpoint use the *content* of its memory frames when it acts, and if so, is there headroom in choosing different frames?

**Upstream mechanism (verified in the source at pinned commit `e48f6ff`).** The evaluator resets its KV cache every 32 actions. The first generation of each new session receives 8 memory frames sampled uniformly from all earlier observations at stride `session_start // 8`, each pooled to 196 tokens. `encode_rgbd` treats the first `num_history` views as memory and uses **RGB only**; depth, pose, and intrinsics do not enter its computation. Memory therefore enters at steps 32, 64, 96, …; actions 0–31 never depend on it.

**Interventions (`--memory-mode`, changing only what fills the 8 memory slots):**

| Mode | Memory-slot content | Question answered |
| --- | --- | --- |
| `uniform` | Upstream rule, reproduced exactly (replay-noise estimate) | Baseline |
| `none` | No memory frames and no "These are your historical observations" sentence | Total contribution of memory |
| `foreign` | 8 views rendered along another route in the same scene (different route, goal ≥ 3 m away); token count and positions unchanged | Content versus mere presence of memory tokens |
| `oracle` | Own earlier frames chosen with the reference path: per route node, the frame within 2 m best aligned with the route direction; uniform fill | Upper bound for better selection (G2). Uses ground truth: diagnostic only |
| `recent` | The 8 frames immediately before the session | Optional recency control |

**Unchanged:** manifest, per-episode seeds, prompt template, action parser, `generate` call, action scales, 500-step limit, scoring. The `SourceProtocol` check and the CPU replay harness confirm that `uniform` feeds the model frame-for-frame the same inputs as the previous patch.

**Primary endpoint (fixed before results):** paired ΔSR between `none` and `uniform` on memory-exposed episodes, meaning baseline episodes with more than 32 actions, the only ones where memory entered the model. Report an episode-bootstrap 95% CI, a scene-cluster bootstrap CI (11 scenes), and an exact McNemar test.

**Secondary endpoints:** the same comparison for `foreign` and `oracle`; ΔSPL; the outcome-class transition matrix (same classes as 2026-09-17); the share of exposed episodes whose action sequence is unchanged, and how many actions after memory entry the first divergence occurs; resources.

**Built-in determinism control:** the first 32 actions must match the baseline in every mode. Mismatches there measure GPU replay noise (or a rendering side effect in `foreign`) and must be reported, never counted as a memory effect.

**Decision rules (written in advance, equivalence margin ±2 pp):**

| Observation | Conclusion | Consequence |
| --- | --- | --- |
| Exposed ΔSR 95% CIs for both `none` and `foreign` lie within ±2 pp | The frozen policy barely uses memory content; the strong form of the hypothesis holds | Re-selecting frames inside StreamVLN (G2) has little value; prioritize external verification/retrieval (G3/G4) |
| `none` and `foreign` clearly worse, `oracle` ≈ baseline | Content is used, but re-selecting existing frames has no headroom | Deprioritize G2; prioritize G3/G4 |
| `oracle` clearly better (CI excludes 0) | Selection has headroom | G2 is worth pursuing; the oracle gain bounds it |
| `none` worse but `foreign` ≈ baseline | The policy relies on the presence/format of memory tokens, not their content | Inspect attention; selection methods have limited upside |

## Reproducible setup

- Code: branch `online-debug`. Upstream evaluation patch `integrations/streamvln/patches/streamvln.patch` (v2); the previous patch is kept in `patches/previous/streamvln.v1.patch` for upgrades.
- Selection logic: `integrations/streamvln/scripts/memory_probe.py` (standard library, unit-tested). Its SHA256 and `memory_mode` are part of the run fingerprint, so runs in different modes cannot resume each other.
- Model, data, config, and devices as in the [baseline record](2026-09-16_r2r_baseline.md).
- Paired baseline: `r2r_baseline_20260916_full` (1,839 episodes); 20-episode baseline with videos: `r2r_smoke20_20260916`.

### Server steps

```bash
# 0) Update code and upgrade the runtime upstream patch (replaces only a recorded older patch)
git fetch origin && git checkout online-debug && git pull
source scripts/activate.sh
python scripts/bootstrap_legacy.py --upgrade-patch
python scripts/bootstrap_legacy.py --check-only
python integrations/streamvln/tests/memory_probe_harness.py --upstream "$VLN_STREAMVLN_ROOT"
PYTHONPATH=src python -m unittest discover -s tests

# 1) Single-episode smoke tests on GPU 1 (foreign rendering and oracle are the riskiest paths)
bash scripts/run_legacy.sh --stage one --run-id g1_one_foreign --gpus 1 --memory-mode foreign --save-video
bash scripts/run_legacy.sh --stage one --run-id g1_one_oracle  --gpus 1 --memory-mode oracle  --save-video

# 2) 20 episodes with videos for visual inspection
for mode in uniform none oracle foreign; do
  bash scripts/run_legacy.sh --stage 20 --run-id g1_20_$mode --gpus 1 --memory-mode $mode --save-video --foreground
done

# 3) Full set on both GPUs (~6.5 h per mode); run inside tmux
for mode in none oracle foreign; do
  bash scripts/run_legacy.sh --stage full --run-id g1_full_$mode --gpus 0,1 --memory-mode $mode --foreground
done
```

Without `--foreground`, the launcher returns immediately and a detached supervisor continues. Check `summary.json` or `launcher.log` in `$VLN_RUNTIME_ROOT/outputs/<run-id>/`. After an interruption, rerun the same command with `--resume`.

### Analysis and publication

```bash
O="$VLN_RUNTIME_ROOT/outputs"
python scripts/analyze_memory_probe.py --baseline-run "$O/r2r_baseline_20260916_full" \
  --probe-run "$O/g1_full_none" --probe-run "$O/g1_full_oracle" --probe-run "$O/g1_full_foreign" \
  --output-dir "$O/g1_analysis_full" \
  --public-output doc/analysis/g1_memory_probe_full.json \
  --public-markdown doc/analysis/g1_memory_probe_full.md

# Side-by-side videos for the 20-episode runs, ranked by success flips and earliest divergence
python scripts/analyze_memory_probe.py --baseline-run "$O/r2r_smoke20_20260916" \
  --probe-run "$O/g1_20_none" --probe-run "$O/g1_20_oracle" --probe-run "$O/g1_20_foreign" \
  --output-dir "$O/g1_analysis_20"
python scripts/compose_probe_videos.py --baseline-run "$O/g1_20_uniform" \
  --probe-run "$O/g1_20_none" --probe-run "$O/g1_20_foreign" \
  --report "$O/g1_analysis_20/report.json" --top 6 --output-dir "$O/g1_videos_20"
```

New videos carry a display-only strip under each frame with the 8 memory frames actually given to the model, labelled by source step (or donor/removed). Publishing a video still follows the [doc/demos](../demos/2026-09-16/README.md) process: review it, copy it to `doc/demos/<date>/`, and add its SHA256 to `scripts/check_publication.py` before pushing. The public JSON and Markdown contain aggregates and compact case rows only, with no instructions, trajectories, or paths.

## Results and coverage

### 20 episodes with videos

| Run | Planned | Valid completed | Technical errors | SR | Status |
| --- | --- | --- | --- | --- | --- |
| `g1_20_uniform` | 20 | 20 | 0 | 35% | complete |
| `g1_20_none` | 20 | 20 | 0 | 15% | complete |
| `g1_20_oracle` | 20 | 20 | 0 | 50% | complete |
| `g1_20_foreign` | 20 | 20 | 0 | 35% | complete |

All three interventions have complete 20-episode results. See the [bilingual HTML report](../analysis/g1_memory_probe_20.html) for episode-paired analysis and the [demo directory](../demos/2026-10-11_g1_memory_probe_20/README.md) for six manually reviewed side-by-side videos and the sanitized manifest.

### Full 1,839-episode runs

| Run | Valid completed | Technical errors | SR | SPL | OSR | Limit-hit rate | SR among stoppers | Forced-stop SR | Memory-critical subset SR | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform` baseline | 1,839 | 0 | 56.28% | 50.05% | 63.89% | 4.46% | 58.91% | 56.39% | 0.00% | complete |
| `g1_full_none` | 1,839 | 0 | 12.56% | 6.93% | 76.73% | 74.77% | 49.78% | 26.10% | 8.81% | complete |
| `g1_full_oracle` | 1,839 | 0 | 55.36% | 49.15% | 64.38% | 5.22% | 58.41% | 55.57% | 16.32% | complete; diagnostic intervention |
| `g1_full_foreign` | 1,839 | 0 | 44.43% | 40.01% | 52.53% | 3.70% | 46.13% | 44.48% | 16.84% | complete; diagnostic intervention |
| `g1_full_current` | 1,839 | 0 | 39.53% | 30.19% | 72.16% | 18.60% | 48.56% | 41.38% | 17.36% | complete (amendment) |
| `g1_full_black` | 0 | 0 | — | — | — | — | — | — | — | pending (amendment) |
| `g1_full_shuffle_s0` / `_s1` | 0 | 0 | — | — | — | — | — | — | — | pending (amendment) |
| `g1_full_reverse` | 0 | 0 | — | — | — | — | — | — | — | pending (amendment) |

The deletion intervention `none` reduced SR from 56.28% to 12.56%, paired ΔSR = −43.72 percentage points, episode-bootstrap 95% CI [−46.22, −41.11]. This is not “the value of memory information”: the intervention also removes the in-distribution memory format and causes 74.77% of episodes to hit the 500-step limit. Forced-stop SR also fell from 56.39% to 26.10%, so the loss is not only a stopping-time effect. See the complete STOP endpoints and paired analysis in the [bilingual HTML report](../analysis/g1_memory_probe_full_v2.html).

`oracle` has ΔSR = −0.92 points versus baseline, 95% CI [−2.39, +0.65], showing no headroom from training-free frame re-selection. The format-preserving content replacement `foreign` has ΔSR = −11.85 points, 95% CI [−13.92, −9.84], while its limit-hit rate stays near baseline, so content replacement does not reproduce the `none` STOP collapse. `oracle` and `foreign` use reference-path information and are diagnostic interventions, never navigation methods. Effects on the memory-critical subset do not align with the full set, so the content claim still requires the added format-preserving controls.

`current` preserves the memory-format but fills all eight slots with the session-start view. Its SR delta is −16.75 points versus baseline, 95% CI [−19.20, −14.30], with an 18.60% limit-hit rate and 41.38% forced-stop SR. It substantially mitigates the `none` STOP collapse but remains below the 30% continuation threshold, so the protocol proceeds with `black` / `shuffle` / `reverse`. See the [bilingual HTML report](../analysis/g1_memory_probe_full_v2_current.html) for the current four-mode results.

## Amendment 2026-10-12: STOP collapse, format-preserving null controls, revised decision rules

This amendment is written after the full `none` run and before the full `oracle` / `foreign` runs finish. It changes what the pre-registered table above may conclude; the original table stays in place for the record.

### What the full `none` run shows

- 1,375 of 1,839 episodes (74.8%) ran to the 500-action limit without emitting STOP, against 82 in the baseline. Median steps 60 → 500. Of the 1,035 baseline successes, 638 became `limit_after_entering` and 112 `limit_never_entered`; only 165 stayed successful.
- Among the 464 `none` episodes that did emit STOP, 231 succeeded (49.8%), close to the baseline's rate among stoppers (1,035 / 1,757 = 58.9%). The loss is concentrated in *whether* the agent stops, not in where it goes when it does.
- Oracle success rose 63.89% → 76.73%. This is largely mechanical: an agent that wanders for 500 steps has more chances to pass within 3 m than one that stops at step 60 (Anderson et al., arXiv 1807.06757, warn against crediting "stumbling upon the goal"). It must not be read as better route following.
- 1,200 of 1,795 exposed episodes diverge at exactly action 32, the first action of the first memory session. The denominator 1,795 is the 1,804 memory-exposed episodes minus the 9 whose action sequences were identical.

### Why `none` cannot measure memory content

The pinned training code (`streamvln/dataset/vln_action_dataset.py` at commit e48f6ff) builds one sample per 32-action window; a window gets 8 memory frames and the sentence "These are your historical observations: <memory>." if and only if it does not start at step 0, and STOP is appended to the end of every trajectory. There is no memory dropout. A non-initial session without memory therefore never occurs in training: in `none` the checkpoint sees an input that looks like an episode start at every session boundary. `none` is a delete-type counterfactual (Hase et al., arXiv 2106.00786: such inputs are out of distribution and explanations become unreliable); it bounds the total effect of memory but confounds (a) loss of information with (b) loss of the prompt format that marks "the episode has been running". Note also that the evaluation sentence (upstream and here) has no colon while the training sentence has one; this is the official evaluation protocol and the baseline was measured with it.

`foreign` keeps the format and replaces the content; on the 20-episode subset it left SR unchanged (35% → 35%), episodes stopped normally, and 17/20 diverged within the first chunk. If this replicates on the full set, memory content is weakly used while memory *presence* gates STOP. The nearest published analogues are StreamingLLM (ICLR 2024, arXiv 2309.17453), where four "\n" placeholders recover almost all of the effect of the four real initial tokens, and JanusVLN (ICLR 2026, arXiv 2509.22548), where removing the KV of its 8 "attention sink" initial frames costs only 1.8 SR.

### Added controls (`--memory-mode`, all format-preserving)

| Mode | Slots | Isolates |
| --- | --- | --- |
| `current` | 8 copies of the session-start observation; memory sentence kept | format with zero historical information (in-distribution image) |
| `black` | 8 black frames; memory sentence kept (NaVILA pads missing history with black frames) | format with out-of-distribution pixels |
| `shuffle` | the 8 uniform frames in a seeded order (`--memory-seed`; run two seeds) | temporal order |
| `reverse` | the 8 uniform frames reversed | temporal order (directional) |

Geometry tensors always come from the own uniform frames; the pinned `encode_rgbd` ignores them. `--memory-seed` is part of the run fingerprint. An `oracle_distinct` variant (oracle frames forced to differ from the uniform set, since the 20-episode oracle overlapped the uniform frames in 6.22 of 8 slots) is planned but not implemented.

### Added endpoints (`scripts/analyze_memory_probe.py`)

- STOP endpoints, co-primary with SR: limit-hit rate, SR among stoppers, median stop step, median final distance among stoppers, and the number of episodes that reached the goal but never stopped.
- Forced-stop scoring: an episode that hits the limit is scored at its final position as if STOP had been forced (the JanusVLN evaluation protocol forces STOP at its 400-step cap). Reported alongside, never instead of, Habitat scoring; the difference is the share of "walks but does not stop".
- Pre-registered subset `memory_critical_failures`: baseline failures flagged `spatial_revisit`, `goal_entered_then_left`, or `late_distance_regression` in the 2026-09-17 analysis (`--memory-critical-subset doc/analysis/failure_modes_2026-09-17.json`). A content-insensitivity claim must also hold on this subset.

### Revised decision rules (replace the four-row table above)

- R1 Format effect: compare `current` / `black` with `none` on limit-hit rate first and SR second. If the format-preserving nulls restore normal stopping (limit-hit rate near the baseline's 4.5%), the `none` loss is attributed to the missing format, and `none` is reported only as an upper bound of the total memory effect.
- R2 Content effect: SR(`uniform`) − SR(`foreign`) and SR(`oracle`) − SR(`uniform`) on all 1,839 episodes with episode-bootstrap and scene-cluster CIs and exact McNemar. "Not significant" is not "equivalent": content insensitivity requires the 95% CI inside ±2 pp.
- R3 Any SR change is reported with the STOP endpoints; an effect that changes when the agent stops but not where it goes (forced-stop SR and stoppers' final distance unchanged) is a stopping effect, not a memory-content effect.
- R4 The content claim must replicate on the `memory_critical_failures` subset.
- R5 G2 go/no-go: SR(`oracle`) − SR(`uniform`) below the equivalence margin (also for `oracle_distinct` when run) means training-free re-selection has too little headroom on this checkpoint; G3/G4 proceed as an external-verifier story.
- R6 Both scorings (Habitat and forced-stop) are reported for every mode.

### Run order and cost

Full `oracle` and `foreign` first (queued). Then `current`, `shuffle` (seed 0), `black`, `shuffle` (seed 1), `reverse`. A mode that stops normally costs about the baseline's 6.54 h on two GPUs; a mode that triggers mass timeouts costs about 30 h (119.8 s per episode in `none`). Check `current` first: if it restores stopping, the remaining nulls are cheap.

Operational note: every code change alters the run fingerprint (`eval_support_sha256`, `memory_probe_sha256`, patched source hashes), so an in-flight run cannot be resumed after pulling this commit. Pull and upgrade only between runs; if a run started under the previous commit must be resumed, check out that commit first.

## Evidence, conclusions, and limitations

- Completed checks (offline; not navigation results): the CPU replay harness executes the real patched `_eval_episode` against a synthetic environment and a scripted fake model. It confirms that `uniform` reproduces the previous patch's inputs frame for frame, `none` removes the frames and the memory sentence, `recent` and `oracle` feed the selected frames, the `foreign` render restores the agent pose exactly, a misaligned session raises a clear error, and video frames keep a constant size. The patch upgrade, selection rules, paired statistics, and video composition have unit tests.
- Limitations: `oracle` uses the reference path and `foreign` uses another episode's reference path, so both are diagnostic only and must never be reported as methods. The `val_unseen` set has already been inspected in detail; it is acceptable for this diagnostic, but any method development (for example G2) needs separate development data. With 11 scenes, scene-cluster intervals will be wide.
- Not supported by this record: G1 proposes no method and claims no navigation gain. An `oracle` gain only bounds what re-selection could achieve.
- Next: resume full `oracle` and `foreign`, generate the combined three-mode report and videos, then apply the pre-registered decision rules to choose G2/G3/G4. Merge `main` only after all G1 runs are complete.
