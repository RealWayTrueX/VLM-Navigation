# Project context (from the team's own repository and proposal; treat as ground truth)

## Proposal (Sept 18, 2026): "Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification"
- Course project; intended later extension toward a CVPR submission.
- Plan: frozen Qwen2.5-VL-7B-Instruct controller + frozen V-JEPA 2.1 encoder indexing past keyframes in a bounded FIFO bank (RGB, embedding, timestamp, optional scene notes); instruction decomposed into a checklist of conditions (Supported / Contradicted / Unknown); evidence-guided retrieval of 2–3 historical frames for *unresolved* conditions, near-duplicate suppression; STOP accepted only if all required conditions supported and current view supports arrival.
- Evaluation: R2R-CE first (feasibility), then a LangMap subset. Four configs sharing the same frozen controller: recent frames ± verification, retrieved frames ± verification; equal image budget (current + 2 history). Metrics: SR, SPL, incorrect-STOP frequency, runtime, model calls, peak GPU memory.
- Hardware: two RTX 4090 (24 GB each), Linux server. Existing Habitat + MP3D (11 val_unseen scenes) + R2R-CE val_unseen + StreamVLN reproduction.

## What the repo already has (verified)
- A modular runner `vln_robot` (dataset / backend / policy contracts), Habitat backend, R2R dataset reader, StreamVLN policy adapter, Grid diagnostic env, tests, CI, bilingual docs, an interactive failure-analysis dashboard.
- Formal StreamVLN baseline on all 1,839 R2R-CE v1-3 val_unseen episodes: SR 56.28%, SPL 0.5005, 100% coverage, 6.54 h on two GPUs. Independent CPU re-scoring passed.
- StreamVLN memory as actually implemented in the adapter: one `generate` call per 4 actions (action chunk); every 32 steps the KV cache is reset and the next call is given the "history" = frames sampled from ALL past frames at uniform stride = (current_step // 8), i.e. exactly 8 uniformly-spaced history frames, chosen with no dependence on the instruction or on what is unresolved. Within the window, only the current frame per turn is added (KV cache carries the window).

## Failure analysis of the 804 failures (exhaustive, mutually exclusive)
- 136 (16.9%): entered the 3 m success radius, then executed STOP outside it.
- 4 (0.5%): entered the radius, reached 500-action limit (2 of them stayed inside until the limit without STOP: episodes 530, 1604).
- 48 (6.0%): never entered; STOP at final distance in [3, 4) m.
- 538 (66.9%): never entered; STOP at ≥ 4 m.
- 78 (9.7%): never entered; reached 500-action limit.
- Hindsight oracle "stop at any already-visited successful position" rescues at most 140 → SR ceiling +7.61 pts (56.28 → 63.89).
- Overlapping behaviour flags (failed vs successful episodes): ≥1 near-stationary forward attempt 18.7% vs 3.5%; ≥8 consecutive low-motion forward attempts 12.3% vs 0.8% (contains all 82 step-limit failures); revisit of a previous location 18.2% vs 9.1%; entered-then-left 17.2% vs 0.9%; late distance regression (≥50 actions after closest point, final ≥2 m worse) 21.0% vs 0.0%; unparseable outputs 0; action queues > 4: 0.
- 341 failures match none of the flags (cannot be explained by motion proxies; likely wrong room / wrong instance / misunderstood instruction).
- Case reviews: ep 433 stuck from step 19 (326 zero-displacement forwards); ep 211 inside radius at steps 43–52, emits forward,forward,STOP and leaves; ep 495 closest 3.01 m; ep 1121 multi-stair instruction never ascends; ep 730 wrong branch/floor (gym vs kitchen); ep 47 stops at a mirror 12 m from goal; ep 1590 wrong initial direction.
- The repo's own recommended experiment sequence: (1) stagnation + action-queue recovery; (2) route completion + STOP verification; (3) memory and route grounding, one change at a time, on separate development data, paired-episode comparisons, scene-level uncertainty (11 scenes).

## Workflow constraints the user stated
- Experiments run on the remote Linux server (2×4090); videos/results are pushed to GitHub; analysis and docs are read on a personal computer via GitHub. Frozen-model inference is validated; training has NOT been validated on this hardware.
- The user wants: a clear technical lineage ("方法传承思路"), then 3–5 candidate gaps, so they can pick the final implementation direction. Original hypothesis: keyframes kept in the memory queue are not effectively used, causing navigation failures.
