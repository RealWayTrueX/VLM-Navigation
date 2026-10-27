# Project context as of 2026-10-12 (ground truth from the team's repository; cite as "project records")

## Setup (unchanged)
- Course project → intended CVPR extension. Proposal: frozen VLM controller + frozen V-JEPA 2.1 memory + instruction checklist + STOP gate.
- Hardware: two RTX 4090 (24 GB). Formal baseline: pinned StreamVLN (upstream commit e48f6ff, checkpoint v1-3) on all 1,839 R2R-CE val_unseen episodes: SR 56.28%, SPL 0.5005, 6.54 h on two GPUs. 804 failures exhaustively classified (136 stop-after-entering, 4 limit-after-entering, 48 stop-never-entered-near, 538 stop-never-entered-far, 78 limit-never-entered).
- StreamVLN memory mechanism (verified in code): KV cache reset every 32 actions; the first generation of each new session gets 8 memory frames sampled uniformly (stride = session_start // 8) from all earlier observations, 196 tokens each, RGB only (depth/pose/intrinsics ignored by the pinned encode_rgbd). The prompt of a non-initial session appends the sentence "These are your historical observations <memory>." At step 0 there is no memory and no sentence.

## G1 diagnostic: implemented and partially run (branch online-debug, commits fb7bd5a, aeac0b2, 9f70cdd)
`run_eval.sh --memory-mode` changes only what fills the 8 memory slots; everything else fixed. Modes:
- uniform (upstream, default), none (no frames AND the memory sentence removed), recent (8 frames right before the session), oracle (own earlier frames chosen with the ground-truth reference path: per route node the frame within 2 m best aligned with route direction, uniform fill), foreign (8 views rendered along another episode's reference path in the same scene, different route, goal ≥3 m away; format identical).
Paired analysis script: ΔSR with episode bootstrap and scene-cluster bootstrap (11 scenes), exact McNemar, outcome-category transitions, first-divergence action, determinism check (actions 1–32 must be identical in all modes because memory first enters at the generation for observation 32).

### Results so far
**Full 1,839 episodes, mode `none`** (run g1_full_none, 0 technical errors, determinism check 0 mismatches):
- SR 56.28 → 12.56 (Δ −43.72 pp, episode-bootstrap 95% CI [−46.22, −41.11]; scene-cluster CI [−48.48, −39.57]); SPL 50.05 → 6.93; final distance 4.86 → 7.09 m.
- Oracle SR (ever within 3 m) went UP: 63.89 → 76.73 (+12.83 pp).
- Success flips +66 / −870; McNemar p ≈ 8e−180.
- **STOP collapse**: 1,375 / 1,839 episodes (74.8%) hit the 500-action limit vs 82 in the baseline. Median steps 60 → 500; mean 86 → 423.5. Outcome transitions from baseline success (1,035): 165 stayed success, 638 → limit_after_entering, 112 → limit_never_entered, 108 → stop_after_entering, 12 → stop_never_entered_far. Among the 464 `none` episodes that did emit STOP, 231 succeeded (49.8%) and 161 stopped after entering the goal region — i.e. when the agent stops at all, its success rate is close to the baseline's rate among stoppers (58.9%).
- First divergence: median 0 actions after memory entered; 1,200 of 1,795 diverge at exactly action 32 (the first action of the first memory session); 1,502 within the first 4-action chunk.
- Cost: mean wall 24.9 → 119.8 s/episode (because of 500-step episodes); model calls 21.8 → 106.
**20-episode stage (fixed engineering subset; underpowered)**: baseline SR 35%; none 15% (14/20 hit the limit); oracle 50% (+4/−1 flips; 6/20 action sequences identical; oracle frames overlap the uniform frames in 6.22 of 8 slots on average, so on average only ~1.8 slots changed); foreign 35% (+3/−3 flips; 17/20 diverge within the first chunk; episodes still stop normally, step counts similar to baseline; pose restore error 0.0; render 0.088 s/episode).
**Pending**: full `oracle` and full `foreign` (queued on the server, ~6.5 h each on two GPUs).

### Current interpretation (team's working hypothesis, to be checked against literature)
Removing memory does not primarily break route following; it breaks the STOP decision. The model has never seen a non-initial session without the memory sentence/frames: a memory-less session looks like an episode start, so the agent's sense of progress resets and it keeps going. Hence `none` conflates (a) loss of memory information and (b) an out-of-distribution prompt format at session boundaries. `foreign` (format preserved, wrong content) is the clean test of content use; on 20 episodes it matched the baseline SR. The pre-registered decision table did not anticipate the STOP-collapse mechanism and needs an amendment plus format-preserving null controls (e.g., `current`: 8 copies of the session-start frame; `shuffle`: own uniform frames in a seeded random order) and stop-specific endpoints (limit-hit rate; SR among stoppers).

## Candidate gaps from the earlier survey (G1–G5)
G1 diagnostic (running); G2 training-free instruction/progress-aware memory re-selection inside StreamVLN; G3 comparative STOP verifier on the frozen policy with false-STOP/false-reject accounting on full val_unseen; G4 retrieval keyed to unresolved instruction conditions + verification (proposal core; frozen Qwen2.5-VL-7B as sidecar judge); G5 offline indoor view re-ID benchmark V-JEPA 2.1 vs DINOv2 vs SigLIP.

## What the user asked now
1. Reassess plan in light of G1 results; decide what to change; also look at top-venue papers AND their open-source code for things worth borrowing.
2. Are the gaps real and CVPR-level memory-optimization work? What becomes possible with HPC (e.g., 8×A100/H100) versus what 2×4090 can do? The user is reading "RSI" = Recursive/Reflective Self-Improvement; they want well-sourced RSI methods that could be integrated as a small additional experiment branch WITHOUT changing the original scheme (one branch is finished, two are queued; a third small branch is acceptable).
3. A bilingual HTML overview that is faithful to the real experiments and code.
