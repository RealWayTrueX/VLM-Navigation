# Project context brief for researchers (read after researcher.md)

This brief summarizes the VLM-Navigation project so that every researcher starts from the same facts. Everything below marked "project record" was measured by the project itself; do not re-research it. Your job is the *literature*: verify papers, chase citations, and extract what matters for the project. Do NOT put any local file-system paths (anything starting with /home or /mnt) or server addresses into your notes; the notes may later be committed to a public repo whose checks reject such strings.

## 1. The system under study (project record)

- Policy: **StreamVLN** (InternRobotics, upstream commit e48f6ff, checkpoint v1-3 "StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3"), ~8B parameters: SigLIP-so400m vision encoder + Qwen2-7B LLM (LLaVA-Video-7B lineage). Despite the name "qwen_1_5" it is NOT a 1.5B model. arXiv 2507.05240.
- The policy is **frozen**: no training, no LoRA, and the prompt template is **not changed** (G1 showed that merely deleting the memory sentence collapses the model; see below).
- Benchmark: R2R-CE `val_unseen`, data version R2R_VLNCE_v1-3, **1,839 episodes in 11 Matterport3D scenes** (18–300 episodes per scene). Observation 640×480 RGB, HFOV 79°, camera height 1.25 m. Actions: forward 0.25 m, turn left/right 15°, STOP. Episode limit **500 steps**. Success = the agent executes STOP with geodesic distance to goal **< 3 m**. Depth, pose and intrinsics are available from Habitat but the frozen `encode_rgbd` ignores them (RGB only).
- Inference mechanics (verified line by line in the upstream code): the model generates an action chunk of 1–4 actions per call; every **32 actions the KV cache is reset** and a new "session" starts. At the start of every non-initial session the prompt receives **8 memory frames** uniformly sampled from all previous frames (stride = session start step ÷ 8), each compressed to 196 tokens, preceded by the sentence "These are your historical observations". **Steps 0–31 have no memory at all**, so any memory-only intervention must leave the first 32 actions identical to baseline (this is the project's built-in determinism check: 0 mismatches across all G1 modes). In training data, non-initial windows ALWAYS carry the 8-frame memory block; a memory-less non-initial window never occurs in training.
- Hardware: one Ubuntu 24.04 server with **2 × RTX 4090 (24 GB each)**, 62 GiB RAM, CUDA 11.8, Torch 2.1.2, Transformers 4.45.1, FlashAttention 2.6.3, Habitat-sim 0.2.4, Python 3.9. One copy of StreamVLN per GPU; Torch peak ≈ 17.6 GiB allocated / 22.3 GiB reserved per process. The full 1,839-episode evaluation takes ≈ 6.5 h on both GPUs (24.9 s/episode, 21.8 model calls/episode, mean 86 steps, median 60, P90 113). A sidecar model (e.g., frozen Qwen2.5-VL-7B as a judge) can live on the second GPU if the policy runs on one GPU, at the cost of doubling wall-clock.
- Separate HPC (H200, Slurm) access exists only occasionally; **on the dual 4090s no finetuning of any kind is planned**. Finetuning (memory dropout / progress token) is a later stage when HPC is available. Cost anchors from the earlier survey: StreamVLN full recipe ≈ 1,500 A100 GPU-h (arXiv 2507.05240v2); DecoVLN ≈ 600 GPU-h on 8×A800 (arXiv 2603.13133v3).

## 2. Baseline and failure analysis (project record)

Baseline (2026-09-16, full val_unseen): **SR 56.28 %, SPL 0.5005, OSR 63.89 %**, timeout (never STOP, hit 500 steps) 4.46 %, SR among episodes that stopped 58.9 %, forced-stop SR (score timeouts at their final position) 56.4 %. Authors report 56.4 / 50.2.

The 804 failures fall into five exclusive outcome classes:

| outcome | n | % of failures | meaning |
|---|---:|---:|---|
| stop_after_entering | 136 | 16.9 | entered the 3 m circle at some point, but STOPped outside it |
| limit_after_entering | 4 | 0.5 | entered the circle, never STOPped, hit 500 steps |
| stop_never_entered_near | 48 | 6.0 | closest approach 3–4 m, then STOPped |
| stop_never_entered_far | 538 | 66.9 | STOPped ≥ 4 m away (wrong direction/room) |
| limit_never_entered | 78 | 9.7 | never approached, hit 500 steps |

So 140 failures (17.4 %) "got there but did not stop right" (hindsight ceiling for any STOP-verification method: SR 56.28 → 63.89, **+7.61 pp**), and 664 (82.6 %) never got near the goal. Behaviour flags (failures vs successes): ≥ 1 "forward with displacement < 2.5 cm" 150 vs 36; ≥ 8 consecutive low-displacement forwards 99 vs 8 (includes all 82 timeouts); leave-and-return to an old place 146 vs 94; entered circle then left 138 vs 9; "late regression" (≥ 50 more steps after closest point and final distance worsens ≥ 2 m) 169 vs 0; 341 failures hit no flag at all (wrong room, wrong object, missed "go upstairs" — rule-based flags cannot see these).

## 3. G1 memory counterfactual diagnostics (project record; 2026-10-10 → 10-14)

Only the content of the 8 memory slots at each session boundary was changed via `--memory-mode`; everything else fixed. Each mode = full 1,839 episodes, paired per episode with baseline (bootstrap CIs, exact McNemar).

| mode | what is in the 8 slots | SR % | SPL×100 | OSR % | ΔSR pp [CI] | timeout % | SR among stoppers % | forced-stop SR % |
|---|---|---:|---:|---:|---|---:|---:|---:|
| uniform (baseline) | upstream rule, 8 uniformly sampled own frames | 56.28 | 50.05 | 63.89 | — | 4.5 | 58.9 | 56.4 |
| oracle ◇ | own frames, but chosen with the reference path (closest to route) | 55.36 | 49.15 | 64.38 | −0.92 [−2.39, +0.65], p = 0.29 | 5.2 | 58.4 | 55.6 |
| shuffle (seed 0) | own 8 frames, order shuffled | 52.31 | 47.02 | 61.01 | −3.97 [−5.82, −2.17] | 4.4 | 54.7 | 52.5 |
| foreign ◇ | 8 rendered frames of ANOTHER route in the same scene (goal ≥ 3 m away) | 44.43 | 40.01 | 52.53 | −11.85 [−13.92, −9.84] | 3.7 | 46.1 | 44.5 |
| current | 8 copies of the session-start frame (format kept, zero history info) | 39.53 | 30.19 | 72.16 | −16.75 [−19.20, −14.30] | 18.6 | 48.6 | 41.4 |
| none | no frames AND the memory sentence removed | 12.56 | 6.93 | 76.73 | −43.72 [−46.22, −41.11] | 74.8 | 49.8 | 26.1 |

◇ = uses a reference path → diagnostic only, never a method. Still to run: black (8 black images), shuffle seed 1, reverse.

STOP endpoints: episodes that never STOPped: uniform 82, oracle 96, shuffle 80, foreign 68, current 342, none 1,375. "Entered circle then stopped wrong" among stoppers: uniform 136, current **416**, none 161. Median steps: uniform 60, current 96, none 500. "Reached the goal but never stopped": uniform 2, current 34, none 249. Action sequence identical to baseline for the whole episode: oracle 465 episodes (25.8 %), shuffle 209, foreign 125, current 89, none 9; in `none`, 1,200 / 1,795 episodes diverge exactly at action 32 (first memory entry).

Interpretation ladder (descriptive, interventions are not nested): none → current ≈ 27 pp = **format effect** (the mere presence of the memory block + sentence); current → foreign ≈ 4.9 pp = "frames must look like a traversed history"; foreign → uniform ≈ 11.85 pp = own content; uniform → shuffle ≈ 4 pp = temporal order; uniform → oracle ≈ 0 = no headroom for re-selecting own frames.

Key findings:
1. The frozen policy **does read memory content and order** (foreign −11.85 pp with normal stopping behaviour → a "where to go" effect; shuffle −3.97 pp).
2. **Re-selecting its own frames gives no headroom** (oracle ≈ 0; oracle frames overlap 5.39/8 slots with uniform on average). Therefore "training-free memory frame re-selection" (G2) and a Frame-Voyager-style policy-scored selector (RSI branch B1) are recorded as expected-null and not pursued.
3. **STOP collapse without memory is mostly a format effect**: with no memory block the model behaves as if the episode just started and never stops (74.8 % timeouts); keeping the block with zero-information frames (`current`) brings timeouts back to 18.6 %. Root cause: in training, the memory block is a correlate of "the episode has been running for a while" (STOP is almost always supervised inside a memory-carrying window for median-60-step R2R-CE trajectories). Hypothesised mechanism: "the memory block acts as an episode-stage cue, and the stage cue gates STOP".
4. `current` is even worse than `foreign` (8 identical frames read as "no progress"; wrong stops after entering rise 136 → 416): the model also requires memory frames to look like a traversed path.
5. OSR rising under `none` (63.89 → 76.73) is mechanical (wandering 500 steps passes within 3 m more often).

Reporting rules adopted after G1: any SR change must be accompanied by timeout rate, SR among stoppers and forced-stop SR; `none` ΔSR may only be quoted as an upper bound; literature numbers must carry arXiv IDs; author-reported numbers, project diagnostics and project formal benchmark are stated separately; 20-episode results are never used for interpretation.

## 4. Gaps as of 2026-10-14 (project record)

- G1 memory counterfactual diagnostics: done (analysis core of the paper).
- G2 training-free memory re-selection: **no-go**.
- G3 STOP verification on the frozen policy (frozen Qwen2.5-VL-7B judge on GPU1, triggered only on STOP, comparative rather than absolute judgement, abstain on inconsistency; validated offline first on `current`'s 416 wrong stops; pre-registered endpoints: false-STOP count, false-reject rate on the 1,035 baseline successes, SR/SPL under both scorings): **strengthened, next main line** (merged with RSI branch B2: self-labelled STOP gate using the DAgger script's ≥ 3 m privileged rule on the train split).
- G4 retrieval of past views conditioned on the unresolved instruction clause + verification: still open, but the story becomes "external evidence verifier" rather than "memory augmentation".
- G5 offline indoor view re-identification benchmark (V-JEPA 2.1 vs DINOv2 vs SigLIP): unchanged, low priority.
- Optional P2 "memory-mode self-consistency STOP gate": when the policy emits STOP at a session boundary, re-run that boundary once with another in-distribution memory (recent/shuffle) and accept STOP only if both agree.
- Explicitly rejected: cross-episode memory accumulation on val_unseen (11 scenes, ~167 episodes/scene → unseen stops being unseen); test-time LoRA; sidecar VLM self-judged success driving updates; changing the prompt template.
- Paper narrative (CVPR target): "mechanism + transferable training-free fix + replication on a second checkpoint". Peer papers (NavForesee, DecoVLN, AwareVLN, JanusVLN, NavFoM, NaVILA) use R2R-CE + RxR-CE, 15–22 baseline rows, 3–5 ablation tables, almost never report seeds/variance, STOP accuracy or episode length. SOTA 65–66 SR. Nobody in the literature has done inference-time memory counterfactuals on a frozen video-LLM navigator and reported timeout rates.
- HPC stage idea: retrain StreamVLN with **memory dropout** (randomly drop the memory block in non-initial windows during training) and/or an explicit **progress / stage token**, then re-run `none`: if STOP no longer collapses, the G1 mechanism becomes causal.

## 5. Papers ALREADY covered by the earlier surveys (2026-10-10 and 2026-10-12)

Do not re-survey these from scratch; cite them only when needed and prefer finding NEW work or going deeper where indicated. (arXiv IDs.) StreamVLN 2507.05240; NaVid 2402.15852; Uni-NaVid 2412.06224; NaVILA 2412.04453; JanusVLN 2509.22548; NavFoM 2509.12129; NavForesee 2512.01550; DecoVLN 2603.13133; Dual-Anchoring 2604.17473; InternVLA-N1 2512.08186; Efficient-VLN 2512.10310; NavMorph 2506.23468; ImagineNav++ 2512.17435; DreamNav 2509.11197; Sparse video generation for beyond-the-view VLN 2602.05827; Goal2Pixel 2606.01621; AdaGeoVLN 2609.18789; HarnessVLN 2609.15195; C2Nav 2609.15142; REALM 2607.03792; LiveVLN 2604.19536; BudVLN 2602.06356; Mind the Gap 2308.03244; EvoMemNav 2606.03509; HAM-VLN 2607.29600; Three-Step Nav 2604.26946; UniGoal 2503.10630; CLOSER-VLN 2606.28397; CMMR-VLN 2603.07997; 3D-Mem 2411.17735; HiMemVLN 2603.14807; CA-Nav 2412.10137; VLN-R1 2506.17221; Nav-R1 2509.10884; CorrectNav 2508.10416; ReflectVLN 2607.12680; AgentVLN 2603.17670; GPT-6-Astra 2609.20116; VTM-Nav 2607.14514; Dynam3D 2505.11383; ETPNav 2304.03047; GridMM 2307.12907; DUET 2202.11742; SG-Nav 2410.08189; InstructNav 2406.04882; Mem2Ego 2502.14254; TopV-Nav 2411.16425; TopoNav 2509.01364; MapNav 2502.13451 (only briefly); OVER-NAV 2403.17334 (only briefly); VLN-Zero 2509.18592; MSNav 2508.16654; MM-Nav 2510.03142; PROSPECT 2603.03739; Spatial-VLN 2601.12766; DV-VLN 2601.18492; What Limits VLN 2605.13328; VLN-MME 2512.24851; IVLN 2210.03087; GSA-VLN 2501.17403; FSTTA 2311.13209; Self-Monitoring 1901.03035; Regretful Agent 1903.01602; L2Stop 2009.13112; Safe-VLN 2311.02817; Behavioral analysis of VLN agents 2307.10790; Diagnosing VLN 2103.16561; Frame-Voyager 2410.03226; AKS 2502.21271; BOLT 2503.21483; MDP3 2501.02885; VisualRouter 2607.28463; Q-Frame 2506.22139; DAFS 2607.15689; TimeChat-Online 2504.17343; ReKV 2503.00540; FlashBack 2610.01192; Focus 2510.27280; VideoAgent 2403.10517; ReMEmbR 2409.13682; Embodied-RAG 2409.18313; KARMA 2409.14908; MemoryVLA 2508.19236; WMNav 2503.02247; ApexNav 2504.14478; StreamingLLM 2309.17453; Hase et al. counterfactual replacement 2106.00786; Causal confusion 1905.11979; Huang et al. self-correction 2310.01798; ReAP 2506.02158; Reflective test-time planning 2602.21198; V-JEPA 2 2506.09985; V-JEPA 2.1 2603.14482; PiJEPA 2603.25981; Worth Remembering 2606.03787; AnyLoc 2308.00688; SelaVPR 2402.14505; TVBench 2410.07752; VBenchComp 2505.14321; LIBERO-Plus 2510.13626.

Earlier conclusions in one line each: (a) video-LLM history memory went "all frames → uniform 8 → instruction-scored selection", always with retraining; (b) video-understanding keyframe selection is portable but "relevance-only top-k loses to uniform"; (c) stop/goal verification: OSR–SR gap is stable at 7–12 pp, verifiers recover a third to a half of it, absolute "have I arrived?" judgements hurt (C2Nav 31 → 21); (d) JEPA/world models are used for planning and write-gating, never for VLN-CE memory retrieval or stop verification.

## 6. The ten papers the project lead asked to be verified (claims as given to us — treat as unverified)

1. "VISTA: A Visual Harness for Reasoning in an Interactive World" (arXiv 2026) — claimed: lossless visual memory; agent can actively inspect (look back at specific earlier frames, zoom into regions) through an external interface.
2. "ViLoMem: Agentic Learner with Grow-and-Refine Multimodal Semantic Memory" (claimed CVPR 2026) — claimed: plug-and-play dual-stream memory (logic + visual), closed-loop self-reflection turning perception/logic errors into structured guidelines.
3. "DecoVLN: Decoupling Observation, Reasoning, and Correction for Vision-and-Language Navigation" (claimed CVPR 2026) — claimed: decouples observation, reasoning, correction; independent correction module evaluates trajectory plausibility and corrects drift.
4. "MemoryVLN: Memory-Augmented Vision-Language Navigation" (claimed ICLR 2026 / OpenReview) — claimed: spatial-intelligence memory (local scene graph with object entities) + trajectory memory (history actions visualised top-down).
5. "MapNav: A Novel Memory Representation via Annotated Semantic Maps for Vision-and-Language Navigation" (claimed ACL 2025) — claimed: annotated semantic map as memory; aggregates observations into a global grid.
6. "OVER-NAV: Elevating Iterative Vision-and-Language Navigation with Open-Vocabulary Detection and StructurEd Representation" (claimed CVPR 2024) — claimed: open-vocabulary detection builds a structured environment memory for iterative navigation.
7. "Towards Long-Horizon Vision-Language Navigation: Platform, Benchmark and Method" (MGDM; claimed CVPR 2025) — claimed: LH-VLN; CoT + dynamic long/short-term memory for consistency across sub-tasks.
8. "ESceme: Vision-and-Language Navigation with Episodic Scene Memory" (claimed IJCV 2024 / CVPR 2023) — claimed: episodic scene memory recalls earlier visits to a region to fill in unseen views.
9. "Continual Vision-and-Language Navigation" (claimed BMVC 2025 / arXiv 2024) — claimed: Episodic Self-Replay (ESR) and Perplexity Replay (PerpR) for selecting valuable navigation memories.
10. "Do Visual Imaginations Improve Vision-and-Language Navigation Agents?" (claimed CVPR 2025) — claimed: generate landmark images from the instruction with a diffusion model before navigating; match current view against them.

The lead's architectural sketch to evaluate against the literature: wrap frozen StreamVLN with a lightweight external reasoner; intervene only when a "hesitation" metric fires (flat action distribution, looping in place); on trigger, retrieve key frames from the last ~50 steps (filter corridors, keep junctions/landmarks), and feed the extracted spatial relations to StreamVLN as a text prompt ("you passed the first door at step 10; this is the second door; per the instruction, STOP"). Note the project constraint: the StreamVLN prompt template cannot be changed, so text injection into StreamVLN itself is NOT allowed under the current rules; injection would have to go through the 8 memory slots (images) or through an external gate that filters/overrides actions.

## 7. Conventions for your notes

- Every number carries an arXiv ID or URL. State venue only if confirmed on a conference page / OpenReview / CVF open access; otherwise write "venue unconfirmed".
- For each paper record: does it exist as described? exact title/ID/venue; base model; benchmark + split + episode count; training-free or retrained (and compute if given); whether a FROZEN trained policy was used; memory representation; numbers (author-reported); what it does NOT report (seeds, STOP accuracy, episode length, timeouts).
- Mark [secondary], [abstract only], [unverified], [recalled] exactly as the earlier notes did.
- Say explicitly when a paper from the list does not exist or is misdescribed, and name the closest real paper(s).
- Always relate findings back to the project's questions: STOP collapse / stage cue, timeouts, 804 failure categories, frozen policy + dual 4090, no prompt changes, later HPC finetuning (memory dropout / progress token).
