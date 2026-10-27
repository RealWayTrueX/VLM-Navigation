# Video/Streaming VLM-based VLN: How Visual History/Memory Is Represented and Selected (2024–2026)

Research-process notes for the report writer:
- Primary sources were arXiv HTML/abs pages, read via WebFetch. The arXiv PDF endpoint, api.semanticscholar.org and direct curl to arxiv.org were blocked by the egress proxy, so the "cited-by" list of StreamVLN could NOT be pulled from Semantic Scholar; citing papers were found via web search instead.
- One page could not be read because the fetch proxy rate-limited it: StageVLN (https://arxiv.org/html/2610.05664v1). Its content is therefore absent below.
- Several long HTML pages were only partially surfaced by the fetch tool (results/appendix sections of Uni-NaVid, NaVILA, Nav-R1, NavMorph). Where a number comes from a *third-party table* (e.g., StreamVLN's Table I quoting NaVILA/Uni-NaVid), this is stated explicitly.
- "LaViN", "LongVLN" and "Falcon" (as VLN papers) could not be located with the search queries used; see Gaps.

---

## Key Question 1 — Per-paper memory/history mechanism (frames, sampling, tokens, refresh, instruction-awareness, ablations)

### Takeaway
Every end-to-end video-LLM VLN policy from NaVid (2024) through StreamVLN/Efficient-VLN/PROSPECT (2025–26) stores history either as *all frames with heavy per-frame token compression* (NaVid: 4 tokens/history frame; Uni-NaVid: 64/4/1 hierarchy; NavFoM: 64 current / 4 history) or as a *fixed-size, uniformly (or recency-) sampled subset* (NaVILA: uniform sample of t frames incl. the first; StreamVLN: sliding window of 8 dialogue turns + 8 uniformly sampled memory frames; Efficient-VLN: 16 uniformly sampled frames; PROSPECT: window N=8 + 8 uniform keyframes compressed to 1 token each; DecoVLN: K=8 selected frames + last 4 frames). Only NavFoM (recency-weighted "forgetting curve"), DecoVLN (instruction-relevance + diversity + temporal-coverage scoring) and AdaGeoVLN (instruction-relevance + confidence + novelty scoring over geometry KV states) make the selection non-uniform; of these only DecoVLN and AdaGeoVLN are instruction-aware.

### Cited Findings

**NaVid (RSS 2024, arXiv 2402.15852)**
- Every frame in the observation history is encoded; "we represent each frame with one instruction-queried visual token and several instruction-agnostic visual tokens"; "we set the number of instruction-agnostic tokens to 64 for the current frame while 4 for each historical frame" (EVA-CLIP encoder; Q-Former produces instruction-aware queries; LLM = Vicuna-7B). — [NaVid arXiv HTML](https://arxiv.org/html/2402.15852)
- Navigation-action training videos keep all frames, "mostly smaller than 300 frames"; inference "requires about 1.2 to 1.5 seconds to output one action per frame"; training on 24 A100 for ~28 h (672 GPU-h). — [NaVid arXiv HTML](https://arxiv.org/html/2402.15852)
- R2R-CE val-unseen: NE 5.47, OS 49.1, SR 37.4, SPL 35.9, TL 7.63. — [NaVid arXiv HTML](https://arxiv.org/html/2402.15852)
- MapNav reports NaVid's memory grows to 276 MB at 300 steps and that "Navid accumulates all historical RGB observations". — [MapNav arXiv HTML](https://arxiv.org/html/2502.13451)
- NaVid's history-token ablation (Sec. V-D) was not surfaced by the fetch (page truncated) — see Gaps.

**Uni-NaVid (RSS 2025, arXiv 2412.06224)**
- Each frame → 256 patch tokens; grid pooling to 64 tokens for the current frame (α_curr=2), 4 tokens per short-term frame (α_short=8), 1 token per long-term frame (α_long=16); "For each frame, we extract 64 visual tokens using the vision encoder". — [Uni-NaVid arXiv HTML](https://arxiv.org/html/2412.06224)
- Short-term buffer B = 64 frames (frames in [T−B, T)); older frames go to long-term memory where adjacent long-term tokens are merged when cosine similarity exceeds τ = 0.95, keeping history "in a highly compact form (with a length of M ≪ T−B−1)". Online: only boundary tokens need re-pooling each step. — [Uni-NaVid arXiv HTML](https://arxiv.org/html/2412.06224)
- Design rationale: "recent observations are more critical for navigation". Speed: "5 Hz" / "0.2 seconds per inference". LLM = Vicuna-7B. — [Uni-NaVid arXiv HTML](https://arxiv.org/html/2412.06224)
- R2R-CE val-unseen (as quoted in StreamVLN Table I, labelled "UniNaVid†" = trained with extra data): NE 5.58, OS 53.3, SR 47.0, SPL 42.7; RxR-CE NE 6.24, SR 48.7, SPL 40.9. — [StreamVLN v1 HTML, Table I](https://arxiv.org/html/2507.05240v1)
- Uni-NaVid's own α / B ablations are "in the supplemental material" and were not surfaced — see Gaps.

**NaVILA (RSS 2025, arXiv 2412.04453)**
- History: the model will "uniformly sample frames from the preceding t-1 frames, ensuring the first frame is always included"; Fig. 3 caption: the authors "tested configurations with 8 to 64 frames for t"; history vs. current frame distinguished by text cues in the prompt. Built on VILA. — [NaVILA arXiv HTML](https://arxiv.org/html/2412.04453)
- Efficient-VLN characterises NaVILA as re-processing "8 frames per step" and using parameter quantisation "at the expense of navigation performance". — [Efficient-VLN arXiv HTML](https://arxiv.org/html/2512.10310)
- R2R-CE val-unseen: NE 5.22, OS 62.5, SR 54.0, SPL 49.0; RxR-CE NE 6.77, SR 49.3, SPL 44.0, nDTW 58.8 (NaVILA Table I). — [NaVILA arXiv HTML](https://arxiv.org/html/2412.04453) ; StreamVLN Table I lists the same NaVILA† numbers and a no-extra-data NaVILA row of NE 5.37 / OS 57.6 / SR 49.7 / SPL 45.5. — [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)
- NaVILA's Appendix A3 "Different Memory Sizes" ablation exists in the table of contents but its numbers were not surfaced — see Gaps.

**StreamVLN (ICRA 2026, arXiv 2507.05240)** — see Key Question 2 for full detail.

**VLN-R1 (arXiv 2506.17221)**
- Long-Short Memory Sampling (Eq. 6): short-term frames sampled every δ1 frames within the last M steps; the remaining history sampled every δ2 > δ1 frames; "16 images per instance (generating 4.1K tokens)". Values of M, δ1, δ2 not stated. Backbone Qwen2-VL 2B/7B; 7B trained on 8× A800 (SFT 36 h; RFT ~12 h/epoch). — [VLN-R1 arXiv HTML](https://arxiv.org/html/2506.17221)
- Motivation quotes: "Uniform sampling weights all past frames equally, ignoring the relevance of recent observations" and "exponential decay over-prioritizes proximity, losing long-term context critical in Navigation". — [VLN-R1 arXiv HTML](https://arxiv.org/html/2506.17221)
- Ablation (Table 3b, R2R val-unseen, SR / OS): Average Sampling 8 frames 20.8 / 28.9; Average Sampling 16 frames 22.0 / 31.3; Exponential Decay 23.8 / 34.3; Long-Short Memory 24.9 / 31.7. — [VLN-R1 arXiv HTML](https://arxiv.org/html/2506.17221)
- Main R2R-CE val-unseen: 2B SR 25.6 / OS 37.5 / SPL 20.5 / NE 10.2; 7B SR 30.2 / OS 41.2 / SPL 21.8 / NE 7.0. (Note: evaluated in the authors' own VLN-Ego setting; numbers are far below NaVILA/StreamVLN.) — [VLN-R1 arXiv HTML](https://arxiv.org/html/2506.17221)

**JanusVLN (arXiv 2509.22548, v2 Feb 2026)**
- Dual implicit memory = KV caches, not frames: semantic memory = Qwen2.5-VL vision-encoder KV; spatial-geometric memory = VGGT encoder + fusion-decoder KV. History = M_initial (first 8 frames, kept permanently as "Attention Sinks") + M_sliding (FIFO of the most recent 48 frames). Fusion F_t = S'_t + λ·MLP(G'_t), λ = 0.2. Selection is not instruction-aware. — [JanusVLN arXiv HTML](https://arxiv.org/html/2509.22548)
- Memory-type ablation (R2R-CE val-unseen NE/OS/SR/SPL): full 5.17/58.0/52.8/49.2; w/o spatial memory 6.58/54.3/47.0/40.9; w/o semantic memory 6.75/53.1/45.5/40.0; w/o both 7.85/36.9/24.8/16.8. Window-size / initial-frame ablation section was cut off in the fetched text. — [JanusVLN arXiv HTML](https://arxiv.org/html/2509.22548)
- R2R-CE val-unseen: JanusVLN (extra data) NE 4.78 / OS 65.2 / SR 60.5 / SPL 56.8; JanusVLN* (no extra data) 5.17 / 58.0 / 52.8 / 49.2. RxR-CE: 6.06 / SR 56.2 / SPL 47.5 / nDTW 62.1. Backbone Qwen2.5-VL-7B + VGGT; real-world inference on a remote A10 GPU; baseline VGGT OOMs on a 48 GB GPU at 48 frames. — [JanusVLN arXiv HTML](https://arxiv.org/html/2509.22548)
- Critique of frame-storing methods: they "necessitate reprocessing the entire history of observations" each step, causing "significant redundant computation"; explicit textual memory "grows exponentially as navigation time increases". — [JanusVLN arXiv HTML](https://arxiv.org/html/2509.22548)

**Nav-R1 (arXiv 2509.10884)**
- Only statement found on history: the slow system "aggregates visual history into compact memory states"; fast system "executes short-horizon actions with low latency"; the two "coordinated asynchronously". No frame counts, sampling, or history ablations were surfaced; R2R-CE row of Table III was not in the fetched text (HM3D-OVON val-unseen SR 42.2 / SPL 20.1 was). — [Nav-R1 arXiv HTML](https://arxiv.org/html/2509.10884)

**NavFoM / "Embodied Navigation Foundation Model" (arXiv 2509.12129)**
- Budget-Aware Temporal Sampling (BATS): history frames sampled under a token budget using an exponential "forgetting curve" P(t) = (1−ε)e^{k(t−T)/T} + ε, ε = 0.1, k solved offline by Brent's method; constraint ((4+1)E_frame + (64+1))N ≤ B_token. 64 fine tokens for the latest observation, 4 coarse tokens per history frame; TVI tokens add learnable base + time + angle embeddings. Budgets B = 1024 / 2048 in ablations, 1600 for real-world. — [NavFoM arXiv HTML](https://arxiv.org/html/2509.12129)
- Motivation: uniform sampling "often fails to adequately capture recent observations due to a lack of short-term context". — [NavFoM arXiv HTML](https://arxiv.org/html/2509.12129)
- Ablation (Table 6, RxR val-unseen, 4 cameras; NE/SR/SPL/nDTW): B=1024 Uniform 5.33/59.7/49.6/57.9; Linear 5.28/61.2/50.9/58.9; BATS 4.98/62.5/53.9/64.1. B=2048 Token Merging 5.01/63.2/54.9/64.4; Uniform 4.90/62.4/54.0/63.9; Linear 4.89/63.0/54.6/64.8; BATS 4.74/64.4/56.2/65.8. Halving the budget costs BATS only 1.4% nDTW vs 6.0% for uniform. — [NavFoM arXiv HTML](https://arxiv.org/html/2509.12129)
- R2R-CE val-unseen: 4-view NE 4.61 / OS 72.1 / SR 61.7 / SPL 55.3; single-view NE 5.01 / OS 64.9 / SR 56.2 / SPL 51.2. LLM Qwen2-7B with DINOv2 + SigLIP encoders; trained on 56× H100 for ~72 h (4,032 GPU-h); inference on a remote RTX 4090, "at most 0.5 seconds" per 8-waypoint trajectory at a 1600-token budget. — [NavFoM arXiv HTML](https://arxiv.org/html/2509.12129)

**InternVLA-N1 ("Ground Slow, Move Fast", arXiv 2512.08186, Dec 2025)**
- System 2 "takes as input a sequence of egocentric RGB images along with the language instruction"; history frame count, sampling and tokens per frame for System 2 are NOT stated; the Q-Former compression to 32 tokens applies to System 1. No history ablation. — [InternVLA-N1 arXiv HTML](https://arxiv.org/html/2512.08186v1)
- R2R-CE val-unseen NE 4.05 / OS 70.7 / SR 64.3 / SPL 58.5; RxR-CE NE 4.58 / SR 61.4 / SPL 51.8 / nDTW 70.0. Backbone Qwen2.5-VL-7B (vision encoder + LLM unfrozen, 1 epoch); runs "on a remote server with an RTX 4090 GPU, occupying 20GB memory"; System-2 latency drops "from 1.1s to 0.7s" with KV-cache reuse. — [InternVLA-N1 arXiv HTML](https://arxiv.org/html/2512.08186v1); checkpoints at [HF InternVLA-N1-DualVLN](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN)

**Efficient-VLN (arXiv 2512.10310)**
- Keeps N = 16 historical frames in context; default sampler "uniformly samples a fixed number of frames across the entire history"; alternative sliding-window sampler with stride 4. Unrotated (pre-RoPE) KV tensors are cached and offloaded to CPU; only sampler-selected segments are reloaded and RoPE is applied with contiguous position IDs; only the current frame is encoded per step. Selection is NOT instruction-aware; no token compression described. — [Efficient-VLN arXiv HTML](https://arxiv.org/html/2512.10310)
- Sampling ablation (Table 4; R2R-CE SR/SPL ; RxR-CE SR/SPL): train-sliding/test-sliding 66.6/57.6 ; 71.3/56.8 — train-sliding/test-uniform 63.8/55.6 ; 68.2/54.3 — train-uniform/test-sliding 72.2/64.1 ; 74.1/59.3 — train-uniform/test-uniform 73.2/65.0 ; 75.6/60.0. The paper says uniform "achieves superior performance" due to "broad coverage of the history". No ablation on the number of history frames. — [Efficient-VLN arXiv HTML](https://arxiv.org/html/2512.10310)
- R2R-CE val-unseen NE 3.29 / OS 78.2 / SR 73.2 / SPL 65.0; RxR-CE NE 3.18 / SR 75.6 / SPL 60.0. Backbone Qwen3-VL-8B (frozen ViT); 544 GPU-h on 2×8 H200; inference on a single H200 FP16: 159 ms/step vs 898 ms (no cache), 221 ms (StreamVLN), 472 ms (DualVLN). — [Efficient-VLN arXiv HTML](https://arxiv.org/html/2512.10310)
- Critique: StreamVLN "must recompute its global memory at the window boundary, which causes periodic latency spikes", and its multi-turn packing "causes action leakage". — [Efficient-VLN arXiv HTML](https://arxiv.org/html/2512.10310)

**PROSPECT (arXiv 2603.03739, Mar 2026)**
- Short-term: sliding window N = 8 steps cached as KV states + current observation; long-term: memory tokens from "uniformly sampled historical keyframes" (8 keyframes, each fused 2D–3D representation condensed to ONE token). One single-view RGB per step. Not instruction-aware. Backbone LLaVA-NeXT-Video-7B (Qwen1.5-7B) + SigLIP (trainable) + frozen CUT3R streaming 3D encoder. — [PROSPECT arXiv HTML](https://arxiv.org/html/2603.03739)
- R2R-CE val-unseen: PROSPECT† (extra data) NE 4.92 / OS 65.2 / SR 58.9 / SPL 54.0; PROSPECT* (MP3D+VideoQA only) 5.31 / 60.3 / 52.0 / 46.2. RxR-CE† NE 5.70 / SR 54.6 / SPL 46.2 / nDTW 62.1. Training 8× A800 (stage 1 ≈560 GPU-h/epoch, stage 2 ≈1,900); indoor inference on dual RTX 4090 (~0.25 s/step); outdoor dual A800; single RTX 4070 feasible at reduced precision with lower success. — [PROSPECT arXiv HTML](https://arxiv.org/html/2603.03739)
- Critique: "Many prior models condition on short history" and are "underutilizing long streaming context". No history-length ablation with numbers. — [PROSPECT arXiv HTML](https://arxiv.org/html/2603.03739)

**DecoVLN (arXiv 2603.13133, Mar 2026; paper states it targets CVPR 2026)** — see Key Question 3.

**AdaGeoVLN (arXiv 2609.18789, Sept 2026)** — see Key Question 3.

**Dynam3D (arXiv 2505.11383)** — NOT a frame-history model: stores per-frame 24×24 CLIP patch features (768-d) with 3D position in a set M, frustum-culled against new depth; FastSAM instances merged into 3D instances; uniform cubic "zones". The LLM receives 576 agent-centric panoramic patch tokens (12×48) rendered from the field + instance/zone tokens sorted by distance + last four actions as history tokens. Ablation (R2R-CE val-unseen SR): no instance/no zone 45.7; instance w/o alignment 50.7; full 52.9; lifelong-memory variants up to 58.4. R2R-CE val-unseen NE 5.34 / OSR 62.1 / SR 52.9 / SPL 45.7. Backbone LLaVA-Phi-3-mini (3.8B); ~649 ms/step on a single RTX 4090 (540 ms LLM). Critique of video-LLMs: "These models lack mechanisms for structured scene memory"; "Representations derived from historical frames are inadequate for dynamically changing 3D scenes". — [Dynam3D arXiv HTML](https://arxiv.org/html/2505.11383)

**MapNav (arXiv 2502.13451)** — replaces history frames with an Annotated Semantic Map (ASM): "leverages Annotated Semantic Map (ASM) to replace historical frames"; main config = current RGB + ASM, headline config adds 2 historical RGB frames. Ablation (R2R val-unseen SR/SPL): w/o ASM current RGB only 27.1/23.5; ASM + current RGB 36.5/34.3; ASM + current + 2 history RGB 39.7/37.2; +4 history frames SR 41 / SPL 38 (Fig. 5 text); NaVid (all history) 37.4/35.9. R2R-CE val-unseen (headline) NE 5.43 / OS 53.0 / SR 39.7 / SPL 37.2. LLaVA-OneVision (SigLIP-so400M + Qwen2-7B-Instruct); 8× A100 ~30 h; 0.25 s/step vs 1.22 s NaVid; ASM footprint 0.17 MB constant vs 276 MB for NaVid at 300 steps. Critique: history-frame approaches "significantly increase storage requirements and lack a structured understanding of past trajectories". — [MapNav arXiv HTML](https://arxiv.org/html/2502.13451)

**NavMorph (ICCV 2025 per PROSPECT's table; arXiv 2506.23468)** — NOT a video-LLM policy: RSSM world-model latent (deterministic h_t + stochastic s_t) with a Contextual Evolution Memory of N_m scene features retrieved by top-K cosine similarity to h_t (retrieval uses h_t only; not confirmed instruction-conditioned). Results/ablations were not in the fetched text. — [NavMorph arXiv HTML](https://arxiv.org/html/2506.23468); venue ICCV25 stated in PROSPECT's comparison table — [PROSPECT arXiv HTML](https://arxiv.org/html/2603.03739)

**MM-Nav (arXiv 2510.03142)** — a point-goal (not VLN) multi-view VLA: sliding window of k = 8 history frames × 4 views; SigLIP 576 patches/view pooled to 16 fine tokens for the latest observation and 4 coarse tokens per history frame ("192 visual tokens" total); Qwen2-7B; 7 Hz; deployment on an RTX 5090 server; no R2R-CE results. — [MM-Nav arXiv HTML](https://arxiv.org/html/2510.03142)

**VLN-Zero (arXiv 2509.18592)** — zero-shot neurosymbolic planner with a cache, not a video-LLM policy; abstract only was checked. — [VLN-Zero abs](https://arxiv.org/abs/2509.18592)

**Zero-shot/agentic memory papers (not end-to-end video-LLM policies, but same "which history to recall" problem)**
- HAM-VLN (arXiv 2607.29600, Jul 2026): training-free; working memory = frames of the most recent K waypoints verbatim; older history in a place–object graph retrieved by subgoal-conditioned score = 1.0·relevance + 0.3·recency (ρ = 0.85) + 0.3·salience (landmark agreement + object richness), top K_s = 3 seeds, one-hop expansion, ≤ K_p = 5 places; abstract claims 61.0% SR on VLN-CE R2R, 52.7% on RxR, >65% context reduction. Quote: "Both make past observations available, but the MLLM does not decide what to retain for later decisions." — [HAM-VLN arXiv HTML](https://arxiv.org/html/2607.29600)
- CMMR-VLN (arXiv 2603.07997): LLM-agent (NavGPT/MapGPT family) with multimodal experience memory indexed by panoramas and landmarks, RAG retrieval and reflective update. — [CMMR-VLN abs](https://arxiv.org/abs/2603.07997)
- HiMemVLN (arXiv 2603.14807): zero-shot open-source MLLM with a hierarchical memory addressing "Navigation Amnesia"; claims ~2× prior open-source SOTA; mechanism not described on the abs page. — [HiMemVLN abs](https://arxiv.org/abs/2603.14807)

**Earlier (discrete-VLN) history lineage, for context**
- OVER-NAV (CVPR 2024, arXiv 2403.17334) is a discrete-environment method (OmniGraph over open-vocabulary detections), not a video-LLM policy; cited by the task but not relevant to frame-history selection. — [OVER-NAV abs](https://arxiv.org/abs/2403.17334) (abs page not fetched; ID from the task prompt — verify)

### Inferences
- Across video-LLM policies there are three distinct memory families: (a) compress-everything (NaVid, Uni-NaVid, NavFoM), (b) fixed-budget subsampling of frames (NaVILA, StreamVLN, Efficient-VLN, PROSPECT, DecoVLN), (c) KV-cache/latent memory with window + sink (JanusVLN, AdaGeoVLN). Families (a)/(b) are the direct lineage to StreamVLN; (c) is the 2026 trend.
- Only three works move away from time-based selection: NavFoM (recency-weighted, still instruction-agnostic), DecoVLN (instruction-aware score over a candidate pool) and AdaGeoVLN (instruction-aware score over geometry KV). All three report gains over uniform sampling at the same budget.
- Reported ablations disagree on whether "more history helps": StreamVLN's "all frames" memory underperforms 8 frames; DecoVLN saturates at K = 8 (K = 12 slightly worse); Efficient-VLN finds full-history uniform coverage better than a recent-only sliding window; NavFoM finds recency-weighting better than uniform. The common thread is that *which* frames are kept matters more than *how many*, which is precisely the "stored history is not effectively used" gap.

### Gaps
- NaVid Sec. V-D history/token ablations, Uni-NaVid's α/B ablations and own R2R-CE table, NaVILA Appendix A3 "Different Memory Sizes" numbers, Nav-R1 history mechanism and R2R-CE row, NavMorph results: the fetch tool did not surface these sections. Numbers for NaVILA/Uni-NaVid above come from StreamVLN's Table I.
- InternVLA-N1: System-2 history frame count/sampling is not stated in the paper text that was read.
- "LaViN", "LongVLN", "Falcon"/"CogNav" as VLN memory papers: not found by search (CogNav arXiv 2412.10439 is an ObjectNav paper from memory; not verified). StageVLN (2610.05664) page was rate-limited and could not be read.

---

## Key Question 2 — StreamVLN slow-fast design: confirm window, memory, pruning; ablations; R2R-CE numbers

### Takeaway
Confirmed: fast context = sliding window of **8 dialogue turns** (each turn emits 4 actions → 32 actions per session; the "32" is actions, NOT 32 frames) with multi-turn KV-cache reuse; slow context = **8 uniformly sampled frames** per session stored as memory tokens, optionally pruned with training-free voxel-based 3D token pruning. Ablations: memory size {2,4,8,all}×196 tokens and window size {8,4,2}, plus voxel pruning on memory-only vs all tokens; main R2R-CE val-unseen = SR 56.9 / SPL 51.9 (with extra data) and 52.8 / 47.2 (without).

### Cited Findings
- Design: "a fixed number N of recent dialogues in an active window" (fast); slow memory uses "a simple fixed-number sampling strategy following [5]" (NaVILA); when the window reaches capacity, its KV states are offloaded and "the token states from past windows are processed into memory token states"; non-observation tokens (prompts, generated actions) are discarded. — [StreamVLN v2 HTML](https://arxiv.org/html/2507.05240v2)
- Supplementary: "At the end of each session, we uniformly sample a fixed number of frames (8) to store in memory"; "Each interaction session consists of 8 dialogue turns, resulting in a total of 32 actions executed sequentially without interruption". Sec. 4.4: "We find that retaining 8 continuous dialogue turns achieves the best balance". — [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)
- Voxel pruning: Algorithm 1 back-projects patches into a 3D voxel grid using depth with stride K and threshold θ; numeric voxel size / K / θ are NOT given in the text. Feature-level compression (average pooling, Q-Former) "led to substantial performance degradation" in the authors' experiments, which is why they keep full-resolution tokens and prune instead. — [StreamVLN v2 HTML](https://arxiv.org/html/2507.05240v2)
- Tokens per frame: Table 4 writes memory sizes as "2*196", "4*196", "8*196", implying 196 tokens per memory frame (paper does not define 196 explicitly). — [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)
- KV cache: reuse "eliminate[s] over 99% of prefilling time" but "2K tokens can consume around 5GB of memory"; Fig. 5 compares Full Turns / Sliding Window / Single Turn without numeric values. — [StreamVLN v2 HTML](https://arxiv.org/html/2507.05240v2)
- Ablation Table 4 (R2R val-unseen; stage-1, oracle-VLN-data-only models): Memory 2*196 / window 8 → SR 37.3, SPL 34.2; 4*196 / 8 → 38.9 / 35.4; 8*196 / 8 → 45.5 / 41.6; **all frames / 8 → 40.0 / 36.4**; 8*196 / window 4 → 41.4 / 37.5; 8*196 / window 2 → 43.7 / 40.3. Smaller windows yield more training samples (815K and 1.5M vs ~450K for window 8). — [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)
- Voxel-pruning ablation (Table 5, R2R): no pruning SR 55.7 / SPL 50.9; ~20% pruning SR 56.9 / SPL 51.9. Table I rows: StreamVLN-Prune-Mem (pruning "only on 8 memory frames") cuts memory tokens 28% (R2R) / 22% (RxR) with no noticeable loss; StreamVLN-Prune-All cuts visual tokens 32% / 30% with "only a slight decrease". — [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1); [StreamVLN v2 HTML (offset)](https://arxiv.org/html/2507.05240v2)
- Main results, R2R-CE val-unseen: StreamVLN (no extra data) NE 5.43 / OS 62.5 / SR 52.8 / SPL 47.2; StreamVLN† (extra data) NE 4.98 / OS 64.2 / SR 56.9 / SPL 51.9. RxR-CE: 6.72 / 48.6 / 42.5 / 60.2 and † 6.22 / 52.9 / 46.0 / 61.9. — [StreamVLN v1 HTML, Table I](https://arxiv.org/html/2507.05240v1)
- Updated checkpoint (GitHub news 2025-09-28, R2R_VLNCE_v1-3): R2R NE 4.90 / OS 63.6 / SR 56.4 / SPL 50.2; RxR NE 5.65 / SR 54.4 / SPL 45.4 / nDTW 63.7 (split not explicitly labelled in README). The v2 HTML Table I row also shows 4.90 / 63.6 / 56.4 / 50.2. News 2025-07-18: `num_history` was not passed during evaluation (defaulted to None), "which significantly affected performance" — i.e., the released eval initially ran with the wrong history setting. — [StreamVLN GitHub README](https://github.com/InternRobotics/StreamVLN); [StreamVLN v2 HTML](https://arxiv.org/html/2507.05240v2)
- Backbone/compute: LLaVA-Video-7B (Qwen2-7B LLM); two-stage training (oracle VLN 1 epoch → DAgger + co-training 1 epoch); batch 128 clips; "around 1500 A100 GPU hours"; data = 450K MP3D clips + 300K ScaleVLN (150K-episode subset, 700 HM3D scenes) + 240K DAgger + 248K video QA + 230K MMC4. Real-world: Unitree Go2 + RealSense D455, inference "on a remote workstation with an RTX 4090", 0.27 s for 4 symbolic actions (1.00 s for 23-token natural-language actions). — [StreamVLN v2 HTML (offset)](https://arxiv.org/html/2507.05240v2); [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)
- Venue: ICRA 2026 (GitHub "About"). — [StreamVLN GitHub](https://github.com/InternRobotics/StreamVLN)

### Inferences
- The task's description "sliding window of 32 frames" is not supported: the window is 8 dialogue turns (one new observation per turn, 4 actions per turn = 32 actions). Treat "32" as actions.
- The "all frames" memory row (40.0/36.4) being worse than 8 uniformly sampled frames (45.5/41.6) is direct evidence in StreamVLN itself that naively adding more stored history hurts, while the 2→4→8 trend shows that memory does help when it is small. This is the clearest in-paper hint that stored history is not fully exploited.
- The 2025-07-18 `num_history` bug shows the released evaluation is sensitive to the history configuration.

### Gaps
- Voxel size, stride K, threshold θ and an exact tokens-per-frame definition are not in the HTML text; the PDF (which may contain the supplementary tables) could not be downloaded through the proxy.
- No numeric latency table for KV-cache variants (Fig. 5 is a plot only).

---

## Key Question 3 — Papers arguing uniform temporal sampling is suboptimal and proposing instruction-/landmark-/goal-aware selection; lineage

### Takeaway
Three 2025–26 papers explicitly argue uniform sampling is suboptimal for VLN and replace it: VLN-R1 (long-short stride, Jun 2025), NavFoM (recency-weighted BATS, Sep 2025) and DecoVLN (instruction-relevance + diversity + temporal-coverage selection of K = 8 frames, Mar 2026, +3.6 SR over uniform at equal budget); AdaGeoVLN (Sep 2026) does the same at the KV-state level with an instruction-relevance term. Pre-LLM precedents for instruction-aware history are HAMT (history-aware transformer) and DUET (topological memory), and NaVid's own single "instruction-queried token" per frame.

### Cited Findings
- DecoVLN: "long-term memory construction as an optimization problem"; adaptive refinement (AMR) selects frames from a candidate pool by one score balancing instruction relevance, visual diversity and timeline coverage. — [DecoVLN abs](https://arxiv.org/abs/2603.13133)
- DecoVLN mechanism: K = 8 memory frames; score = λ_R·Sim_Sem − (1−λ_R)·(w_V·Sim_Vis + w_T·Sim_Temp), w_V + w_T = 1; Sim_Sem = cosine between the instruction's global text embedding (VLM text encoder) and the frame embedding (vision encoder + projector); Sim_Vis = max cosine to any stored memory frame; Sim_Temp = 1/(min|t_f − t_m| + ε); scored online each timestep; inference uses memory bank + last 4 frames; base LLaVA-Video-7B (SigLIP + Qwen2-7B); 8× A800, ~600 GPU-h; inference on a single RTX 4090 server. — [DecoVLN HTML](https://arxiv.org/html/2603.13133v3)
- DecoVLN quotes: uniform sampling "discard[s] critical navigation node cues and disrupt[s] temporal coherence"; "Uniform sampling is a task-agnostic strategy that completely ignores the semantic relevance"; on StreamVLN: "the underlying uniform sampling strategy ignores the relevance of the images to the navigation task"; on full-history streaming: "this often dilutes the density of contextual observations". — [DecoVLN HTML](https://arxiv.org/html/2603.13133v3)
- DecoVLN ablations (R2R val-unseen NE/OS/SR/SPL): baseline uniform sampling 5.89/51.7/47.3/43.9; +AMR 5.50/57.9/50.9/46.1 (+3.6 SR, +2.2 SPL); +AMR+CF 5.01/63.5/56.3/50.5. Memory length K (no CF; R2R SR/SPL ; RxR SR/SPL): K=2 41.9/39.8 ; 38.7/36.5 — K=4 45.5/42.2 ; 43.8/41.5 — K=8 50.9/46.1 ; 49.2/45.2 — K=12 50.7/45.8 ; 49.5/45.1. Final R2R-CE val-unseen 5.01/63.5/56.3/50.5; RxR-CE NE 5.73 / SR 54.2 / SPL 46.3 / nDTW 63.5. No recency-only baseline reported. — [DecoVLN HTML](https://arxiv.org/html/2603.13133v3)
- NavFoM: uniform sampling "often fails to adequately capture recent observations due to a lack of short-term context"; BATS beats uniform at both B=1024 (SR 62.5 vs 59.7) and B=2048 (64.4 vs 62.4) on RxR val-unseen. — [NavFoM HTML](https://arxiv.org/html/2509.12129)
- VLN-R1: "Uniform sampling weights all past frames equally, ignoring the relevance of recent observations"; long-short memory SR 24.9 vs average sampling 22.0 (16 frames). — [VLN-R1 HTML](https://arxiv.org/html/2506.17221)
- AdaGeoVLN: selection "operates on the VGGT global-attention KV cache" with per-layer TopK over a joint score of instruction relevance (frame tokens vs instruction segments), geometric confidence (min of depth & point-map confidence) and transition novelty, equal fixed weights, budget B_total over 24 global-attention layers. Critique of recency: "treating observation age as a proxy for utility, which may be inadequate". Leave-one-out at 900K budget: w/o Instruction SR 54.2 / SPL 50.1; w/o Confidence 53.6/49.6; w/o Transition 54.3/50.3; full 55.7/51.4. Versus temporal baselines: Hybrid Inc. (8+24) 55.1/50.3; Hybrid Inc. (8+48) 55.3/50.0; GHOST 50.0/48.0; InfiniteVGGT 54.1/49.6. R2R-CE val-unseen NE 5.27 / OS 60.7 / SR 55.7 / SPL 51.4. Backbone Qwen3.5-4B policy + frozen VGGT; 8× H100 ~100 h; deployment via Jetson AGX Orin + remote RTX A6000. — [AdaGeoVLN HTML](https://arxiv.org/html/2609.18789)
- Counter-evidence: Efficient-VLN reports uniform full-history coverage (73.2/65.0) beats a recent-only sliding window (72.2/64.1 when trained uniform; 66.6/57.6 when trained sliding) and attributes it to "broad coverage of the history". — [Efficient-VLN HTML](https://arxiv.org/html/2512.10310)
- Instruction-aware precedent inside the video-LLM line: NaVid's per-frame "instruction-queried visual token" obtained by cross-attention from Q-Former queries. — [NaVid HTML](https://arxiv.org/html/2402.15852)
- Pre-LLM lineage (IDs from memory; abs pages not fetched — verify): HAMT "History Aware Multimodal Transformer for Vision-and-Language Navigation" (NeurIPS 2021, arXiv 2110.13309) encodes the full panoramic history with a hierarchical transformer; DUET "Think Global, Act Local: Dual-scale Graph Transformer for VLN" (CVPR 2022, arXiv 2202.11742) keeps a topological map of visited/observed nodes; ETPNav (arXiv 2304.03047) carries the topological memory into VLN-CE and is the main non-LLM baseline in every table above (R2R-CE val-unseen SR 57.0 / SPL 49.0 per StreamVLN Table I — [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)).
- Generic video-LLM frame-selection work that the VLN papers draw on (query-aware selection): Frame-Voyager (arXiv 2410.03226), Q-Frame (arXiv 2506.22139), M-LLM-based frame selection (arXiv 2502.19680), Focus (arXiv 2510.27280), CVPR 2026 "Efficient Frame Selection for Long Video Understanding via RL". — [Frame-Voyager abs](https://arxiv.org/abs/2410.03226); [Q-Frame abs](https://arxiv.org/abs/2506.22139); [M-LLM frame selection](https://arxiv.org/html/2502.19680v2); [Focus](https://arxiv.org/html/2510.27280v1); [CVPR 2026 RL frame selection](https://openaccess.thecvf.com/content/CVPR2026/papers/Qin_Efficient_Frame_Selection_for_Long_Video_Understanding_via_Reinforcement_Learning_CVPR_2026_paper.pdf)

### Inferences
- Lineage: HAMT (full history, attention) → DUET/ETPNav (topological memory) → NaVid (all frames, 4 tokens each + instruction-queried token) → Uni-NaVid (64/4/1 hierarchical merge) → NaVILA (uniform subsample incl. first frame) → StreamVLN (window + 8 uniform memory frames + voxel pruning, inherits NaVILA's sampling) → {Efficient-VLN (uniform, KV reuse), PROSPECT (uniform, 1 token/keyframe), NavFoM (recency curve)} → DecoVLN / AdaGeoVLN (instruction-aware scoring). DecoVLN is the first video-LLM VLN paper found that names StreamVLN's uniform sampling as the specific weakness.
- The "stored history frames are not effectively used" gap is evidenced from both sides: StreamVLN's own "all frames < 8 frames" ablation and DecoVLN's +3.6 SR from merely re-choosing which 8 frames to store, with no architecture change.
- Instruction-aware selection in DecoVLN uses a global instruction embedding, not sub-instruction/landmark progress; landmark- or progress-conditioned selection for a video-LLM policy was not found and remains open (HAM-VLN does it, but only in a zero-shot agent setting).

### Gaps
- No paper was found that proposes selecting history frames conditioned on *navigation progress / current sub-instruction* inside an end-to-end video-LLM policy; DecoVLN is instruction-global.
- StageVLN (arXiv 2610.05664) could not be read; its title ("Spatial and Trajectory Auxiliary Guidance for Efficient VLN") suggests relevance but no content was verified.
- HAMT/DUET/ETPNav arXiv IDs are from memory, not fetched in this session.

---

## Key Question 4 — Training-free / plug-in approaches that change which history frames a frozen VLN model sees

### Takeaway
No training-free plug-in that re-selects history frames for a *frozen end-to-end video-LLM VLN policy* (NaVid/NaVILA/StreamVLN) and reports gains was found. The closest are: StreamVLN's own training-free voxel token pruning (which drops tokens, not frames, and holds or slightly improves SR), AdaGeoVLN's training-free scoring over frozen-VGGT KV states (but the policy is trained with it), and training-free zero-shot agents (HAM-VLN, CMMR-VLN, HiMemVLN) that retrieve past observations for a frozen MLLM.

### Cited Findings
- StreamVLN's voxel pruning is "training-free" (Prune-All's ✓* marks mean odometry and depth are used "only for back-projection in training-free voxel pruning"); pruning ~20% of memory tokens: SR 55.7→56.9, SPL 50.9→51.9. — [StreamVLN v2 HTML (offset)](https://arxiv.org/html/2507.05240v2); [StreamVLN v1 HTML](https://arxiv.org/html/2507.05240v1)
- Efficient-VLN shows a *test-time* sampler swap on a trained model is cheap: train-uniform/test-sliding loses only 1.0 SR (73.2→72.2) on R2R-CE, but no gain from any alternative sampler is reported. — [Efficient-VLN HTML](https://arxiv.org/html/2512.10310)
- HAM-VLN is explicitly "without any training" and reports (abstract) 61.0% SR on VLN-CE R2R with >65% context reduction via scored retrieval of older places; base MLLMs not named in the fetched text. — [HAM-VLN HTML](https://arxiv.org/html/2607.29600)
- CMMR-VLN (RAG over a landmark-indexed experience memory for LLM agents NavGPT/MapGPT/DiscussNav) and HiMemVLN (hierarchical memory for an open-source MLLM, "nearly twice" prior open-source zero-shot SOTA) are the other training-free retrieval works found. — [CMMR-VLN abs](https://arxiv.org/abs/2603.07997); [HiMemVLN abs](https://arxiv.org/abs/2603.14807)
- AdaGeoVLN's retention scoring is applied to a frozen VGGT's KV cache, but the Qwen3.5-4B policy is trained for ~100 h on 8× H100 with it, so it is not a plug-in for an existing policy. — [AdaGeoVLN HTML](https://arxiv.org/html/2609.18789)
- DecoVLN's AMR selection is evaluated with a retrained LLaVA-Video-7B (600 GPU-h); the paper does not report applying AMR to a frozen StreamVLN checkpoint. — [DecoVLN HTML](https://arxiv.org/html/2603.13133v3)

### Inferences
- Because StreamVLN's memory frames are consumed as plain visual tokens (uniform sample of 8 at session end), a retrieval/keyframe module that replaces the uniform sampler at inference time is architecturally trivial to plug in; DecoVLN's +3.6 SR (with retraining) and Efficient-VLN's small train/test sampler mismatch penalty suggest a training-free version could be tested, but no published result does so — this is an open slot.

### Gaps
- No source reports a training-free frame re-selection result on a frozen NaVid/NaVILA/StreamVLN checkpoint; this appears to be unpublished territory as of the searches run (Oct 2026).

---

## Key Question 5 — Which papers evaluate R2R-CE val_unseen with ~7B models, and inference hardware (fits in 24 GB RTX 4090?)

### Takeaway
Most 7B video-LLM VLN policies report real-robot inference on a single RTX 4090 (StreamVLN, NavFoM, InternVLA-N1 at "20GB", DecoVLN, Dynam3D at 3.8B), PROSPECT uses dual RTX 4090 (single RTX 4070 feasible at reduced precision), JanusVLN uses an A10 (24 GB class) and AdaGeoVLN an RTX A6000 (48 GB); Efficient-VLN reports H200 only. StreamVLN's own note that "2K tokens can consume around 5GB" of KV cache is the main memory-scaling caveat for 24 GB cards.

### Cited Findings
| Paper (arXiv) | Backbone / size | R2R-CE val-unseen SR / SPL | Inference HW stated | Source |
|---|---|---|---|---|
| NaVid (2402.15852) | Vicuna-7B | 37.4 / 35.9 | not stated; 1.2–1.5 s/action | [NaVid](https://arxiv.org/html/2402.15852) |
| Uni-NaVid (2412.06224) | Vicuna-7B | 47.0 / 42.7 (†, per StreamVLN Table I) | not stated; 0.2 s/inference (5 Hz) | [Uni-NaVid](https://arxiv.org/html/2412.06224); [StreamVLN Table I](https://arxiv.org/html/2507.05240v1) |
| NaVILA (2412.04453) | VILA (8B-class; size not confirmed in fetched text) | 54.0 / 49.0 (†); 49.7 / 45.5 (no extra data, per StreamVLN) | not stated for VLA | [NaVILA](https://arxiv.org/html/2412.04453) |
| MapNav (2502.13451) | LLaVA-OneVision, Qwen2-7B | 39.7 / 37.2 | not stated; 0.25 s/step | [MapNav](https://arxiv.org/html/2502.13451) |
| Dynam3D (2505.11383) | LLaVA-Phi-3-mini 3.8B | 52.9 / 45.7 | single RTX 4090, 649 ms/step | [Dynam3D](https://arxiv.org/html/2505.11383) |
| VLN-R1 (2506.17221) | Qwen2-VL 7B | 30.2 / 21.8 (own setting) | not stated (train 8× A800) | [VLN-R1](https://arxiv.org/html/2506.17221) |
| StreamVLN (2507.05240) | LLaVA-Video-7B (Qwen2-7B) | 56.9 / 51.9 (†); 52.8 / 47.2; GitHub v1-3 ckpt 56.4 / 50.2 | remote RTX 4090, 0.27 s per 4 actions; KV: ~5 GB per 2K tokens | [StreamVLN](https://arxiv.org/html/2507.05240v2); [GitHub](https://github.com/InternRobotics/StreamVLN) |
| NavFoM (2509.12129) | Qwen2-7B + DINOv2/SigLIP | 61.7 / 55.3 (4-view); 56.2 / 51.2 (1-view) | remote RTX 4090, ≤0.5 s @1600-token budget | [NavFoM](https://arxiv.org/html/2509.12129) |
| JanusVLN (2509.22548) | Qwen2.5-VL-7B + VGGT | 60.5 / 56.8 (†); 52.8 / 49.2 | remote A10 (24 GB) | [JanusVLN](https://arxiv.org/html/2509.22548) |
| InternVLA-N1 (2512.08186) | Qwen2.5-VL-7B + DiT | 64.3 / 58.5 | remote RTX 4090, "occupying 20GB memory"; Sys-2 1.1→0.7 s w/ KV reuse | [InternVLA-N1](https://arxiv.org/html/2512.08186v1) |
| Efficient-VLN (2512.10310) | Qwen3-VL-8B | 73.2 / 65.0 | single H200 FP16, 159 ms/step | [Efficient-VLN](https://arxiv.org/html/2512.10310) |
| PROSPECT (2603.03739) | LLaVA-NeXT-Video-7B + CUT3R | 58.9 / 54.0 (†); 52.0 / 46.2 | dual RTX 4090 ~0.25 s/step; single RTX 4070 feasible at reduced precision | [PROSPECT](https://arxiv.org/html/2603.03739) |
| DecoVLN (2603.13133) | LLaVA-Video-7B | 56.3 / 50.5 | single RTX 4090 server | [DecoVLN](https://arxiv.org/html/2603.13133v3) |
| AdaGeoVLN (2609.18789) | Qwen3.5-4B + VGGT | 55.7 / 51.4 | remote RTX A6000 (48 GB); KV ~3.5 GB, allocated ~19.3 GB at 900K budget | [AdaGeoVLN](https://arxiv.org/html/2609.18789) |

- Non-LLM reference point on the same split: ETPNav (pano + depth + odometry, waypoint predictor) SR 57.0 / SPL 49.0. — [StreamVLN Table I](https://arxiv.org/html/2507.05240v1)

### Inferences
- A 7B LLaVA-Video/Qwen2-class policy with an 8-turn window plus 8×196 memory tokens is demonstrably run on one RTX 4090 by StreamVLN, DecoVLN, NavFoM and InternVLA-N1 (20 GB reported), so experiments that only change *which* memory frames are stored should fit on a 24 GB card; extending the window or memory count will hit the ~2.5 GB/1K-token KV-cache cost StreamVLN reports.
- Efficient-VLN's 73.2 SR is far above the rest and relies on Qwen3-VL-8B plus a larger training mixture; its latency is H200-only, so 4090 feasibility is unverified.

### Gaps
- Simulator (Habitat) evaluation GPU is rarely stated; the hardware figures above are from real-robot deployment sections.
- Peak GPU memory for StreamVLN evaluation is not in the README or paper.

---

## Sources consulted that were NOT usable (for transparency)
- https://arxiv.org/pdf/2507.05240v2 — returned "empty/no machine-readable text" through the fetch tool; curl to arxiv.org and api.semanticscholar.org blocked by proxy (403).
- https://arxiv.org/html/2610.05664v1 (StageVLN) — HTTP 429 from the fetch proxy; not read.
- Search-result pages not drilled into: [Awesome-Streaming-Video-Understanding](https://github.com/sotayang/Awesome-Streaming-Video-Understanding); [FlashBack: Knowing When to Remember in Streaming VLMs](https://arxiv.org/html/2610.01192v1) (generic streaming VLM memory, not VLN-specific); [Sparse Video Generation for beyond-the-view VLN](https://arxiv.org/html/2602.05827v1); [Open-Nav (ICRA 2025)](https://github.com/YanyuanQiao/Open-Nav); [InternNav platform](https://github.com/InternRobotics/InternNav); [NavFoM project page](https://pku-epic.github.io/NavFoM-Web/); [InternVLA-N1 PDF](https://internrobotics.github.io/internvla-n1.github.io/static/pdfs/InternVLA_N1.pdf); [MSNav](https://arxiv.org/html/2508.16654v3); [Spatial-VLN](https://arxiv.org/abs/2601.12766); [alphaxiv StreamVLN](https://www.alphaxiv.org/abs/2507.05240).
