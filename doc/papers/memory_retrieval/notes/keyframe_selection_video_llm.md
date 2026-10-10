# Query-aware keyframe / token selection and memory in long-video & streaming video LLMs (2024–2026), and transfer to embodied agents

Scope note: findings below are restricted to what could be verified from primary sources (arXiv HTML/PDF, CVF/ICLR/ICML proceedings pages, GitHub READMEs) in this session. Methods on the suggested list that could NOT be verified are listed explicitly in the Gaps of each section. Date of research: 2026-10-10.

---

## KQ1. Training-free / query-aware frame selection for a frozen VLM: scoring mechanisms and gains vs uniform sampling under equal frame budgets

### Takeaway
Across 2025–2026 training-free selectors, the dominant recipe is: sample candidates at ~1 fps, score each candidate against the query with a cheap frozen dual-encoder (CLIP / SigLIP / BLIP-ITM), then convert scores to a frame subset with some explicit coverage/diversity mechanism (recursive bin-splitting in AKS, inverse-transform sampling in BOLT, Gumbel-Max sampling in Q-Frame, conditional DPP in MDP3, uniform+top-k merge or k-DPP per event in VisualRouter). Reported gains over uniform sampling at an equal frame budget with a frozen 7B VLM are typically +2 to +6 points on Video-MME, +3 to +8 on LongVideoBench, and +4 to +12 on MLVU; relevance-only top-k is consistently worse than relevance+coverage, and on some benchmarks even worse than uniform.

### Cited Findings

**AKS — Adaptive Keyframe Sampling (arXiv 2502.21271; CVPR 2025)**
- Venue confirmed as CVPR 2025 (CVF open-access page) — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_Adaptive_Keyframe_Sampling_for_Long_Video_Understanding_CVPR_2025_paper.html); arXiv 2502.21271 — [arXiv](https://arxiv.org/abs/2502.21271).
- Scoring: default scorer is BLIP image-text matching (ITM); CLIP and SeViLA tested as alternatives; candidates sampled at 1 fps by default, with 0.5/0.25/0.125/0.1 fps also tested — [arXiv PDF](https://arxiv.org/pdf/2502.21271v1); README confirms BLIP/CLIP/SeViLA feature extraction scripts — [GitHub](https://github.com/ncTimTang/AKS).
- Selection ("judge-and-split"): for each bin, compare mean score of all frames s_all with mean of the top-M frames s_top; if only one keyframe remains or s_top − s_all ≥ s_thr, take top-M (relevance); otherwise split the bin in two, divide the budget evenly, recurse (coverage). Depth capped at L ≤ ⌈log2 M⌉. Ablation sweeps L∈[1,6], s_thr∈[0,1]; default values not stated in the text retrieved — [arXiv PDF](https://arxiv.org/pdf/2502.21271v1).
- Plug-and-play on frozen MLLMs: Qwen2-VL-7B (32 frames), LLaVA-OV-7B (32 frames), LLaVA-Video-7B (64 frames) — [arXiv PDF](https://arxiv.org/pdf/2502.21271v1).
- Gains vs uniform (Table 1): Qwen2-VL-7B LongVideoBench 55.5→60.5 (+5.0), VideoMME 57.6→59.9 (+2.3); LLaVA-OV-7B LVB 54.8→59.3 (+4.5), VideoMME 56.5→58.4 (+1.9); LLaVA-Video-7B LVB 58.9→62.7 (+3.8), VideoMME 64.4→65.3 (+0.9) — [arXiv PDF](https://arxiv.org/pdf/2502.21271v1).
- Ablation (LLaVA-Video-7B, 64 frames): UNI 58.9/64.4; TOP (relevance-only) 62.4/63.7 (below uniform on VideoMME); BIN (strict coverage) 60.2/65.2; ADA (AKS) 62.7/65.3 (LVB/VideoMME). Authors attribute TOP's VideoMME drop to multi-moment questions — [arXiv PDF](https://arxiv.org/pdf/2502.21271v1).
- Overhead: no measured runtime reported; authors argue for a cheap VL scorer rather than the target MLLM, and note sparser candidate rates (down to 0.1 fps) still beat baseline on LongVideoBench. README warns feature extraction "takes a lot time" and recommends parallel processes — [arXiv PDF](https://arxiv.org/pdf/2502.21271v1); [GitHub](https://github.com/ncTimTang/AKS).

**BOLT (arXiv 2503.21483; CVPR 2025)**
- CVPR 2025 confirmed — [CVPR virtual](https://cvpr.thecvf.com/virtual/2025/poster/34323); arXiv 2503.21483 — [arXiv](https://arxiv.org/pdf/2503.21483).
- Scoring: CLIP-L/14 image/text embeddings at 1 fps; averaging CLIP+SigLIP scores was best on Video-MME (57.83), CLIP alone 57.78, SigLIP 57.00, caption-based similarity 55.47 — [arXiv HTML](https://arxiv.org/html/2503.21483v1).
- Selection: three strategies compared — top-K (picks redundant near-duplicate frames), watershed grouping, and inverse transform sampling (ITS, the main method): min-max normalize scores, sharpen with exponent α, build CDF, sample N frames uniformly over its inverse; low-relevance frames keep non-zero probability; α≈2.5–3.5 works well; smaller α = more diverse — [arXiv HTML](https://arxiv.org/html/2503.21483v1).
- Frozen base: LLaVA-OneVision-7B (main), also Video-LLaVA, LongVA, InternVL2, LLaVA-Video — [arXiv HTML](https://arxiv.org/html/2503.21483v1).
- Gains vs uniform: Video-MME 53.8→56.1 at 8 frames (+2.3); MLVU 58.9→63.4 at 8 frames (+4.5), +3.6 at 32 frames; LongVideoBench 56.4→59.6 at 32 frames (+3.2); multi-source retrieval setting (16 frames) 47.78→~53.4 — [arXiv HTML](https://arxiv.org/html/2503.21483v1).
- Overhead (1×A100, 16 frames): CLIP encoding ≈1.21 s, ITS ≈0.003 s, VLM inference 1.32 s → total 1.32→2.53 s (~+90%); GPU memory nearly unchanged — [arXiv HTML](https://arxiv.org/html/2503.21483v1).

**Q-Frame (arXiv 2506.22139; ICCV 2025)**
- ICCV 2025 confirmed — [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Q-Frame_Query-aware_Frame_Selection_and_Multi-Resolution_Adaptation_for_Video-LLMs_ICCV_2025_paper.html).
- Mechanism: uniformly downsample to T candidates; CLIP-style encoders give query-frame inner-product relevance; temperature softmax → per-frame probabilities; Gumbel noise + Gumbel-Max to draw frames (claimed to "ensure diversified frame selection"); Multi-Resolution Adaptation assigns higher resolution to important frames — [arXiv HTML](https://arxiv.org/html/2506.22139v2).
- Training-free, plug-and-play for open-source and API models (Qwen2-VL; GPT-4o in appendix) — [arXiv HTML](https://arxiv.org/html/2506.22139v2).
- Numeric gains vs uniform were not present in the retrieved text (Figure 2 compares Qwen2-VL at 128 frames on Video-MME but values were not extractable) — [arXiv HTML](https://arxiv.org/html/2506.22139v2). Third-party re-implementation numbers: with Qwen2.5-VL-7B answerer at 32 frames, Q-Frame (CLIP ViT-B/32) scored Video-MME 63.9 / LVB 62.0 / MLVU 67.3 vs uniform 61.1 / 57.6 / 62.6 — [DAFS, arXiv 2607.15689](https://arxiv.org/pdf/2607.15689).
- Overhead: not quantified in the paper — [arXiv HTML](https://arxiv.org/html/2506.22139v2).

**MDP3 (arXiv 2501.02885; ICCV 2025) — explicit DPP diversity**
- ICCV 2025 confirmed — [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Sun_MDP3_A_Training-free_Approach_for_List-wise_Frame_Selection_in_Video-LLMs_ICCV_2025_paper.html).
- Mechanism: SigLIP embeddings; query relevance via a conditional multiple Gaussian kernel (CMGK) in an RKHS; list-wise diversity via DPP on the conditional similarity matrix (greedy MAP, (1−1/e) guarantee); video split into 32-frame segments, DPP per segment conditioned on previous segment's picks, MDP + dynamic programming allocates budget across segments. Training-free — [arXiv HTML](https://arxiv.org/html/2501.02885v1).
- Budget: 128 candidates → 8 frames. Frozen VLMs: VILA-V1.5-8B, MiniCPM-V2.6-7B, LLaVA-OV-7B — [arXiv HTML](https://arxiv.org/html/2501.02885v1).
- Gains vs uniform (8 frames): VILA Video-MME 47.5→53.3 (+5.8), MLVU 46.3→58.6 (+12.3), LVB 47.1→50.8 (+3.7); MiniCPM 52.6→58.0, 55.4→66.6, 51.2→57.1; LLaVA-OV 53.6→59.6, 59.3→69.8, 54.2→59.0 — [arXiv HTML](https://arxiv.org/html/2501.02885v1).
- Ablation (VILA, Video-MME): uniform 47.5; SigLIP top-k relevance-only 50.6; relevance-agnostic (no query) 48.9; cosine instead of kernel 50.2; DPP without temporal MDP 51.8; full 53.3 — [arXiv HTML](https://arxiv.org/html/2501.02885v1).
- Overhead: O(nk²) with lazy/parallel updates; selection stage ≈32.8% of total inference latency for MiniCPM-V2.6; ~10× speedup vs feeding all 128 frames — [arXiv HTML](https://arxiv.org/html/2501.02885v1).

**VisualRouter (arXiv 2607.28463, 2026) — routing + k-DPP**
- Training-free; the LVLM itself labels each query as "global" or "local" via a prompt (extra LVLM call per question). Global branch: half the budget uniform, half top-BLIP-2-ITM, merged in temporal order. Local branch: event partition by BLIP-2 semantic drift + DINOv2 visual change, frames allocated by relevance and length, then query-aware k-DPP within segments — [arXiv PDF](https://arxiv.org/pdf/2607.28463).
- Qwen2.5-VL-7B, 16 frames: Video-MME 57.1→62.3 (+5.2), LVB 56.0→63.7 (+7.7), MLVU 56.3→67.9 (+11.6); same setting AKS 60.8/59.9/64.3, BOLT 60.4/58.3/63.6 — [arXiv PDF](https://arxiv.org/pdf/2607.28463).
- No runtime reported; requires BLIP-2 + DINOv2 features at 1 fps plus a gating LVLM call — [arXiv PDF](https://arxiv.org/pdf/2607.28463).

**DAFS — attention-based MLLM selector (arXiv 2607.15689, 2026)**
- Training-free: a small MLLM (InternVL3.5-2B, Qwen2.5-VL-3B, Qwen3-VL-2B, Qwen3.5-2B) runs one forward pass over spatially pooled candidates; text-to-vision attention at a calibrated layer, summed per frame, max-pooled over important query tokens → frame scores; DP picks frame count and tokens/frame under a token budget — [arXiv PDF](https://arxiv.org/pdf/2607.15689).
- Qwen2.5-VL-7B answerer, 32 frames: uniform 61.1/57.6/62.6 (Video-MME/LVB/MLVU) → DAFS-Qwen3.5 67.4/63.1/74.1; CLIP ViT-B/32 top-k 62.0/60.1/66.6; SigLIP2 top-k 57.0/60.4/63.5 (below uniform on Video-MME); BOLT 64.1/58.6/66.3; AKS 62.8/58.8/69.1; Q-Frame 63.9/62.0/67.3 — [arXiv PDF](https://arxiv.org/pdf/2607.15689).
- MLVU Needle-QA at 8 frames: +14.4 N-QA over uniform — [arXiv PDF](https://arxiv.org/pdf/2607.15689).
- Overhead (A100, Video-MME short, 128→32): uniform total 1.44 s; CLIP select 0.02 s; DAFS decode 4.90 s + select 0.47 s + answer 1.44 s = 6.81 s (~4.7× uniform); ViaRL select 8.00 s, total 12.49 s — [arXiv PDF](https://arxiv.org/pdf/2607.15689).

**Frame-Voyager (ICLR 2025) — lightly trained plug-in on a frozen Video-LLM**
- ICLR 2025 — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf).
- Labels: combinations of T frames from M uniform candidates ranked by frozen VILA-8B's LM loss on the ground-truth answer; plug-in reuses embedding + first transformer layer of the frozen backbone and adds ≈0.2% parameters; inference = top-T by learned reward, temporal order kept — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf).
- 8 of 128 candidates; LLaVA-OV-7B: Video-MME 53.3→57.5 (+4.2), MLVU 58.5→65.6 (+7.1), ActivityNet-QA 41.7→48.4, NExT-QA 72.5→73.9; VILA-8B 8-frame FV beats 16-frame uniform; EgoSchema gain marginal (53.3→53.6); gains narrow as frame count grows — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf).
- Overhead: latency 1.329→1.696 s (+27.6%), memory +2.9%; training 64 GPU-h — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf).

**VideoAgent (arXiv 2403.10517; ECCV 2024) — LLM-agent iterative retrieval**
- ECCV 2024 poster page exists — [ECCV](https://eccv2024.ecva.net/virtual/2024/poster/1090).
- GPT-4 starts from captions of uniform frames, self-assesses confidence (1–3), if low predicts segments + text queries, EVA-CLIP-8B-plus retrieves the best frame per segment, a VLM (LaViLa / CogAgent) captions it; avg 8.4 frames on EgoSchema, 8.2 on NExT-QA — [arXiv PDF](https://arxiv.org/pdf/2403.10517).
- EgoSchema full 54.1% (LLoVi 50.3% with 180 frames); subset 60.2% vs uniform 180-frame 59.6%; uniform at 7/9/11 frames = 54.6/54.8/55.8% — [arXiv PDF](https://arxiv.org/pdf/2403.10517).
- Compute: up to 3 LLM calls per round, multiple rounds, one VLM caption per retrieved frame; CLIP ≈1.9% of total compute — [arXiv PDF](https://arxiv.org/pdf/2403.10517).

**Negative / cautionary evidence**
- "Frame Sampling Strategies Matter" benchmark (arXiv 2509.14769; small 2–3B VLMs; non-query-aware adaptive samplers MaxInfo (CLIP+MaxVol) and CSTA): uniform FPS sampling was best on VideoMME for every model; adaptive wins only on some MVBench tasks and is 3–5× slower; center frame beats first frame in every single-frame case — [arXiv PDF](https://arxiv.org/pdf/2509.14769).
- SigLIP2 top-k scored below uniform on Video-MME (57.0 vs 61.1) in a controlled 32-frame comparison — [DAFS](https://arxiv.org/pdf/2607.15689).
- AKS top-k relevance-only was below uniform on VideoMME (63.7 vs 64.4) — [AKS PDF](https://arxiv.org/pdf/2502.21271v1).

### Inferences
- The scoring model matters less than the subset-construction rule: every paper that ablated it found relevance-only top-k underperforms relevance+coverage, and sometimes underperforms uniform, because top-k picks near-duplicates and misses multi-moment evidence.
- Gains are largest at small budgets (8–16 frames) and shrink as budget grows (explicit in Frame-Voyager; BOLT's MLVU gain drops from +4.5 at 8 to +3.6 at 32), which is favourable for a navigation policy that can only afford a short history window.
- Dual-encoder scoring (CLIP/SigLIP/BLIP-ITM) adds roughly the cost of one image-encoder pass per candidate frame; if a navigation stack already caches per-frame embeddings, the marginal cost of ITS/Gumbel/DPP selection is milliseconds (BOLT: 0.003 s; MDP3: O(nk²)).

### Gaps
- Could not verify from primary sources: VideoTree, KeyVideoLLM, "M-LLM based keyframe", "Self-adaptive sampling", ViaRL (only its latency appears as a baseline in DAFS: 8.00 s selection), VideoChat-Flash, Video-RAG. Not retrieved in this session.
- Q-Frame's own uniform-vs-Q-Frame numbers were not extractable from the arXiv HTML; only third-party re-runs (DAFS) are cited.
- AKS default s_thr and L values were not in the retrieved text; check the paper's Table 5 or code config.

---

## KQ2. Memory-augmented streaming VLMs: episodic memory, retrieval triggers, consolidation rules

### Takeaway
Streaming systems split into (a) query-agnostic fixed-size memories updated by redundancy-driven consolidation (Flash-VStream clustering, TimeChat-Online differential token drop, StreamingVLM's sink + short vision window), and (b) query-aware retrieval over a persistent store (ReKV retrieves per-question from the full KV cache using SigLIP or the LLM's own attention keys; M3-Agent retrieves from an entity-centric graph with an RL-trained multi-turn controller; ReMEmbR retrieves from a caption vector DB via an LLM agent). Only ReKV is both training-free and query-aware at answer time, and it reports +3 to +11 points over uniform sampling on the same frozen LLaVA-OV-7B.

### Cited Findings

**ReKV (arXiv 2503.00540; ICLR 2025) — training-free KV-cache retrieval**
- ICLR 2025 — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/67a9b444cbcd647572c88194619f72d5-Paper-Conference.pdf); arXiv — [arXiv](https://arxiv.org/abs/2503.00540v1).
- Mechanism: stream encoded chunk-by-chunk at 0.5 fps with a 15K-token sliding window (LM-Infinite-style RoPE ceiling); ALL video KV caches kept (RAM, offloaded to disk); at question time either (external) SigLIP-SO400M cosine similarity between question and frames selects top-r frames whose KV are reloaded, or (internal) per-layer retrieval using mean key vectors per frame vs mean query vectors of the question, no extra parameters; defaults block size 1, r=64; retrieved tokens get consecutive RoPE positions — [arXiv HTML](https://arxiv.org/html/2503.00540v1).
- Frozen models: LLaVA-OV-0.5B/7B (main), Video-LLaVA-7B, LongVA-7B, LLaVA-OV-72B — [arXiv HTML](https://arxiv.org/html/2503.00540v1).
- Gains vs uniform (LLaVA-OV-7B, 64 frames): MLVU 64.7→68.5 (+3.8); QAEgo4D 52.8→56.0 (+3.2); EgoSchema 59.8→60.7 (+0.9); ActivityNet-QA 56.6→60.4; RVS-Ego 56.2→63.7 (+7.5, internal); RVS-Movie 43.0→54.4 (+11.4, internal) — [arXiv HTML](https://arxiv.org/html/2503.00540v1).
- Overhead (1-h 1080p video, 100 questions): 7B uniform 2.9 s / 21 GB; external retrieval 5.8 s / 55 GB; internal 3.3 s / 38 GB; KV cache grows 18.8 GB per hour (7B), 4.0 GB/h (0.5B); encoding 11 fps (7B); internal uses ~15.5% fewer FLOPs than external — [arXiv HTML](https://arxiv.org/html/2503.00540v1).
- Limitations stated: unbounded cache growth for very long streams; fixed block size can cut semantic continuity; fixed r (accuracy plateaus with more retrieved frames on MLVU) — [arXiv HTML](https://arxiv.org/html/2503.00540v1).
- Controlled comparison: Base+ReKV beat Base+Flash-VStream on most benchmarks; Base+Flash underperformed the base model on QAEgo4D and EgoSchema, attributed to visual information loss in Flash-VStream's compression — [arXiv HTML](https://arxiv.org/html/2503.00540v1).

**Flash-VStream (arXiv 2506.23825; ICCV 2025 poster)**
- ICCV 2025 poster page — [ICCV](https://iccv.thecvf.com/virtual/2025/poster/1262).
- Flash Memory: Context Synopsis Memory (low-res, pooling ratio 4, updated by inter-frame clustering of feature maps) + Detail Augmentation Memory (high-res features of the most informative frames, retrieved from a feature bank guided by the information-density distribution modeled by CSM); interleaved chronologically; fixed size; Qwen2-7B decoder; a frame-handler process continuously consolidates, a question-handler answers within ~1 s; the paper states it "does not rely on specific questions" (query-agnostic memory) — [arXiv HTML](https://arxiv.org/html/2506.23825v2).
- Numeric results and queue sizes were truncated in the retrieved text — [arXiv HTML](https://arxiv.org/html/2506.23825v2).

**TimeChat-Online / Differential Token Drop (arXiv 2504.17343)**
- DTD: pixel-level (L1 on aligned patches, τ_pixel) or feature-level (cosine on spatially aligned consecutive ViT tokens, τ_feat) redundancy; drop redundant tokens, keep original 3D M-RoPE positions; τ_feat=0.25 drops ≈85% of tokens, 0.5 drops ≈45%; runs vision-side, only on newly arriving frames; parameter-free — [arXiv HTML](https://arxiv.org/html/2504.17343v1).
- Applied training-free to vanilla Qwen2.5-VL-7B: Video-MME long 50.4→56.1 (+5.7) at 84.6% drop; overall 63.2→64.9; StreamingBench Real-Time 73.68 (full) vs 73.64 at 82.6% drop; feature-level retains 97.7% at 82.5% drop vs pixel-level 93.4% — [arXiv HTML](https://arxiv.org/html/2504.17343v1).
- Proactive response trigger = scene transitions detected as valleys in the token-drop-ratio curve (hard drop ratio 60%); inference 1 fps with a FIFO bank of the most recent 6K slimmed tokens; 1.76× latency speedup; full TimeChat-Online is fine-tuned (DTD applied with p=0.5 in training) — [arXiv HTML](https://arxiv.org/html/2504.17343v1).

**StreamingVLM (arXiv 2510.09608; ICLR 2026 poster)**
- ICLR 2026 poster — [ICLR](https://iclr.cc/virtual/2026/poster/10008145).
- Compact KV: attention sinks + short window of recent vision tokens + long window of recent text tokens; SFT on short overlapped chunks with full attention to mimic streaming; up to 8 fps on one H100; 66.18% win rate vs GPT-4o mini on Inf-Streams-Eval; +4.30 LongVideoBench, +5.96 OVOBench Realtime; no query-aware selection described — [arXiv](https://arxiv.org/abs/2510.09608v1).

**M3-Agent (arXiv 2508.09736; ICLR 2026 poster)**
- ICLR 2026 poster — [ICLR](https://iclr.cc/virtual/2026/poster/10009685).
- Memory: episodic (events) + semantic (entity attributes/relations) stored as an external multimodal graph; nodes carry type, content, embedding, weight (confidence), timestamps; persistent face_id/voice_id unified under character IDs; memorization runs online clip-by-clip (30-s clips in training data) with a fine-tuned Qwen2.5-Omni-7B — [arXiv HTML](https://arxiv.org/html/2508.09736v1).
- Retrieval: Qwen3-32B controller trained with RL (DAPO, GPT-4o binary reward), up to H=5 rounds; tools `search_node` (top-k nodes, text/image/audio query) and `search_clip` (top-k=2 clips) — [arXiv HTML](https://arxiv.org/html/2508.09736v1).
- Consolidation: conflicting entries resolved by weight-based voting (repeatedly reinforced entries override) — [arXiv HTML](https://arxiv.org/html/2508.09736v1).
- M3-Bench-robot / -web / VideoMME-long: 30.7 / 48.9 / 61.8 vs strongest baseline (Gemini-GPT4o hybrid) 24.0 / 41.2 / 56.5; removing semantic memory costs 17.1 / 19.2 / 13.1 points; no memory-size or latency figures — [arXiv HTML](https://arxiv.org/html/2508.09736v1).

**ReMEmbR (arXiv 2409.13682) — robot navigation memory**
- VILA1.5-13b captions 3-s segments (6 frames each); caption embedded (mxbai-embed-large-v1) with position + timestamp in a vector DB; LLM agent (GPT-4o / Codestral / Command-R / Llama3.1-8b) iteratively calls text / position / time retrieval tools up to 3 steps — [arXiv HTML](https://arxiv.org/html/2409.13682v1).
- NaVQA descriptive accuracy (short/medium/long): ReMEmbR 0.62/0.58/0.65 vs LLM-with-all-captions 0.57/0.66/0.55; multi-frame VLM 0.55 then unable; single retrieval call drops overall correctness 0.72/0.56/0.61 → 0.67/0.48/0.50; 12-s captions → 0.54/0.50/0.38 — [arXiv HTML](https://arxiv.org/html/2409.13682v1).
- Latency ≈25 s/question on a 21.5-min video (GPT-4o), ≈15 s with Llama3.1-8b; real Nova Carter demo after 25 min of memory building, qualitative only — [arXiv HTML](https://arxiv.org/html/2409.13682v1).

### Inferences
- Consolidation rules in the literature are of two kinds: similarity-driven merging/dropping (TimeChat-Online cosine threshold on consecutive tokens; Flash-VStream clustering; MemoryVLA merges the most similar adjacent pair when capacity is exceeded — see KQ4) and confidence/weight voting (M3-Agent). The first kind is parameter-free and directly portable to a frozen-VLM navigation loop.
- Retrieval triggers are either per-question (ReKV, ReMEmbR, M3-Agent) or scene-change events (TimeChat-Online's drop-ratio valleys). For a navigation policy that issues an action every step, the per-question trigger maps to "every decision step", so the retrieval cost per step must be near zero — favouring ReKV-internal-style attention-key matching or cached dual-encoder scores over agentic multi-call retrieval.

### Gaps
- Not verified this session: Dispider (only appears as a 67.63 StreamingBench baseline in TimeChat-Online's table), VideoLLaMB, VideoStreaming, StreamBridge, MovieChat memory consolidation, "Memory-augmented streaming video understanding", "Infinite video", Hierarchical Memory for Long Video QA.
- Flash-VStream v2 numeric results and memory queue sizes were truncated.
- ReMEmbR venue not confirmed (preprint page only).

---

## KQ3. Diversity / redundancy handling and temporal anchoring

### Takeaway
Explicit redundancy handling is now standard: BOLT shows plain top-k picks visually redundant frames and fixes it with ITS; MDP3 and VisualRouter use (conditional / k-)DPP; TimeChat-Online drops ~85% of tokens by consecutive-frame cosine similarity with ≤2% loss; StreamVLN prunes ~20% of tokens that land in the same 3D voxel; LongVU removes DINOv2-similar frames. Temporal anchoring (always keeping the first frame / landmarks) was NOT found as an explicit mechanism in any retrieved paper; coverage is instead enforced by uniform sub-sampling or recursive bin-splitting, and one benchmark found the center frame beats the first frame as a single-frame summary.

### Cited Findings
- BOLT: top-K "tends to pick visually similar, redundant frames"; ITS keeps non-zero probability for low-relevance frames, α trades relevance vs diversity — [BOLT](https://arxiv.org/html/2503.21483v1).
- AKS: coverage estimated by recursively partitioning the video into bins and counting keyframes per bin; strict binning (BIN) alone gives 60.2/65.2 vs adaptive 62.7/65.3 (LVB/VideoMME) — [AKS](https://arxiv.org/pdf/2502.21271v1).
- MDP3: conditional DPP over SigLIP kernel for list-wise diversity; removing temporal segment MDP costs 1.5 points; query-only top-k is 2.7 points below full — [MDP3](https://arxiv.org/html/2501.02885v1).
- VisualRouter: half the budget uniform (coverage) + half top-relevance in the global branch; query-aware k-DPP per event segment in the local branch; event boundaries from BLIP-2 semantic drift + DINOv2 visual change — [VisualRouter](https://arxiv.org/pdf/2607.28463).
- TimeChat-Online DTD: feature-level cosine on spatially aligned consecutive tokens; τ_feat=0.25 drops ≈85% tokens; retains 97.7% accuracy at 82.5% drop (vs pixel-level 93.4%, VisionZip 93.4%) — [TimeChat-Online](https://arxiv.org/html/2504.17343v1).
- LongVU (ICML 2025, PMLR v267): DINOv2 features remove redundant high-similarity frames; text-guided cross-modal query selects frames for selective feature reduction; spatial token reduction by temporal dependency (trained model, not training-free) — [ICML](https://proceedings.mlr.press/v267/shen25j.html); [HF abstract](https://huggingface.co/papers/2410.17434).
- StreamVLN: image patches back-projected into a shared 3D voxel grid with depth; when tokens from different frames fall in the same voxel only the most recent is kept; inference-only, removes ≈20% of tokens and raises R2R-CE SR 55.7→56.9, SPL 50.9→51.9; applying it in training hurt — [StreamVLN](https://arxiv.org/html/2507.05240v1).
- Frame-Sampling benchmark: center frame beats first frame in every case (Qwen2.5-VL-3B VideoMME 43.5 vs 41.9; MVBench 50.9 vs 47.5) — [arXiv 2509.14769](https://arxiv.org/pdf/2509.14769).
- Frame-Voyager keeps selected frames in original temporal order at inference — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf); BOLT/VisualRouter likewise merge selections in temporal order — [BOLT](https://arxiv.org/html/2503.21483v1); [VisualRouter](https://arxiv.org/pdf/2607.28463).

### Inferences
- For an embodied agent, the StreamVLN voxel rule is the geometric analogue of DTD: both are parameter-free near-duplicate suppressors that need no query and can run on cached features (DTD) or depth (voxel).
- A hybrid "half uniform + half query-relevant" split (VisualRouter global branch) is the simplest coverage-preserving replacement for pure uniform striding and does not require DPP machinery.

### Gaps
- No retrieved paper explicitly studies pinning the first frame or landmark frames ("temporal anchoring") for VQA or navigation; this appears to be an open question rather than a settled practice.
- No head-to-head of DPP vs ITS vs Gumbel-Max under identical scorer/budget was found.

---

## KQ4. Transfer to embodied / robot policies with a frozen VLM

### Takeaway
Direct ports of query-aware keyframe selection onto a *frozen* VLM navigation or VLA policy were not found; the closest embodied works either fine-tune the VLM and use query-agnostic memory (StreamVLN: 8 memory frames + sliding window of 8 turns + voxel pruning; MemoryVLA: attention-retrieved perceptual/cognitive memory bank with similarity-based merging), or use a frozen LLM/VLM with an external text/CLIP memory and agentic retrieval (ReMEmbR, CMMR-VLN). The best evidence that memory selection matters is StreamVLN's ablation where 8×196 memory tokens (45.5 SR) beat using all visual context (40.0 SR).

### Cited Findings
- StreamVLN (arXiv 2507.05240): built on LLaVA-Video-7B (Qwen2-7B), fully fine-tuned (LR 2e-5 LLM, 5e-6 vision encoder); fast window = 8 recent observation-action turns (4 actions each); slow memory = 8 frames per session at 196 tokens/frame, temporal sampling follows NaVILA (fixed count, not query-aware); R2R-CE val-unseen SR/SPL 52.8/47.2 (56.9/51.9 with extra data) vs NaVILA† 54.0/49.0, Uni-NaVid† 47.0/42.7; memory-size ablation 2×196 → 37.3 SR, 4×196 → 38.9, 8×196 → 45.5, all visual context → 40.0; ≈0.27 s per 4 actions; KV reuse removes >99% of prefill — [StreamVLN](https://arxiv.org/html/2507.05240v1).
- MemoryVLA (arXiv 2508.19236; ICLR 2026 proceedings): 7B Prismatic VLM (DINOv2+SigLIP, LLaMA-7B) + ~300M diffusion-transformer action expert; Perceptual-Cognitive Memory Bank with up to L entries per stream; retrieval = scaled dot-product attention from current tokens over the bank with sinusoidal timestep encodings on keys; learned sigmoid gate fuses; consolidation = when bank exceeds L, average the adjacent pair with highest cosine similarity (no threshold); SimplerEnv-Bridge 71.9% (+14.6 over CogACT-Large), Fractal 72.7%, LIBERO 96.5%, real long-horizon temporal tasks 83% (+26 over CogACT); whether the VLM is frozen is not stated in the retrieved text — [MemoryVLA](https://arxiv.org/html/2508.19236v2); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1fa3d6ccbcd15f7285fee666b2bd57be-Abstract-Conference.html).
- CMMR-VLN (arXiv 2603.07997, 2026): zero-shot GPT-4o navigator; memory unit per Matterport3D viewpoint (panorama + Detic landmark text), CLIP+FAISS index; instruction-aware attention over candidate-view CLIP embeddings forms a query, best-matching past experience becomes a prompt rule; post-episode reflection stores successful trajectories (replaced only by a more efficient route) and first-wrong-decision for failures; R2R val-unseen SR/SPL 52/51 vs MapGPT 43/34, DiscussNav 43/40; ablation without rules SR 48.2/SPL 40; discrete R2R only, no R2R-CE/RxR-CE, no uniform-history baseline, no latency — [CMMR-VLN](https://arxiv.org/html/2603.07997v1).
- ReMEmbR (arXiv 2409.13682): frozen captioner + LLM agent over caption vector DB for long-horizon navigation QA; iterative retrieval beats single retrieval (0.72/0.56/0.61 vs 0.67/0.48/0.50) and beats dumping all captions into the LLM on short and long horizons; ≈25 s per question — [ReMEmbR](https://arxiv.org/html/2409.13682v1).
- ReKV reports egocentric gains on a frozen VLM that are directly relevant to first-person navigation streams: QAEgo4D +3.2, RVS-Ego +7.5 — [ReKV](https://arxiv.org/html/2503.00540v1).

### Inferences
- Nothing retrieved applies AKS/BOLT/MDP3-style instruction-conditioned selection to a frozen video-LLM navigation policy at every decision step; this is a visible gap. The ingredients exist: per-frame SigLIP/CLIP embeddings (already computed by most VLN stacks), an instruction text embedding (fixed per episode, so the text side is free), and millisecond selectors (ITS, Gumbel-Max, greedy DPP).
- StreamVLN's result that a compressed 8-frame memory beats "all visual context" suggests a frozen 7B video-LLM given uniformly strided history is likely losing accuracy to distraction/redundancy, which is exactly the failure mode query-aware + diversity selection targets.
- The instruction in VLN is a multi-step sub-goal sequence, so a single global query embedding may under-serve current sub-goal; VisualRouter's "global vs local" routing or per-sub-instruction queries (VideoAgent-style query generation) are the natural adaptations, at the cost of an extra LLM call.

### Gaps
- No paper found that reports uniform-stride vs query-aware history selection for a frozen VLM navigation policy on R2R-CE/RxR-CE; "Embodied VideoAgent", NaVILA memory details, Uni-NaVid token merging, and MemoNav were not retrieved this session.
- MemoryVLA's inference-latency appendix and ablations (no retrieval / no consolidation) were not in the retrieved text; whether its VLM is frozen could not be confirmed.

---

## KQ5. Compute overhead: negligible scorers vs extra VLM calls per frame

### Takeaway
Three cost tiers emerge. (1) Dual-encoder scoring on candidates: ≈1 image-encoder pass per candidate frame (BOLT: CLIP 1.21 s for the video vs 1.32 s VLM; DAFS reports CLIP ViT-B/32 selection 0.02 s once features exist), with the selection rule itself costing milliseconds. (2) Small-MLLM attention scoring: a single forward pass of a 2–3B model over pooled candidates (DAFS: 0.47 s select + 4.90 s decode, ≈4.7× uniform end-to-end). (3) Agentic / per-frame VLM calls: VideoAgent (multiple GPT-4 rounds + captioner per frame), ReMEmbR (≈25 s/question), ViaRL (8 s selection). ReKV internal retrieval is the only method that adds <15% latency to a frozen 7B model while being query-aware at answer time, but it requires keeping ~19 GB/h of KV cache.

### Cited Findings
- BOLT: CLIP 1.21 s + ITS 0.003 s on top of 1.32 s VLM (16 frames, A100); memory unchanged — [BOLT](https://arxiv.org/html/2503.21483v1).
- DAFS Table 3 (A100, 128→32): uniform 1.44 s total; CLIP ViT-B/32 select 0.02 s (+1.4 acc); DAFS 6.81 s total (+5.2 acc); ViaRL 12.49 s total; DAFS select 23× slower than CLIP but 17× faster than ViaRL — [DAFS](https://arxiv.org/pdf/2607.15689).
- Frame-Voyager: +27.6% latency, +2.9% memory with a 0.2%-parameter plug-in — [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf).
- MDP3: selection ≈32.8% of total latency (MiniCPM-V2.6); O(nk²) with lazy updates — [MDP3](https://arxiv.org/html/2501.02885v1).
- ReKV: internal retrieval 2.9→3.3 s latency, 21→38 GB GPU memory, KV cache 18.8 GB/h for 7B; external (SigLIP) retrieval 5.8 s / 55 GB — [ReKV](https://arxiv.org/html/2503.00540v1).
- TimeChat-Online DTD: 1.76× speedup from dropping ~83% of tokens; redundancy computed only on newly arriving frames — [TimeChat-Online](https://arxiv.org/html/2504.17343v1).
- VideoAgent: CLIP ≈1.9% of compute; cost dominated by up to 3 LLM calls per round plus VLM captioning — [VideoAgent](https://arxiv.org/pdf/2403.10517).
- Frame-Sampling benchmark: adaptive samplers (MaxInfo/CSTA) 3–5× slower than uniform, dominated by dense initial frame processing (>21 h vs 5–7 h on VideoMME) — [arXiv 2509.14769](https://arxiv.org/pdf/2509.14769).
- AKS: no runtime reported; authors note sparser candidate rates (0.1 fps) still beat baseline on LongVideoBench — [AKS](https://arxiv.org/pdf/2502.21271v1).
- StreamVLN: ≈0.27 s per 4 actions with KV reuse; voxel pruning is inference-only — [StreamVLN](https://arxiv.org/html/2507.05240v1).

### Inferences
- In a navigation loop the candidate set is the agent's own past frames, so the "dense initial processing" cost that dominates offline selectors is amortised: each new frame is embedded once (one SigLIP/CLIP pass), and per-step selection over N cached embeddings with a fixed instruction embedding is O(N) dot products plus a millisecond ITS/Gumbel/greedy-DPP step.
- Attention-based scorers (DAFS) or ReKV-internal retrieval are attractive because they reuse the policy's own VLM representations, but ReKV's KV-cache growth (≈19 GB/h at 7B) is a practical constraint for long episodes unless combined with DTD-style token dropping.

### Gaps
- No paper reports per-step overhead for query-aware selection inside a closed-loop robot policy.
- Q-Frame and VisualRouter do not quantify overhead.
