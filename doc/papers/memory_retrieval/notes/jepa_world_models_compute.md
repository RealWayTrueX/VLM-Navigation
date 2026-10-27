# JEPA-family video world models for navigation, and the 2×RTX 4090 compute budget

Scope: (a) V-JEPA 2 / V-JEPA 2-AC / V-JEPA 2.1 and other self-supervised video world models used for navigation or embodied planning (2024–2026); (b) whether a frozen Qwen2.5-VL-7B-Instruct or StreamVLN-7B controller + frozen V-JEPA 2/2.1 encoder + Habitat-Sim MP3D pipeline fits on 2×24 GB with acceptable latency. All figures carry their source; derived/unconfirmed numbers are explicitly labelled.

Research date: 2026-10-10.

---

## KQ1. V-JEPA 2 / V-JEPA 2-AC / V-JEPA 2.1: sizes, inputs, embeddings, planning results, checkpoints

### Takeaway
V-JEPA 2 ships ViT-L (300M) / ViT-H (600M) / ViT-g (1B) video encoders (tubelet 2×16×16, 16–64 frames, 256 or 384 px; ViT-g token dim 1408) plus a 300M action-conditioned predictor (V-JEPA 2-AC) whose CEM planning takes ~16 s per action on a single RTX 4090. V-JEPA 2.1 (arXiv 2603.14482, Mar–Jun 2026) retrains the recipe for dense features (dense predictive loss, deep self-supervision, image+video tokenizers, scaling to ViT-G 2B) and releases ViT-B (80M) / ViT-L (300M) distilled from ViT-G, plus ViT-g (1B) and ViT-G (2B), all at 384 px; it reports a TartanDrive navigation result (5.687 ATE) and +20 pts real-robot grasping over V-JEPA 2-AC. No official inference-VRAM figures exist for any of them.

### Cited Findings

**V-JEPA 2 (arXiv 2506.09985, Assran et al., Meta FAIR, June 2025)**
- Encoder sizes: "parameter counts ranging from 300 million (ViT-L) to 1 billion (ViT-g)"; body also gives ViT-H ≈ 600M — [arXiv 2506.09985 HTML](https://arxiv.org/html/2506.09985v1); [arXiv PDF](https://arxiv.org/pdf/2506.09985)
- Tokenization: "tubelets of size 2×16×16" (T×H×W); pretraining at 256×256 with 16 frames in warmup/constant phase, then cooldown at 384×384 with up to 64 frames (16 s); 128 and 256 frames gave no further gains — [arXiv 2506.09985 HTML](https://arxiv.org/html/2506.09985v1)
- Embedding dim: ViT-g feature maps have "shape 16×16×1408" (per temporal slice at 256 px) — [arXiv 2506.09985 HTML](https://arxiv.org/html/2506.09985v1)
- Released checkpoints and params (official README table): ViT-L/16 300M @256; ViT-H/16 600M @256; ViT-g/16 1B @256; ViT-g/16 1B @384. Download URLs `dl.fbaipublicfiles.com/vjepa2/{vitl,vith,vitg,vitg-384}.pt`; Hugging Face repos `facebook/vjepa2-vitl-fpc64-256`, `facebook/vjepa2-vith-fpc64-256`, `facebook/vjepa2-vitg-fpc64-256`, `facebook/vjepa2-vitg-fpc64-384` — [facebookresearch/vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md)
- HF card for `facebook/vjepa2-vitg-fpc64-384`: 1B params, tensor type F32, frames_per_clip = 64; usage via `AutoModel` + `AutoVideoProcessor` + `model.get_vision_features(...)`; single-image use = repeat the frame 16× along the time axis; no VRAM statement — [HF model card](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384)
- Attentive-probe results: ViT-L/16 SSv2 73.7 / Diving48 89.0 / EK100 R@5 32.7; ViT-g/16-384 SSv2 77.3 / Diving48 90.2 / EK100 39.7 — [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md)
- Video-QA with an 8B LLM on the frozen encoder: PerceptionTest 84.0, TempCompass 76.9, MVP 44.5, TemporalBench 36.7, TOMATO 40.3 — [arXiv 2506.09985 HTML](https://arxiv.org/html/2506.09985v1)
- Training compute: ViT-g naive 64×384×384 training "would require roughly 60 GPU-years" on A100s; progressive resolution gives "an 8.4× reduction in GPU time". No inference compute given — [arXiv 2506.09985 HTML](https://arxiv.org/html/2506.09985v1)

**V-JEPA 2-AC (action-conditioned world model)**
- Encoder frozen; predictor ≈ 300M params, 24 transformer layers, 16 heads, 1024 hidden, block-causal attention; trained on ~62 h of unlabeled DROID video (4-s clips, 16 frames at 4 fps, 256×256); actions = 7-D end-effector deltas, proprio = 7-D — [arXiv 2506.09985 PDF](https://arxiv.org/pdf/2506.09985)
- Planning: CEM with receding horizon; energy = L1 distance between predicted representation and goal representation; Table 3 (Lab 2): Cosmos (latent diffusion) 80 samples × 10 iters × horizon 1 = 4 min per action; V-JEPA 2-AC 800 samples × 10 iters × horizon 1 = 16 s per action; "both were run on a single NVIDIA RTX 4090 GPU" — [arXiv 2506.09985 PDF](https://arxiv.org/pdf/2506.09985)
- Franka results (10 trials, zero-shot, uncalibrated monocular RGB, two labs not in DROID): V-JEPA 2-AC Reach 100%, Grasp Cup 60–70%, Grasp Box 20–30%, Pick-Place Cup 80%, Pick-Place Box 50–80%; Octo ≤20% on grasp/pick-place; Cosmos 0–20% on grasp/pick-place — [arXiv 2506.09985 PDF](https://arxiv.org/pdf/2506.09985); [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md)
- Checkpoint `vjepa2-ac-vitg.pt`; loads via `torch.hub.load('facebookresearch/vjepa2', 'vjepa2_ac_vit_giant')` returning encoder + action-conditioned predictor; config `configs/train/vitg16/droid-256px-8f.yaml` — [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md)

**V-JEPA 2.1 (arXiv 2603.14482, Mur-Labadia, Muckley, Bar, Assran, Sinha, Rabbat, LeCun, Ballas, Bardes; v1 15 Mar 2026, v3 11 Jun 2026)**
- Four changes: (1) masking-based dense predictive loss where visible and masked tokens all contribute; (2) deep self-supervision (loss at multiple intermediate encoder layers); (3) multi-modal tokenizers for images and videos; (4) model + data scaling — [arXiv abs 2603.14482](https://arxiv.org/abs/2603.14482); [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md)
- Model family: ViT-g/G trained at 1B/2B; ViT-B (80M) and ViT-L (300M) distilled from ViT-G (frozen teacher replaces EMA target; loss only on teacher's last layer; predictor = 12 blocks + linear) — [arXiv 2603.14482 HTML](https://arxiv.org/html/2603.14482)
- Pretraining: video 16 frames @256, images @256; cooldown: video 64 frames @384, images @512; video tokenizer = 3D conv 16×16×2, image tokenizer = 2D conv 16×16; 135k iters + 12k cooldown, batch 128 clips + 2,304 images — [arXiv 2603.14482 HTML](https://arxiv.org/html/2603.14482)
- Released checkpoints (all 384 px): ViT-B/16 80M `vjepa2_1_vitb_dist_vitG_384.pt`; ViT-L/16 300M `vjepa2_1_vitl_dist_vitG_384.pt`; ViT-g/16 1B `vjepa2_1_vitg_384.pt`; ViT-G/16 2B `vjepa2_1_vitG_384.pt`; torch.hub entry points `vjepa2_1_vit_{base,large,giant,gigantic}_384`. README lists no HF repo for 2.1 — [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md)
- Headline results: 7.71 mAP Ego4D short-term object-interaction anticipation; 40.8 R@5 EPIC-KITCHENS action anticipation; +20 pts real-robot grasping success over V-JEPA 2-AC; 5.687 ATE on TartanDrive navigation (planning "10× faster than prior work (Bar et al., 2025)", i.e. NWM); 0.307 RMSE NYUv2 depth linear probe; 77.7 SSv2; 72.7 J&F YouTube-VOS; 85.0 mIoU Pascal VOC and 47.9 mIoU ADE20K linear-probe segmentation — [arXiv abs 2603.14482](https://arxiv.org/abs/2603.14482); [arXiv 2603.14482 HTML](https://arxiv.org/html/2603.14482)
- "We make our code and pretrained models publicly available" at github.com/facebookresearch/vjepa2 — [arXiv 2603.14482 HTML](https://arxiv.org/html/2603.14482)

### Inferences
- Token counts (derived from tubelet 2×16×16): 16 frames @256 px → 8×16×16 = 2,048 tokens; 64 frames @256 → 8,192 tokens; 64 frames @384 → 32×24×24 = 18,432 tokens. The 2.1 checkpoints are all 384 px, so a 64-frame clip on 2.1 is 18k tokens through a 1–2B ViT — heavier than the 2.0 256-px variants. For view retrieval, 16-frame or single-image (16× repeated) inputs are far cheaper.
- Weight memory (derived): ViT-L 300M ≈ 0.6 GB bf16 / 1.2 GB fp32; ViT-g 1B ≈ 2 GB bf16 / 4 GB fp32 (HF cards store F32); ViT-G 2B ≈ 4 GB bf16. Weights alone are not the constraint; activation memory for 8–18k-token attention is, and should be measured with SDPA/flash attention enabled.
- Standard ViT widths (ViT-L 1024, ViT-H 1280) are not stated in the sources retrieved; only ViT-g = 1408 is confirmed.
- V-JEPA 2-AC's 16 s/action for 800-sample CEM on an RTX 4090 is the only official latency datapoint and implies the frozen ViT-g + 300M predictor forward pass at 256 px is tractable on 24 GB, but it is an arm-manipulation setting with 7-D actions; it has not been applied to discrete VLN actions.

### Gaps
- No official VRAM numbers for V-JEPA 2 / 2.1 inference at 16–64 frames (searched README, HF cards, arXiv; none state it). The HF card only shows `device_map="auto"`.
- V-JEPA 2.1 HTML was truncated before the TartanDrive/robot sections, so the navigation model (which encoder size, which planner) and the DINOv3 comparison numbers were not retrievable.
- Whether V-JEPA 2.1 has a 2.1-AC checkpoint released (the paper reports +20 pts grasping over 2-AC) could not be confirmed from the README.

---

## KQ2. Navigation world models and VLN (NWM, NavMorph, NavForesee, Memoir/"Dream to Recall", Dynam3D, PiJEPA): is JEPA used for memory, retrieval, or stop verification? R2R-CE results?

### Takeaway
No published VLN-CE work found uses V-JEPA / JEPA embeddings for memory, retrieval, or stopping verification. World-model VLN papers use RSSM latents over CLIP features (NavMorph), VLM-predicted DINOv2/SAM/depth latents (NavForesee), contrastive RSSM over DUET features (Memoir), or pixel/latent diffusion (NWM). The one JEPA-for-navigation line (PiJEPA, Drexel, 2026; V-JEPA 2.1's TartanDrive) is outdoor/real-world goal-conditioned planning on CAST/TartanDrive, not R2R-CE, and uses the world model only for MPPI cost, not memory or verification.

### Cited Findings
- **NWM (Navigation World Models, Bar, Zhou, Tran, Darrell, LeCun; CVPR 2025 oral; arXiv 2412.03572):** Conditional Diffusion Transformer (CDiT) scaled to ~1B params, trained on egocentric human/robot videos; used for planning from scratch, ranking trajectories from an external policy, and imagining trajectories from a single image; no mention of JEPA, no R2R-CE/indoor-benchmark results, no inference speed in abstract — [arXiv 2412.03572](https://arxiv.org/abs/2412.03572); [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Bar_Navigation_World_Models_CVPR_2025_paper.html); weights gated at [facebook/nwm](https://huggingface.co/facebook/nwm)
- **NavMorph (arXiv 2506.23468, CAS):** tailored RSSM (deterministic h_t + stochastic s_t), reconstructs 512-d visual-feature embeddings not pixels; backbones CLIP ViT-B/32 (RGB) + ResNet-50 (depth); Contextual Evolution Memory = 1,000 × 768-d scene-context vectors retrieved by cosine top-K (K=16 mono / 10 pano) and updated by forward blending (no test-time backprop); R2R-CE val-unseen monocular SR/SPL 47.91/33.22 vs VLN-3DFF 43.77/29.39; test-unseen 45.7/30.2; panoramic ETPNav 57/49 → 59/50, HNR 61/51 → 64/53; RxR-CE mono 30.76/22.84; trained on a single RTX 3090; test-time cost 21.22 s per instruction vs 20.53 s base — [arXiv 2506.23468 PDF](https://arxiv.org/pdf/2506.23468)
- **NavForesee (arXiv 2512.01550, CVPR 2026):** Qwen2.5-VL-3B-Instruct does hierarchical planning + world-model prediction of compact latents (depth, DINOv2, SAM features; no JEPA); short-term foresight ~5 steps, long-term to next milestone; memory = window of up to 20 past images; no separate verification step; R2R-CE val-unseen SR/SPL 66.2/59.7 vs StreamVLN 56.9/51.9 and NaVid 37.0/35.0; RxR-CE 66.3/53.2 vs StreamVLN 52.9/46.0; trained 3 epochs on 64 H20 GPUs, ViT frozen, features precomputed; inference hardware/latency not reported — [arXiv 2512.01550 PDF](https://arxiv.org/pdf/2512.01550); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/38279)
- **Memoir / "Dream to Recall" (arXiv 2510.08553, Xu, Pan, Liu; v2 Mar 2026):** language-conditioned RSSM world model with a contrastive (NCE) latent objective over DUET's observation encoder features (36 pano views avg-pooled); imagined future latents are the retrieval queries, matched by cosine similarity in a learned shared space against viewpoint-indexed observations and behavior histories; evaluated on IR2R and GSA-R2R (discrete graph), NOT R2R-CE; IR2R val-unseen SR/SPL GR-DUET 72.7/67.9 → +Memoir 77.6/73.3; Table IV: inference memory 2.6 GB vs GR-DUET 9.9 GB (the "74% reduction"), inference latency 0.31 s vs 0.25 s; GPU type not reported — [arXiv 2510.08553 HTML](https://arxiv.org/html/2510.08553v2); [abs](https://arxiv.org/abs/2510.08553)
- **Dynam3D (arXiv 2505.11383, NeurIPS 2025 oral):** LLaVA-Phi-3-mini (3.8B) with CLIP-ViT-L/14@336 patch features (768-d, 24×24), FastSAM instances, 3D patch/instance/zone memory; only retrieval is top-K instance merging; no stop verification; R2R-CE val-unseen SR/SPL 52.9/45.7 (test 51.4/44.8) vs NaVid 37.4/35.9, Uni-NaVid 47.0/42.7; per step on a single RTX 4090: ~649 ms inference (≈540 ms LLM), ~455 ms training; training on 2× RTX 6000 Ada ~9 days (bs 4, Adafactor, gradient checkpointing); representation pretraining 4× RTX 6000 Ada ~8 days — [arXiv 2505.11383 HTML](https://arxiv.org/html/2505.11383v1)
- **PiJEPA — "Policy-Guided World Model Planning for Language-Conditioned Visual Navigation" (arXiv 2603.25981, Chahe & Zhou, Drexel, Mar 2026):** fine-tuned Octo-Small policy proposes action chunks; MPPI refines them against a JEPA-style action-conditioned latent world model (multi-step rollout loss), cost = embedding distance to encoded goal; frozen encoders compared: DINOv2 ViT-S vs V-JEPA 2 ViT-L; "V-JEPA-2 gives stronger overall performance"; trained on the CAST dataset, real-world navigation; no R2R-CE/RxR-CE, no SR/SPL, no memory/retrieval/stop-verification component; language affects only the policy — [arXiv 2603.25981 HTML](https://arxiv.org/html/2603.25981); [abs](https://arxiv.org/abs/2603.25981)
- **V-JEPA 2.1 navigation:** 5.687 ATE on TartanDrive with planning "10× faster than prior work (Bar et al., 2025)" — [arXiv 2603.14482 HTML](https://arxiv.org/html/2603.14482)
- **DreamNav (arXiv 2509.11197)** and **DREAMWALKER (arXiv 2308.07498)** appeared in search as "imagination" VLN papers; DREAMWALKER is pre-2024 — [search result](https://arxiv.org/pdf/2509.11197); [DREAMWALKER](https://arxiv.org/pdf/2308.07498)
- **"Embodied Agents Take Control" (arXiv 2607.26148, Zhou et al., Jul–Sep 2026):** zero-shot navigation by a general reasoning model inside coding-agent harnesses with monocular RGB + discrete actions; ~70.7% SR default, 78% max effort; hybrid with a trained waypoint tool 76.7% SR at half the env steps and <¼ wall time; "longer horizons, latency, and context growth remain open barriers"; no JEPA/DINOv2, no explicit memory store — [arXiv abs 2607.26148](https://arxiv.org/abs/2607.26148)

### Inferences
- The retrieval-for-VLN precedent closest to the project is Memoir (imagined latent → cosine retrieval over viewpoint memory), but it is discrete-graph (IR2R) with DUET features; porting the idea to continuous R2R-CE with a frozen V-JEPA encoder as the retrieval space is not covered by any paper found.
- Every world-model VLN paper with R2R-CE numbers (NavMorph, NavForesee, Dynam3D) trains a predictor; none runs a frozen JEPA world model for stop verification. A frozen V-JEPA 2-AC-style "predict outcome of action, compare to goal/instruction" check in VLN-CE appears unoccupied.
- NavForesee's choice to predict DINOv2/SAM/depth latents (rather than JEPA) and PiJEPA's finding that V-JEPA 2 ViT-L beat DINOv2 ViT-S (unequal sizes) leave the "best latent for navigation prediction" question open.

### Gaps
- No paper found that reports R2R-CE SR/SPL with any JEPA-family encoder. Searches for "JEPA navigation", "V-JEPA 2 Habitat", "JEPA VLN" surfaced only PiJEPA (real-world, CAST) and V-JEPA 2.1 (TartanDrive).
- "DreamVLN" as a named method was not found; results were DreamNav (2509.11197, not fetched) and DREAMWALKER (2023). Not verified whether DreamNav uses JEPA.
- NWM full paper (datasets SCAND/TartanDrive/RECON/HuRoN, latent space, speed) was not fetched; only the abstract.

---

## KQ3. DINOv2 / SigLIP / CLIP / V-JEPA 2 for place recognition, view-similarity retrieval, re-identification indoors — strongest baseline for "retrieve an earlier view of this room"

### Takeaway
The VPR literature consistently finds self-supervised joint-embedding features (DINO/DINOv2) beat CLIP and MAE for place recognition, including indoor sets (AnyLoc: DINOv2-VLAD 75.2 R@1 on Baidu Mall vs CLIP-CLS 56.0); DINOv2 ViT-L/14 with VLAD or lightweight adapters (SelaVPR, 53M trainable params, 0.3 h on an RTX 3090) is the de-facto strong baseline. No source found that benchmarks V-JEPA 2 (or 2.1) features for place recognition or view retrieval; the only V-JEPA-2-vs-DINO comparison (DINOv3 vs V-JEPA 2 on UCF Sports) found DINOv3 clusters more sharply but V-JEPA 2 is more consistent.

### Cited Findings
- AnyLoc (arXiv 2308.00688): compared DINO, DINOv2, CLIP, MAE; "DINO, DINOv2, and CLIP all outperformed MAE"; best = value facet of layer 31 of DINOv2 ViT-G/14 (intermediate-to-deep layers beat the final layer); Recall@1 AnyLoc-VLAD-DINOv2 vs CLIP-CLS vs MixVPR vs CosPlace: Baidu Mall 75.2 / 56.0 / 64.4 / 41.6; Gardens Point 95.5 / 42.5 / 91.5 / 74.0; 17 Places 65.0 / 59.4 / 63.8 / 61.1; Hawkins (degraded hospital corridor) 65.2 / 33.0 / 25.4 / 31.4; Laurel Caverns 61.6 / 36.6 / 29.5 / 24.1; DINOv2 CLS beats CLIP CLS on average (structured 64.4 vs 53.7; unstructured 47.2 vs 39.4) — [AnyLoc PDF](https://arxiv.org/pdf/2308.00688)
- SelaVPR (arXiv 2402.14505): adapts frozen DINOv2 ViT-L/14 with adapters + local up-conv; ~53M trainable params (≈1/6 of 304M full FT); Recall@1 Pitts30k 92.8, MSLS-val 90.8, MSLS-challenge 73.5, Tokyo24/7 94.0, Nordland 85.2 (TransVPR 61.3); frozen DINOv2-GeM baseline 81.3 Pitts30k / 44.7 MSLS-val; training ~0.30 h/epoch (5k triplets) on a single RTX 3090; CLIP not compared — [SelaVPR PDF](https://arxiv.org/pdf/2402.14505)
- Indoor classification under temporal/lighting change (KTH-IDOL2): DINOv2 outperformed ConvNeXt/EfficientNet/ResNet/ViT, up to 98.02% accuracy; CLIP/SigLIP not included — [CONNECTech 2025](https://sol.sbc.org.br/index.php/connect/article/view/36503)
- "Temporal vs. Spatial: Comparing DINOv3 and V-JEPA2" (arXiv 2509.21595, Sep 2025): on UCF Sports action analysis, DINOv3 silhouette 0.31 vs 0.21, 6.16× separation ratio; V-JEPA 2 lower performance variance (0.094 vs 0.288); does not evaluate place recognition, retrieval, or re-ID, nor DINOv2/SigLIP/CLIP — [arXiv 2509.21595](https://arxiv.org/abs/2509.21595v1)
- Other 2024–2026 VPR foundation-model papers surfaced but not fetched: EffoVPR; D²-VPR (arXiv 2511.12528, distillation from visual foundation models); "Breaking the Frame" overlap-prediction VPR (arXiv 2406.16204); NYC-Indoor-VPR dataset (arXiv 2404.00504) — [search results](https://arxiv.org/pdf/2511.12528), [2406.16204](https://arxiv.org/pdf/2406.16204), [2404.00504](https://arxiv.org/pdf/2404.00504)
- V-JEPA 2.1 claims strong dense/temporal features (YouTube-VOS 72.7 J&F, VOC 85.0 mIoU) and cites DINOv3 as the reference model in its Figure 2 — [arXiv 2603.14482 HTML](https://arxiv.org/html/2603.14482)

### Inferences
- For "retrieve an earlier view of this room" the evidence-backed baseline is DINOv2 (ViT-L/14 or ViT-G/14) intermediate-layer patch features aggregated with VLAD/GeM (AnyLoc style, training-free) — it is the configuration repeatedly shown to beat CLIP on indoor/structured sets. SigLIP has no indoor VPR evidence in the sources retrieved.
- Using V-JEPA 2/2.1 as the retrieval encoder is unvalidated; a project ablation (V-JEPA 2.1 ViT-L vs DINOv2 ViT-L vs SigLIP on MP3D view pairs) would itself be a contribution. V-JEPA 2.1's dense-feature gains (segmentation/VOS) suggest its patch tokens may be VLAD-aggregable, but that is a hypothesis.
- AnyLoc's intermediate-layer finding implies retrieval quality from V-JEPA should be probed per layer, not just the final layer (V-JEPA 2.1's deep self-supervision makes intermediate layers explicitly trained).

### Gaps
- No benchmark of V-JEPA 2 or 2.1 on any VPR dataset, on MP3D/HM3D view re-identification, or on loop-closure found in 2024–2026 sources.
- No head-to-head of SigLIP vs DINOv2 for indoor VPR found in the sources fetched.
- EffoVPR / D²-VPR numeric results were not retrieved (not fetched).

---

## KQ4. Compute budget: Qwen2.5-VL-7B, StreamVLN-7B, V-JEPA 2 ViT-L/g, Habitat-Sim, 2×24 GB split, ~1,800 R2R-CE episodes in hours

### Takeaway
Weights fit: Qwen2.5-VL-7B-Instruct is ~8B params (≈17 GB bf16 to load) and a 4090 is rated "decent/tight" at bf16; V-JEPA ViT-L (0.6 GB) or ViT-g (2 GB bf16) plus Habitat-Sim (thousands of fps at 256²) fit on the second card. Latency is the binding constraint: the only measured VLN per-step numbers on a 4090 are ~0.65 s/step for a 3.8B VLM (Dynam3D) and 16 s/action for V-JEPA 2-AC CEM planning; StreamVLN's official eval assumes 8 GPUs (`torchrun --nproc_per_node=8`) and reports no latency or VRAM figures. A 2-GPU run of ~1,800 episodes is feasible in roughly a day, not hours, unless per-step latency is held near 1 s and the JEPA stage is called sparingly.

### Cited Findings

**Qwen2.5-VL-7B-Instruct**
- Official card: 7B instruct variant of a 3B/7B/72B family; Safetensors metadata reports 8B params; default visual tokens per image 4–16,384; recommended `min_pixels = 256*28*28`, `max_pixels = 1280*28*28` (i.e. 256–1,280 tokens/image) "to balance speed and memory usage"; recommends `flash_attention_2` "for better acceleration and memory saving, especially in multi-image and video scenarios"; video via frame list with `fps` and `max_pixels`; no explicit VRAM figures — [HF Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- Third-party estimate: "requires 17 GB of VRAM to load the model weights" at BF16, 23+ GB recommended; full 128K context "can add up to 7.2 GB" → 24.2 GB; RTX 4090 rated "Decent (enough VRAM, may be tight)"; ~39 tok/s on a 4090 at BF16 (formula-based, ±20%) — [llmrun.dev](https://llmrun.dev/model/qwen-qwen2-5-vl-7b-instruct)
- Third-party estimate (all labelled estimated, not measured): FP16 weights ~14 GB; Q8 ~7.5 GB; Q4_K_M 4.3 GB weights + 0.9 GB KV + 1.2 GB runtime + 2.4 GB headroom = 8.7 GB; Q4_K_M decode 98 tok/s, prefill 245 tok/s on a 4090; no multi-image discussion — [willitrunai.com](https://willitrunai.com/can-run/qwen-2.5-vl-7b-on-rtx-4090-24gb)
- vLLM has a published recipe page for Qwen2.5-VL-7B-Instruct and a forum thread on running it — [vLLM recipes](https://recipes.vllm.ai/Qwen/Qwen2.5-VL-7B-Instruct); [vLLM forum](https://discuss.vllm.ai/t/problem-with-qwen2-5-vl-7b/1065) (not fetched)

**StreamVLN-7B**
- Built on LLaVA-Video; checkpoints `mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` (benchmark) and `..._real_world`; eval = `sh scripts/streamvln_eval_multi_gpu.sh` for "multi-GPU evaluation with key-value cache support"; test env Python 3.9 / PyTorch 2.1.2 / CUDA 12.4; training via Slurm multi-node scripts, no GPU count or hours; no latency numbers; 2025-07-18 fix: `num_history` was not being passed at eval (defaulted to None); v1-3 results R2R-CE NE 4.90 / OS 63.6 / SR 56.4 / SPL 50.2, RxR-CE SR 54.4 / SPL 45.4 — [StreamVLN README](https://cdn.jsdelivr.net/gh/OpenRobotLab/StreamVLN@main/README.md)
- The official multi-GPU eval script is seven lines: `torchrun --nproc_per_node=8 --master_port=$MASTER_PORT streamvln/streamvln_eval.py --model_path $CHECKPOINT` with `MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet`; no episode-split or num_history args in the script — [streamvln_eval_multi_gpu.sh](https://github.com/OpenRobotLab/StreamVLN/blob/main/scripts/streamvln_eval_multi_gpu.sh)
- Paper (arXiv 2507.05240): trained on short clips (e.g. 16 frames) with a sliding window of N recent dialogue turns; voxel-based token pruning (back-project patch tokens with depth, keep most recent per voxel); "KV cache grows linearly ... 2K tokens can consume around 5GB of memory"; KV reuse eliminates "over 99%" of prefilling time; R2R-CE val-unseen SR/SPL NaVid 37.4/35.9, NaVILA 49.7/45.5, StreamVLN 52.8/47.2; RxR-CE SR 48.6; no training GPU count or per-step latency in the visible text — [arXiv 2507.05240 HTML](https://arxiv.org/html/2507.05240)

**Other VLN per-step latency on 24 GB cards**
- Dynam3D (3.8B LLaVA-Phi-3-mini): ~649 ms per inference step on a single RTX 4090, ≈540 ms of it LLM; real-world deployment on a 4090 + 64 GB RAM workstation — [arXiv 2505.11383 HTML](https://arxiv.org/html/2505.11383v1)
- NavMorph (non-LLM): single RTX 3090; ~21 s per R2R-CE instruction at eval, batch size 1 — [arXiv 2506.23468 PDF](https://arxiv.org/pdf/2506.23468)
- Memoir (DUET-based): inference memory 2.6 GB, 0.31 s/step — [arXiv 2510.08553 HTML](https://arxiv.org/html/2510.08553v2)

**V-JEPA 2 inference cost**
- V-JEPA 2-AC CEM planning (frozen ViT-g @256 px + 300M predictor, 800 samples × 10 iterations, horizon 1): 16 s per action on a single RTX 4090 — [arXiv 2506.09985 PDF](https://arxiv.org/pdf/2506.09985)
- No official VRAM figures (see KQ1 gaps) — [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md); [HF card](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384)

**Habitat-Sim**
- Habitat paper benchmark (MP3D scene 17DRP5sb8fy, Titan Xp): single process RGB 4,093 fps @128², 1,987 @256², 848 @512²; RGB+depth 2,050 / 1,042 / 423; 5 processes RGB 10,592 / 3,574 / 2,629; semantic sensor much slower on MP3D; no GPU-memory figures — [Habitat ICCV 2019 PDF](https://arxiv.org/pdf/1904.01201)

### Inferences
- **GPU0 (controller):** Qwen2.5-VL-7B bf16 ≈ 16.6–17 GB weights (8.3B × 2 B) leaves ~6 GB on a 24 GB 4090 for KV cache and activations. At the recommended 256–1,280 tokens/image, 3–8 images = ~0.8k–10k visual tokens. Using the Qwen2.5-VL-7B architecture (28 layers, GQA with 4 KV heads, head dim 128 — from the public config, not re-verified here), KV ≈ 2×28×4×128×2 B ≈ 57 KB/token → ~0.6 GB for 10k tokens, so 8 images at ~1,280 tokens should fit with flash-attention-2; prefill activations are the risk, so cap `max_pixels` (e.g. 512–768 tokens/image) if OOM. StreamVLN's own "2K tokens ≈ 5 GB" KV figure is far larger than this GQA-based estimate and is unexplained in the text — treat it as a warning that the LLaVA-Video stack may cache more than the LLM KV. StreamVLN-7B bf16 weights are of the same order (~15–17 GB); multi-image history with pruning should fit in 24 GB but is unmeasured publicly.
- **GPU1 (encoder + sim):** V-JEPA 2 ViT-L (0.6 GB bf16) or 2.1 ViT-L-384 (0.6 GB) is cheap; ViT-g (2 GB bf16) is fine for weights; a 64-frame 384-px clip is 18k tokens, which with SDPA/flash should run in a few GB of activations but is unmeasured. Habitat-Sim MP3D rendering at 256–512 px RGB-D is hundreds-to-thousands of fps, i.e. <5 ms/step, negligible vs the VLM; its scene GPU memory on MP3D is typically a few GB but no source states it.
- **Episode throughput (derived, parametric):** R2R-CE val-unseen is ~1.8k episodes (the prompt's figure; episode count not re-verified from the VLN-CE paper). If an episode averages S steps and the per-step cost is t_VLM + f·t_JEPA (f = fraction of steps that invoke the JEPA module), total ≈ 1,800·S·(t_VLM + f·t_JEPA)/N_GPU. With t_VLM ≈ 0.7–1.5 s (Dynam3D-class 4090 latency, 7B likely at the upper end), S ≈ 40–80, f·t_JEPA ≈ 0.1–0.3 s and N_GPU = 2 (both cards running a controller copy, or one controller + one encoder pipelined): ≈ 10–30 GPU-hours → roughly 0.5–1.5 days wall-clock on 2 GPUs. "Hours" is reachable only with S·t_step ≲ 30 s/episode (e.g. KV-cached StreamVLN at <0.5 s/step) and no CEM-style planning. V-JEPA 2-AC's 16 s/action CEM is incompatible with per-step use (1,800×60×16 s ≈ 20 days); any JEPA "outcome prediction" must be a single forward pass per candidate, not 800-sample CEM.
- The official StreamVLN eval assumes 8 processes/GPUs; running it on 2 GPUs means `--nproc_per_node=2`, which is a trivial change only if `streamvln_eval.py` shards episodes by rank (not verified; the file could not be fetched through the proxy).

### Gaps
- No public measured VRAM/latency for StreamVLN-7B inference, nor any GitHub issue on 24 GB cards (GitHub issue search blocked by proxy/robots; README and script give none).
- No measured VRAM for Qwen2.5-VL-7B bf16 with 3–8 images; only estimates (17 GB weights) — the project should microbenchmark.
- No measured VRAM/latency for V-JEPA 2/2.1 ViT-L or ViT-g at 16–64 frames.
- Habitat-Sim GPU memory per MP3D scene not found in sources.
- R2R-CE val-unseen episode count and mean step count were not re-verified from the VLN-CE paper in this pass.

---

## KQ5. LoRA / light fine-tuning precedent for 7B VLN models on a single 24 GB GPU

### Takeaway
No VLN-specific LoRA/QLoRA-on-24 GB precedent was found; all 2025–2026 VLM-based VLN works fine-tune on multi-GPU 48–96 GB class hardware (NavForesee 64×H20, Dynam3D 2×RTX 6000 Ada for 9 days at bs 4 with gradient checkpointing for a 3.8B model). The closest lightweight precedents are (i) SelaVPR's adapter tuning of DINOv2 ViT-L in 0.3 h on an RTX 3090, (ii) NavMorph's full world-model training on a single RTX 3090, and (iii) Memoir's 13.1 GB training memory; generic QLoRA guides place 7B QLoRA well under 24 GB.

### Cited Findings
- Dynam3D navigation training: 2× RTX 6000 Ada, ~9 days, batch 4, lr 1e-6, Adafactor + gradient checkpointing (3.8B VLM, all params trained except feature field/representation model) — [arXiv 2505.11383 HTML](https://arxiv.org/html/2505.11383v1)
- NavForesee: 3 epochs on 64 NVIDIA H20 GPUs, bs 4, lr 1e-5, ViT frozen, depth/semantic features precomputed — [arXiv 2512.01550 PDF](https://arxiv.org/pdf/2512.01550)
- NavMorph: trained on a single RTX 3090 (10k R2R-CE / 20k RxR-CE episodes, lr 1e-5) — [arXiv 2506.23468 PDF](https://arxiv.org/pdf/2506.23468)
- Memoir: train memory 13.1 GB / 0.53 s per iteration vs GR-DUET 29.4 GB / 4.39 s (GPU unspecified) — [arXiv 2510.08553 HTML](https://arxiv.org/html/2510.08553v2)
- SelaVPR: ~53M trainable adapter params on frozen DINOv2 ViT-L; 0.30 h per epoch on a single RTX 3090; 0.12 h (0.4 epoch) already SOTA — [SelaVPR PDF](https://arxiv.org/pdf/2402.14505)
- PiJEPA: fine-tunes Octo-Small policy + trains a JEPA world model on frozen DINOv2 ViT-S / V-JEPA 2 ViT-L features (compute not reported in fetched text) — [arXiv 2603.25981 HTML](https://arxiv.org/html/2603.25981)
- Qwen official LoRA/QLoRA fine-tuning docs exist (search hits, not fetched) — [Qwen LoRA docs mirror](https://mintlify.com/QwenLM/Qwen/finetuning/lora); [QLoRA](https://www.mintlify.com/QwenLM/Qwen/finetuning/qlora)

### Inferences
- The cheapest "small trained component" consistent with the budget is not a LoRA on the 7B controller but a lightweight head over frozen features: an adapter/VLAD retrieval head on frozen DINOv2 or V-JEPA 2.1 ViT-L (SelaVPR-scale, <1 GPU-hour on a 24 GB card), or a small latent predictor/verifier (NavMorph/Memoir-scale, single 3090/4090). A QLoRA on Qwen2.5-VL-7B is plausible on 24 GB for text-light tasks but would require freezing/precomputing the vision tower and short multi-image contexts; no VLN paper demonstrates it.

### Gaps
- No paper found reporting LoRA/QLoRA of a 7B VLN model (NaVid, NaVILA, StreamVLN, Uni-NaVid) on a single 24 GB GPU with cost figures.
- Qwen's official LoRA/QLoRA VRAM tables were not fetched; generic guides only.

---

## Summary of what is unoccupied vs. already done (for the gap analysis)
- Done: JEPA latent world model for MPPI planning in real-world goal-conditioned navigation (PiJEPA, CAST dataset; V-JEPA 2.1 TartanDrive); RSSM/CLIP-feature world models with memory banks for R2R-CE (NavMorph); VLM-internal latent foresight (NavForesee, DINOv2/SAM/depth); imagination-guided retrieval over viewpoint memory on discrete IR2R (Memoir, DUET features); 3D token memory (Dynam3D, CLIP).
- Not found anywhere: (1) frozen V-JEPA 2/2.1 features as the memory/retrieval space for VLN-CE; (2) JEPA-based predicted-outcome checks for stop/verification in R2R-CE; (3) any VPR/view-retrieval benchmark of V-JEPA 2/2.1 vs DINOv2/SigLIP indoors; (4) measured 24 GB VRAM/latency for StreamVLN-7B or for V-JEPA 2.1 at 16–64 frames.
