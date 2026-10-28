# Experiment: training-free stop verifier with JEPA-retrieved evidence on the frozen StreamVLN (course report main result)

English | [简体中文](2026-10-28_stop_verifier.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-28 (Asia/Dubai)
- Experiment IDs: `SV-dev` (development), `SV-R` and `SV-J` (full runs); paired with `HPC-M1` and compared with `HPC-M4` of the [HPC record](2026-10-27_hpc_madar_streamvln.md)
- Category: `comparison` (method against the baseline), with `diagnostic` ablations
- Status: **planned**; the verifier environment and weights are being prepared
- Review status: draft
- Background: course proposal *Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification* (2026-09-18); the user chose its goal verification as the course report's main result (2026-10-28)
- Maintenance: protocol below written before any development run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.

## Question and protocol fixed in advance

**Question.** Does verifying the frozen StreamVLN's proposed stops with a frozen Qwen2.5-VL-7B judge, which checks the instruction's goal conditions, raise the success rate on R2R-CE val-unseen? Under the same image budget, does evidence retrieved from a V-JEPA 2.1 keyframe memory beat the most recent frames?

**Why this design** (from the [HPC record](2026-10-27_hpc_madar_streamvln.md) and the G1 study): a published zero-shot evaluation gives Qwen2.5-VL-7B SR 23 on 100 R2R-CE episodes (HiMemVLN, arXiv 2603.14807), so StreamVLN stays the navigator; re-selecting the navigator's own memory frames with the true route gains nothing (−0.92, CI [−2.39, +0.65]), so retrieval serves the verifier; removing memory mainly breaks stopping, so the stop decision is what is verified.

### Compared systems (all on the same frozen StreamVLN, episodes, seeds and hardware)

| ID | System | Source |
| --- | --- | --- |
| B | Baseline (frozen StreamVLN, uniform memory) | HPC-M1, not rerun |
| T | ReInsVLN reminder replication (text arm 1) | HPC-M4 |
| V-R | Verifier with recent evidence | SV-R |
| V-J | Verifier with JEPA-retrieved evidence | SV-J |

Ablations, on the development episodes and, if time allows, on the full set: V-0 (current view only, no second stage) and V-J without the checklist (one "have you arrived?" question).

### Fixed design

- **Judge.** Qwen2.5-VL-7B-Instruct, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, bf16, greedy decoding, PyTorch SDPA attention; at most 640×480 pixels per image. Prompts are versioned in the repository; their hash enters the run fingerprint.
- **Checklist.** One text-only judge call at episode start turns the instruction into 1–4 conditions that must hold where the agent stops (route-only conditions excluded), returned as JSON and cached for the episode. During verification each condition is *supported*, *contradicted* or *unknown*; an object outside the view makes its relation unknown, not contradicted.
- **Keyframe memory.** At every navigator decision call (at most every four steps) the current view enters a first-in-first-out memory of at most 64 keyframes per episode with its V-JEPA 2.1 embedding: ViT-L/16 distilled from ViT-G (`vjepa2_1_vitl_dist_vitG_384.pt`, code `facebookresearch/vjepa2@204698b`), image path (4-D input), centre crop to 480×480 and resize to 384×384, ImageNet normalisation, mean of the final-layer patch tokens, L2-normalised.
- **Evidence.** Budget: the current view plus two earlier views. V-R uses the two most recent keyframes before the current one; V-J uses the two keyframes with the highest cosine similarity to the current view, excluding the two most recent decision calls and any keyframe whose similarity to an already chosen one exceeds τ.
- **Gate.** When the navigator's next action is STOP: stage 1 asks the judge with the current view. All conditions supported and arrival supported → accept; any condition or arrival contradicted → reject; otherwise stage 2 asks again with the current view and the two evidence views, under the same rule. Conditions still unknown after stage 2 are handled by a policy chosen on the development episodes (reject or accept).
- **Rejection.** The stop is replaced by the navigator's most probable non-STOP action at that decision (its recorded output probabilities); STOP is masked out of the navigator's generation for the next N steps; at most R stops per episode are rejected, after which the next proposed stop is accepted.
- **Evaluation-side record.** At every proposed stop the evaluator records the true geodesic distance to the goal for analysis only; it never reaches the judge.

### Development (fixed before any development run)

- **Episodes.** R2R-CE val-seen (extracted from the stored `R2R_VLNCE_v1-3` archive); 6 scenes drawn with seed 20261028 from the val-seen scenes, all their episodes, at most 150 (random subsample with the same seed if more). The scenes are downloaded with the official script; val-unseen is not used for development.
- **Tuned, with these candidates only:** N ∈ {4, 8, 16}; R ∈ {1, 2}; τ ∈ {0.90, 0.95} (V-J only); the unresolved-after-stage-2 policy ∈ {reject, accept}; prompt wording, each version logged.
- **Criterion.** Shared settings (N, R, policy, prompts) maximise the mean paired ΔSR of V-R and V-J against the development baseline; τ maximises V-J's. Ties go to fewer rejected stops that would have succeeded. The chosen values are fixed in this record before the first full run.

### Full evaluation

- All 1,839 val-unseen episodes on one H200 with three navigator processes (the M1 layout), the verifier service on the same GPU, paired episode by episode with M1.
- Determinism check: in every episode the actions before the first proposed stop must equal M1's.

### Endpoints and interpretation

- **Primary:** ΔSR(V-J − B) with the paired 95% bootstrap CI over episodes (2,000 resamples), the CI clustered by scene, and exact McNemar.
- **Secondary:** ΔSR(V-R − B); ΔSR(V-J − V-R); ΔSPL; never-stopped rate, SR among stoppers, forced-stop SR; proposed, accepted and rejected stops; rejected stops that would have failed and whose episode then succeeded (*corrected*); rejected stops that would have succeeded (*false rejections*) and their outcomes; judge calls, seconds per episode, peak GPU memory.
- **Improvement** is claimed only if the CI lower bound of ΔSR(V-J − B) is above 0 and McNemar p < 0.05; **retrieval helps** only if the CI lower bound of ΔSR(V-J − V-R) is above 0. Otherwise the result is reported as null, with the accounting above.
- Bound: on the baseline's own trajectories, a better choice of *when* to stop can add at most 7.61 points (failure analysis on the RTX 4090 run). A gate that rejects stops changes the trajectory afterwards, so it is not bounded by this, and it can also turn successes into failures.

## Reproducible setup

- Separate checkout `VLM-Navigation-verifier` and runtime root `vln-runtime-verifier` (StreamVLN patch with the gate), so the queued HPC-M0 to M4 runs are untouched; verifier environment, weights and code in a separate `verifier/` folder inside the user's directory.
- Verifier environment: Python 3.11, torch 2.5.1+cu121, torchvision 0.20.1, transformers 4.51.3, accelerate 1.6.0, einops 0.8.1, timm 1.0.15, numpy 1.26.4; the full `pip freeze` and the SHA256 of all weight files are recorded when the setup finishes.
- The gate parameters, the judge and encoder identities and the prompt hash enter the run fingerprint; runs with different gate settings are never resumed into each other.

## Run log

| Time (Asia/Dubai) | Step | Result / evidence |
| --- | --- | --- |
| 2026-10-28 07:03 | Protocol fixed (this record). Verifier setup started on the login node (no GPU): V-JEPA 2.1 ViT-L checkpoint (5.15 GB, URL from the repository's commented base URL; the hub module at this commit points at localhost), Python environment, Qwen2.5-VL-7B-Instruct at the pinned revision | `verifier/logs/setup.log` |

## Results

None yet.

## Evidence, conclusions and limitations

None yet.
