# Experiment: training-free stop verifier with JEPA-retrieved evidence on the frozen StreamVLN (course report main result)

English | [简体中文](2026-10-28_stop_verifier.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-10-28 (Asia/Dubai)
- Experiment IDs: `SV-dev` (development), `SV-R` and `SV-J` (full runs); paired with `HPC-M1` and compared with `HPC-M4` of the [HPC record](2026-10-27_hpc_madar_streamvln.md)
- Category: `comparison` (method against the baseline), with `diagnostic` ablations
- Status: **finished: no improvement** (2026-10-29 10:50): GPU smoke test passed (2026-10-28 10:06). After it the checklist prompt was revised five times, to `sv-prompts-v2` … `sv-prompts-v6` (see "Changes after the GPU smoke test"). v3, v4 and v5 failed their checklist criteria, and v3's grid was cancelled before any run started. v6 passed (2026-10-28 16:27). The development grid with v6 finished on 2026-10-29 at 02:03, and the settings for the full runs were chosen by the rule fixed in advance (see "Settings chosen on the development grid"). No setting raised SR on the development episodes (see "Results"). The two development ablations finished on 2026-10-29 at 03:43, and neither raised SR (see "Ablations on the development episodes"). The full runs finished at 07:23 (SV-R) and 08:03 (SV-J); neither changed SR against M1 (see "Full runs" and "Evidence, conclusions and limitations"). Systems B (HPC-M1) and T (HPC-M4) are done (see the HPC record)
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

### Implementation details fixed before any development run (2026-10-28, patch v6)

These follow from the design above or from the evaluator's structure; none was chosen by looking at any result.

- **Where the gate acts.** Only the executed action changes. The navigator's dialogue history keeps what it generated, including a rejected STOP; after a rejection the rest of that action chunk is dropped and the navigator is asked again at the next step.
- **Fallback action.** The movement token (↑, ←, →) with the highest log-probability at the position where STOP was generated, read from the navigator's raw output logits (the gate therefore turns on logit output, as M1 also logs it; decoding is unchanged). If STOP was not generated as a token (the invalid-output rule's STOP), the fallback is forward.
- **Masking.** For the N steps after a rejection, the navigator's `generate` call gets `bad_words_ids` with the STOP token. A STOP that still occurs while masked (the invalid-output rule, or STOP spelled by other tokens) is replaced by the fallback without asking the judge and does not count towards R.
- **Call alignment.** The navigator decides every four steps and its memory sessions start every 32 steps. A rejection moves the next call off this grid, so that call's actions are executed only up to the next multiple of four; afterwards the grid is as before. Without this the evaluator's session check fails at the next session start. With the gate off nothing changes (the CPU replay harness checks that patch v6 with the gate off reproduces v5's inputs and actions).
- **Keyframes and evidence.** The view at every navigator decision call enters the keyframe memory with its step. V-R uses the two latest keyframes before the current step; V-J excludes exactly those two, so the two arms never share an evidence frame.
- **V-JEPA input (correction of the wording above).** The encoder's image path takes a 5-D input with a time dimension of 1, `[B, 3, 1, 384, 384]`, not a 4-D one; the weights stay in fp32 and run under bf16 autocast (the RoPE attention upcasts queries and keys). The crop is the centre square of the shorter side, 480×480 for the 640×480 views.
- **Service.** The judge and the encoder run in one service process per Slurm job (own Python environment, Unix socket in the runtime's temporary folder), shared by the three navigator processes; model calls are serialised. Every request is logged (`audit/requests.jsonl`) with 320×240 thumbnails of the pictures behind each verification.
- **Development episodes** (drawn by `prepare_sv_dev.py` from the stored archive, before any run): 6 of the 53 val-seen scenes, `1pXnuDYAj8r`, `e9zR4mvMWw7`, `i5noydFURQK`, `kEZ7cmS4wCh`, `r1Q1Z4BcV1o`, `rPc6DW4iMge`, with all their 121 episodes (fewer than 150, so no subsample). val-seen annotation SHA256 `7fc94841…`; manifest `sv_dev.json` `2e2ca10f…`; a 6-episode smoke manifest (the first episode of each scene, engineering checks only) `acb60f08…`. None of these scenes is a val-unseen scene.
- **Layout.** As M1: one H200, three navigator processes, 12 CPUs, 192 GB, plus the service on the same GPU. The development baseline is patch v6 with the gate off on the same episodes.

### Changes after the GPU smoke test (2026-10-28, before any development run)

The smoke test (run log, 10:06) checks engineering only. Its navigation outcomes are not used for these or any later choices.

- **Checklist prompt `sv-prompts-v2`.** We read the smoke audit because the judge had marked conditions *unknown* at stops close to the goal. It showed that the v1 checklists do not meet the definition under "Fixed design":
  - All six had exactly four conditions.
  - They included landmarks of the route (the beach painting, the white couch, the chair with the pillow).
  - They included details the instruction does not state ("the first door on the left is closed", "facing north", "near a railing", "facing a wall").
  - One omitted the place to stop (the closet).

  v2 changes only the checklist prompt. It asks for the stopping place only, with as few conditions as needed (at most four), no landmarks the agent only passes, no added details and no compass directions. It gives three invented examples (no dataset instruction). The verification and arrival prompts, the parser and the decision rule are unchanged.
- **Checklist comparison and `sv-prompts-v3`.** Both versions turned all 121 development instructions into checklists. This was text only, with no navigation (`sv_checklists.py`, run log 10:22). The counts are mechanical:
  - *Unstated facing*: a condition about the direction to face when the instruction never says "face" or "facing".
  - *Generic*: "in a room", "waiting", "on the left/right side", "outside".
  - *Negative*: a condition containing "not".

  | Version | Lists with exactly 4 / exactly 2 conditions | Unstated facing | Generic | Negative | Compass |
  | --- | --- | --- | --- | --- | --- |
  | v1 | 119 / 0 | 87 | 13 | 43 | 1 |
  | v2 | 0 / 116 | 33 | 32 | 1 | 0 |
  | v3 (CPU preview) | 1 / 44 | 1 | 11 | 0 | 0 |
  | v4 (CPU) | 1 / 33 | 0 | 6 | 0 | 0 |
  | v5 (CPU) | 0 / 30 | 0 | 7 | 0 | 0 |
  | v6 (CPU) | 0 / 22 | 0 | 5 | 0 | 0 |

  v2 removed the padding to four but padded to two. The second condition was often invented (facing the stairs, the pool, the bed) or generic. The stairs example's "facing the front door" was copied into three stairs instructions. Such conditions are what the decision rule rejects whenever the judge calls them contradicted, whatever the unresolved policy.

  v3 first asks the judge to copy, word for word, the part of the instruction that says where to stop (`stop_text`), and then to write conditions from that part only, with no direction to face unless the part states one. Its three invented examples have one, one and two conditions and contain no stairs. The parser reads only `conditions`, so it is unchanged; the full reply, `stop_text` included, stays in the audit log.

  The prompt for the grid is chosen on these text-only counts and on reading the lists, never on navigation outcomes. Only one prompt goes into the grid. v3 is accepted only if all of the following hold. These criteria were written before any v3 list was seen:
  - every reply parses;
  - `stop_text` is copied verbatim from the instruction in at least 90% of the lists;
  - at most 5 conditions have an unstated facing, at most 5 are generic, at most 2 are negative, and none uses a compass word;
  - reading all lists finds no object from an example copied into a list whose instruction does not name it. v1 and v2 stay in `verifier_prompts.py` for reproduction; v1 was used only in the smoke test, and v2 only in this comparison.
- **v3 fails; `sv-prompts-v4`.** The GPU queue was about a day long, so v3's lists were first made on the CPU partition (bf16, same script, weights and manifest; run log 15:15). On these lists v3 fails two of its criteria:
  - 119 of 121 replies parse. The other two are empty lists: the instruction ends in a bare "stop" or "Wait here", and the place comes just before it ("Continue up the stairs and stop."; "… until you reach a series of sculptures of a man diving. Wait here.").
  - 11 conditions are generic: 3 "waiting", 5 only "in a room", 3 "outside" (all three stated by their instructions).
  - The other criteria hold: `stop_text` is copied verbatim in 115 of 121 lists (95%); 1 unstated facing, 0 negative, 0 compass.
  - Reading all 121 lists also found: one list stops at an earlier place than the last one named (the bedroom instead of the closet inside it); two conditions describe an action ("moving towards a couch", "going ahead towards the middle of the kitchen"); and one possible copy from an example ("in a dining room" for an instruction that names only a dining table).

  Both failures come from the prompt, not from numerical detail, so v3 was rejected without waiting for its GPU lists, and its GPU check and grid were cancelled before any of them started (run log 15:17). v4 changes only the checklist prompt:
  - `stop_text` is "usually the last place the instruction names", and a bare "stop" or "wait there" is copied together with the words just before it that name the place;
  - a condition says where the robot is, never what it does (no waiting, stopping or moving);
  - never only "in a room": say which room, or what the part says is in it;
  - the dining-room example is replaced by an invented one with a bare "Wait there." and a room named by its contents (bookshelves, a tall clock).

  v4's prompt hash is `b54b3b59…`. **v4 acceptance, written before any v4 list was seen**: the same criteria as v3 (every reply parses; `stop_text` verbatim in at least 90% of the lists; at most 5 unstated facing, at most 5 generic, at most 2 negative, no compass word; reading all lists finds no object from an example copied into a list whose instruction does not name it). The examples' objects are a bathroom sink, an office doorway, bookshelves and a tall clock, and their routes name a piano, a bed, a bedroom, a hall, a kitchen and a hallway.
- **CPU lists in place of GPU lists (fixed before any v4 list was seen).** v4's comparison runs on the CPU partition. Greedy replies can differ between CPU and GPU kernels, so the same jobs regenerate the v2 lists:
  - If at least 90% of them equal the GPU lists of job 1511459 (same conditions in the same order), the CPU lists stand in for GPU lists in this check. Otherwise the acceptance waits for a GPU check.
  - Either way, the lists the grid itself generates on the GPU (audit log) are compared with the CPU lists afterwards, and the agreement is reported.
  - Result (run log 16:14): 110 of the 121 v2 lists (90.9%) are identical on CPU and GPU, so CPU lists stand in for GPU lists. Of the 11 differences, 5 are only an article or a final full stop; the other 6 word a condition differently, and in one of them the CPU list says "waiting" where the GPU list does not.
- **v4 fails; `sv-prompts-v5`.** On the first 104 of the 121 development episodes (CPU; run log 15:53) v4 already failed two criteria, which the remaining lists could only confirm. On all 121 (run log 16:14):
  - One reply does not parse: again "… sculptures of a man diving. Wait here.", with an empty list.
  - 6 conditions are generic: 4 "The robot is waiting", although the prompt forbids it, and 2 "outside", both stated by their instructions. No condition says only "in a room" any more.
  - `stop_text` is verbatim in 112 of the 121 lists (92.6%); there is no unstated facing, negative condition or compass word.

  Asking for the stopping *part* still makes the judge copy the stop or wait verb, which then turns into a condition. v5 asks only for the words that name the place (`place`), never the words for stopping or waiting; a bare final "stop" or "wait here" points to the place named just before. Its examples show "wait next to …", "… Stop there." and "… and wait", each without an action condition. The parser still reads only `conditions`. Prompt hash `a7b57602…`.

  **v5 acceptance, written before any v5 list was seen:** the same criteria as for v3 and v4, with `place` in the role of `stop_text` (verbatim in at least 90% of the lists). The examples' objects are those of v4. The CPU stand-in rule above applies unchanged; v2's CPU–GPU agreement is measured once, in the v4 jobs.
- **v5 fails; `sv-prompts-v6`.** On all 121 lists (CPU; run log 16:14) v5 removes both v4 failures: every reply parses, the sculptures instruction included, and no condition says "waiting". It fails two other criteria:
  - 7 conditions are generic: 3 "outside" (stated by their instructions), 3 "The robot is on the left side." made from "on your left" or "on the left", and 1 only "in a room".
  - `place` is verbatim in 107 of the 121 lists (88.4%, below 90%): the judge tidied the words rather than copying them ("at the bottom of the stairs" for "a the bottom of the stairs", "in front of a bed" for "in front of bed").
  - No unstated facing, negative condition or compass word.
  - Reading all 121 lists finds no object copied from an example, and the closet instruction now ends in the closet. Problems the criteria do not count remain in a few lists: a place in the middle of the route (the second square table; the house rather than the black tile strip), a route landmark added ("a stairway near the robot", "next to three steps"), and one action ("moving towards a couch").

  v6 keeps v5 and adds two rules: copy the place exactly as written, spelling mistakes included, as a run of consecutive words; and keep "left" or "right" with the thing it describes, never as a condition of its own. The office example now ends "… the doorway of the office on the right. Stop there." to show the second rule. Prompt hash `26b6174d…`.

  **v6 acceptance, written before any v6 list was seen:** the same criteria as for v5.
- **v6 accepted.** On all 121 lists (CPU; run log 16:27) every criterion holds:
  - Every reply parses.
  - `place` is verbatim in 113 of the 121 lists (93.4%).
  - No unstated facing, negative condition or compass word.
  - 5 generic conditions: 3 "outside" (stated by their instructions), 1 only "in a room", and "The robot is on your left.". The pattern behind the counts misses the last one (it looks for "on the left side"), but it is the same kind of condition, so it is counted.
  - Reading all 121 lists finds no object copied from an example.

  Lists have one condition in 98 cases, two in 22 and three in 1. Problems the criteria do not count remain in a few lists, and the record keeps them as known limits of the checklist: a place in the middle of the route (the second square table; the house rather than the black tile strip; the fountain rather than the door after it), a route landmark added ("next to three steps"), an action ("moving towards a couch"), and two odd phrasings ("The robot is up the stairs.", "The robot is on the left side of the hallway."). v6 goes into the development grid; its GPU lists from the grid's audit log are compared with these CPU lists afterwards (rule above).
- **Audit images.** In the smoke job the `jepa` run's thumbnails overwrote those of the `recent` run for the same episode and step, because the file names contained only those two. The service now prefixes a running number and returns the names in its reply, so they are kept in `requests.jsonl`. The job script also marks the start and end of every run in the audit log (a `ping` with a note).
- **Tie rule, made complete before any development run.** Ties left after "fewer rejected stops that would have succeeded" go to fewer rejected stops overall; any tie still left is reported. `analyze_stop_verifier.py --select` implements this.

### Development (fixed before any development run)

- **Episodes.** R2R-CE val-seen (extracted from the stored `R2R_VLNCE_v1-3` archive); 6 scenes drawn with seed 20261028 from the val-seen scenes, all their episodes, at most 150 (random subsample with the same seed if more). The scenes are downloaded with the official script; val-unseen is not used for development.
- **Tuned, with these candidates only:** N ∈ {4, 8, 16}; R ∈ {1, 2}; τ ∈ {0.90, 0.95} (V-J only); the unresolved-after-stage-2 policy ∈ {reject, accept}; prompt wording, each version logged.
- **Criterion.** Shared settings (N, R, policy, prompts) maximise the mean paired ΔSR of V-R and V-J against the development baseline; τ maximises V-J's. Ties go to fewer rejected stops that would have succeeded, then to fewer rejected stops overall (completed before any development run; see "Changes after the GPU smoke test"). The chosen values are fixed in this record before the first full run.

### Full evaluation

- All 1,839 val-unseen episodes on one H200 with three navigator processes (the M1 layout), the verifier service on the same GPU, paired episode by episode with M1.
- Determinism check: in every episode the actions before the first proposed stop must equal M1's.

### Endpoints and interpretation

- **Primary:** ΔSR(V-J − B) with the paired 95% bootstrap CI over episodes (2,000 resamples), the CI clustered by scene, and exact McNemar.
- **Secondary:** ΔSR(V-R − B); ΔSR(V-J − V-R); ΔSPL; never-stopped rate, SR among stoppers, forced-stop SR; proposed, accepted and rejected stops; rejected stops that would have failed and whose episode then succeeded (*corrected*); rejected stops that would have succeeded (*false rejections*) and their outcomes; judge calls, seconds per episode, peak GPU memory.
- **Improvement** is claimed only if the CI lower bound of ΔSR(V-J − B) is above 0 and McNemar p < 0.05; **retrieval helps** only if the CI lower bound of ΔSR(V-J − V-R) is above 0. Otherwise the result is reported as null, with the accounting above.
- Bound: on the baseline's own trajectories, a better choice of *when* to stop can add at most 7.61 points (failure analysis on the RTX 4090 run). A gate that rejects stops changes the trajectory afterwards, so it is not bounded by this, and it can also turn successes into failures.

### Settings chosen on the development grid (2026-10-29 02:03, before any full run)

`analyze_stop_verifier.py --select` over the 36 gated development runs against `sv_dev_none` (report `outputs/sv_dev_v6_selection_20261029T020314.json`):

- **Chosen:** N 16, R 1, unresolved → accept, τ 0.90, prompts `sv-prompts-v6` (hash `26b6174d…`). The full runs SV-R and SV-J use these settings. SV-R keeps τ 0.95 as in its development runs, because τ acts only on JEPA retrieval.
- **Why these.** All six settings with unresolved → accept have ΔSR 0 in every arm, because no stop was rejected. Every setting with unresolved → reject has a negative ΔSR (see "Results"). The criterion and both tie rules therefore leave the six accept settings tied (score 0, no false rejection, no rejection), and τ is tied as well. As implemented in `--select` before any development run, the script's order then takes N 16, R 1 and τ 0.90; five ties are reported. N, R and τ act only after a rejection, so on the development episodes these values make no difference.
- **What this means for the full runs (written before them).** With these settings the gate rejects a stop only when the judge answers "contradicted", which it never did on the development episodes. The full runs are therefore expected to leave most or all val-unseen trajectories as in M1, with ΔSR near 0. They still measure, on all 1,839 val-unseen stops, how often each evidence arm leaves a failing or a succeeding stop unresolved, and the cost.

## Reproducible setup

- Separate checkout `VLM-Navigation-verifier` and runtime root `vln-runtime-verifier` (StreamVLN patch with the gate), so the queued HPC-M0 to M4 runs are untouched; verifier environment, weights and code in a separate `verifier/` folder inside the user's directory.
- Verifier environment: Python 3.11, torch 2.5.1+cu121, torchvision 0.20.1, transformers 4.51.3, accelerate 1.6.0, einops 0.8.1, timm 1.0.15, numpy 1.26.4; the full `pip freeze` and the SHA256 of all weight files are recorded when the setup finishes.
- The gate parameters, the judge and encoder identities and the prompt hash enter the run fingerprint; runs with different gate settings are never resumed into each other.
- Installed (2026-10-28): Python 3.11.18, torch 2.5.1+cu121, torchvision 0.20.1+cu121, transformers 4.51.3, accelerate 1.6.0, tokenizers 0.21.4, einops 0.8.1, timm 1.0.15, numpy 1.26.4, pillow 12.3.0 (`verifier/pip-freeze.txt`). V-JEPA 2.1 checkpoint SHA256 `7ea9b7cb…` (4.8 GB on disk); Qwen2.5-VL-7B-Instruct, 5 safetensors shards (16 GB) whose hashes are listed in `SHA256SUMS` (SHA256 of that list `f7603169…`, recorded by the service in each run's fingerprint); V-JEPA code `facebookresearch/vjepa2@204698b`.
- Code: patch v6 of the evaluator (`integrations/streamvln/patches/streamvln.patch`; v5 moved to `previous/`), `stop_gate.py` and `verifier_protocol.py` on the evaluator side, `verifier_server.py`, `verifier_prompts.py`, `jepa_memory.py` and `qwen_judge.py` in the service, `slurm/verifier_eval.sbatch` and `scripts/submit_verifier_slurm.sh` for jobs. The verifier runtime root `vln-runtime-verifier` has its own StreamVLN checkout (patch v6); environment, weights, data, the Habitat config, model records and the existing manifests are symlinks to the main runtime root, so annotation, config, model and hardware identities match M1's.
- Data: the val-seen annotation was added to the shared data folder (`data/datasets/r2r/val_seen/`) and the 6 development scenes are downloaded with the official script into a staging folder, then moved into the shared scene folder. No existing file changes; the val-unseen runs hash only their own annotation and scenes.

## Run log

| Time (Asia/Dubai) | Step | Result / evidence |
| --- | --- | --- |
| 2026-10-28 07:03 | Protocol fixed (this record). Verifier setup started on the login node (no GPU): V-JEPA 2.1 ViT-L checkpoint (5.15 GB, URL from the repository's commented base URL; the hub module at this commit points at localhost), Python environment, Qwen2.5-VL-7B-Instruct at the pinned revision | `verifier/logs/setup.log` |
| 07:15 | Verifier setup finished (versions and hashes under "Reproducible setup"). A CPU forward of the V-JEPA encoder showed that its image path needs a time dimension of 1 (5-D input) and that bf16 weights clash with the RoPE attention's fp32 queries and keys; fixed as described under "Implementation details" | `verifier/SETUP_DONE` |
| 07:20–07:47 | Implementation: service, prompts, keyframe memory, gate and patch v6. While reading the evaluator, two structural needs were found and fixed before any run: the call alignment after a rejection and the handling of a STOP while masked (see "Implementation details"). Verifier runtime root created and bootstrapped with patch v6. Tests on the HPC: CPU replay harness 15/15 (v5 against v6, including four gate cases: gate off equals v5 at a stop; rejection takes the best move, masks STOP and realigns; a rejection before a session start keeps the memory sessions aligned; a STOP while masked moves forward without asking), `test_eval_support` 11/11, 181 unit tests in the evaluation environment (3 skipped), 17 verifier tests in the service environment | — |
| 07:49 | Development episodes drawn (121 episodes, 6 scenes; see "Implementation details"); dev-scene download started | `configs/manifests/sv_dev.json` in the verifier runtime root |
| 08:09 | The 6 development scenes downloaded (442 MB in 19 min, GLB and original navmesh each) and moved into the shared scene folder; the file preflight passes for the smoke (6 episodes) and development (121) manifests. GPU smoke test submitted: one job, three runs on the smoke manifest (gate off, `recent`, `jepa`, with the default settings N 8, R 2, τ 0.95, unresolved → reject), one-hour limit. Engineering check only: it tests loading, memory, latency, reply parsing and the determinism prefix, and its outcomes are not interpreted | job 1510733 |
| 09:59–10:06 | GPU smoke test passed (job 1510733, gpu-0911-02, 7 min 10 s, after 1 h 50 min in the queue). Service ready 51 s after the job started. Peak GPU memory 85.5 of 141 GB (service 19.8 GB; navigator processes 17–24 GB each). Mean latency: checklist 0.91 s, keyframe 0.09 s, verification 1.42 s with stage 1 only and 3.43 s with both stages. Replies parsed: 12 of 12 checklists, 34 of 34 verdicts (JSON inside code fences). Actions before the first proposed stop equal the gate-off run in 12 of 12 gate episodes. Each run of 6 episodes took 1:50 with the gate off, 2:06 with `recent` and 2:21 with `jepa`. No technical errors. Two problems found, both fixed before any development run (see "Changes after the GPU smoke test"): the checklists did not meet their definition, and audit thumbnails were overwritten between runs | `outputs/verifier_service_1510733` |
| 10:10–10:19 | Fixes: checklist prompt `sv-prompts-v2` (prompt hash `f6a8630e…`), numbered audit images, run marks in the audit log, `sv_checklists.py`. Tests: 187 locally (11 skipped), 187 in the HPC evaluation environment (3 skipped), 19 of 19 in the verifier environment. Checklist comparison on the 121 development instructions (v1 and v2, text only) submitted | job 1511459 |
| 10:20–10:22 | Checklist comparison v1 against v2 (job 1511459, gpu-0911-02, 2 min 35 s; 242 replies, all parsed): counts in "Changes after the GPU smoke test". v2 is not used | `outputs/sv_checklists_dev_1511459.jsonl` |
| 10:23–10:30 | `sv-prompts-v3` written (prompt hash `a6e0ae5d…`). Tests on the HPC: 19 of 19 in the verifier environment, 187 in the evaluation environment (3 skipped), `test_eval_support` 11 of 11, CPU replay harness 15 of 15; 187 locally (11 skipped). v3's checklist comparison submitted (job 1511463). The GPU queue estimated its start more than a day later, so the development grid was submitted at the same time, with v3. It runs as six jobs of six runs each (split by R; the gate-off development baseline is the first run of the first job; 37 runs in all; 5-hour limit per job). If the v3 checklists fail the comparison, the grid jobs are cancelled and any run they have finished is discarded | jobs in the next row |
| 10:30 | Development grid submitted at commit `74cd836`. Jobs: `recent` R1 with the gate-off baseline 1511470; `jepa` τ 0.95 R1 1511471; `jepa` τ 0.90 R1 1511472; `recent` R2 1511473; `jepa` τ 0.95 R2 1511474; `jepa` τ 0.90 R2 1511475. Run IDs `sv_dev_none` and `sv_dev_v3_<arm>_n<N>_r<R>_<policy>`. No code in the verifier checkout changes while these jobs are queued or running | jobs 1511470–1511475 |
| 14:38–14:46 | Systems B (HPC-M1, SR 56.39) and T (HPC-M4, SR 56.77) finished; their analyses are in the HPC record. The v3 checklist comparison and the six grid jobs still wait for GPUs: the partition is fully allocated, jobs of higher priority wait ahead, and Slurm estimates the start for 2026-10-29 21:05. To learn sooner whether v3 passes, the same comparison (`sv_checklists.py`, v3 only, same weights and manifest) runs on the CPU partition, bf16 on 48 cores. Greedy replies can differ between CPU and GPU kernels, so this is a preview: the acceptance check stays with the GPU lists (job 1511463, or the grid's audit log if a grid job starts first). If the preview clearly fails, the grid is cancelled before it starts | job 1512007 |
| 14:49–15:15 | The single CPU job (1512007) took 1–2 minutes per list on a shared node, too slow for its 2-hour limit. It was cancelled after 6 minutes and replaced by four jobs, each over a quarter of the development episodes (each list is an independent greedy call, so the split changes no reply). They took 3 to 26 minutes, depending on how busy their node was. Results in "Changes after the GPU smoke test" | jobs 1512017–1512020; `outputs/sv_checklists_dev_cpu_p*_15120*.jsonl` |
| 15:17 | v3 rejected (two criteria failed). The v3 GPU check 1511463 and the six grid jobs 1511470–1511475 were cancelled; none had started, so no development run exists | — |
| 15:20–15:23 | v4 written (prompt hash `b54b3b59…`). Tests: 19 of 19 in the verifier environment, 187 locally (11 skipped). Synced to the verifier checkout (`78e5663`). v2 and v4 lists submitted on the CPU partition: four jobs, each over a quarter of the episodes; v2 is regenerated for the CPU stand-in rule | jobs 1512163–1512166 |
| 15:53 | Three of the four jobs done; the fourth runs on a busy node. On the 104 episodes complete, v4 fails two criteria (see "Changes after the GPU smoke test"). v2's CPU lists equal the GPU lists of job 1511459 in 94 of 104 episodes (90.4%) | `outputs/sv_checklists_dev_cpu_v2v4_p*_151216*.jsonl` |
| 15:56–16:14 | v5 written (prompt hash `a7b57602…`), tests as for v4, synced (`8da5827`); v5 lists on the CPU partition in four jobs (3–12 minutes each). The last v4 job ended at 16:13. Final counts of v4 and v5 and the v2 agreement in "Changes after the GPU smoke test": v4 and v5 fail; CPU lists may stand in for GPU lists | jobs 1512224–1512227; `outputs/sv_checklists_dev_cpu_v5_p*_15122*.jsonl` |
| 16:16–16:27 | v6 written (prompt hash `26b6174d…`), tests as before, synced (`685052d`); v6 lists on the CPU partition in four jobs (3–8 minutes each). **v6 passes every criterion** (see "Changes after the GPU smoke test") and goes into the grid | jobs 1512259–1512262; `outputs/sv_checklists_dev_cpu_v6_p*_15122[5-6]*.jsonl` |
| 16:28–16:30 | Development grid submitted at commit `ea0c22a` (prompt `sv-prompts-v6`). Layout changed for the queue, not as an experimental factor: twelve jobs of three runs (N = 4, 8, 16), one job per evidence arm (`recent`, `jepa` τ 0.95, `jepa` τ 0.90), R and unresolved policy, each with a 2.5-hour limit so that it can start in gaps of the full GPU queue (about 1.5 hours expected per job from the smoke timings). The gate-off development baseline is the first run of the first job. Run IDs `sv_dev_none` and `sv_dev_v6_<arm>_n<N>_r<R>_<policy>`; 37 runs in all. M2 and M3 jobs moved to `nice 50`, behind these jobs (HPC record) | jobs 1512276–1512287 |
| 16:43–17:17 | The first grid job started at 16:43 on `gpu-0911-03`, 14 minutes after submission; the others wait. Service ready at 16:44 (`sv-prompts-v6`, hash `26b6174d…`). The gate-off baseline took 13 minutes (121 episodes, no technical error) and the first gated run 17 minutes, so a job of three or four runs needs about an hour. **GPU checklists against the CPU lists** (rule under "Changes after the GPU smoke test"; GPU lists from the audit log, all 121 episodes): 113 of 121 lists are identical (93.4%). On the GPU lists every criterion holds except one: by the same counting they have 6 generic conditions, one above the limit. The extra one is "The robot is on the left side." for "stop in the doorway on the left", where the CPU list kept "in a doorway on the left". By the rule fixed before any v4 list, the CPU lists decided the check, so v6 stays accepted and the grid continues; this difference is a limitation of the check | `outputs/verifier_service_1512276/audit/requests.jsonl` |
| 17:51 | First grid job done in 1 h 8 min (`sv_dev_none` and `recent` R 1 with unresolved → reject, N 4, 8, 16; 13–19 minutes per run). Engineering checks only, no outcome read: every run completed 121 of 121 episodes without a technical error, and in all three gated runs the actions before the first proposed stop equal the baseline's in every episode (`prefix_mismatches` 0). The other eleven jobs wait for GPUs | job 1512276 |
| 2026-10-29 00:04–02:03 | The other eleven grid jobs ran: seven started at 00:04–00:05 and four at 00:56–01:06, on `gpu-0911-01`, `gpu-0911-03`, `gpu-0912-02` and `gpu-0913-02`, 48 to 67 minutes each. Engineering checks per job, before any outcome was read: every run completed 121 of 121 episodes with exit 0 and no technical error, and in all 36 gated runs the actions before the first proposed stop equal the baseline's in every episode | jobs 1512277–1512287; `analysis_checks/engineering_<job>.json` |
| 02:03 | Selection by the rule fixed in advance (`analyze_stop_verifier.py --select`, 36 gated runs against `sv_dev_none`). Settings and reasons under "Settings chosen on the development grid", outcomes under "Results" | `outputs/sv_dev_v6_selection_20261029T020314.json` |
| 02:05–02:20 | Verdict audit of the grid's service logs: in 4,704 verification calls (7,426 stage replies, all parsed) the judge never answered "contradicted" for a listed condition or for arrival. The parser was checked against the replies: "contradicted" occurs in 24 replies, each time for a condition number beyond the checklist, which the parser ignores by design | `outputs/verifier_service_15122{76..87}/audit/requests.jsonl` |
| 02:08 | Records synced to the verifier checkout (`02a1fc4`; since `ea0c22a` only documents changed). Full runs submitted with the chosen settings: SV-R `sv_full_v6_recent` and SV-J `sv_full_v6_jepa`, one H200 each, M1 layout, 10-hour limit. The seven M2 and M3 jobs had taken the GPUs the grid freed (HPC record), so Slurm estimates the starts at 13:10 and 13:58. No code in the verifier checkout changes while these jobs are queued or running | jobs 1514022 (SV-R), 1514023 (SV-J) |
| 02:15 | The two ablations planned for the development episodes submitted as one job, each a change of V-J with the chosen settings (JEPA τ 0.90, N 16, R 1, unresolved → accept): V-0 (`current_only`: current view only, no second stage) and V-J without the checklist (`arrival_only`: one "has the robot arrived?" question). Run IDs `sv_abl_v6_jepa_t90_current_only_n16_r1_accept` and `sv_abl_v6_jepa_t90_arrival_only_n16_r1_accept`; both are paired with `sv_dev_none` | job 1514024 |
| 02:40–02:46 | The full runs started about ten hours before Slurm's estimate: SV-R at 02:40 on `gpu-0911-01`, SV-J at 02:46 on `gpu-0911-03`. At 03:52 they had completed 434 and 377 of the 1,839 episodes (progress only, no outcome read) | jobs 1514022, 1514023 |
| 03:12–03:43 | The ablation job ran on `gpu-0911-02` in 31 minutes. Engineering checks before any outcome was read: both runs completed 121 of 121 episodes with exit 0 and no technical error, and in every episode the actions before the first proposed stop equal the baseline's | job 1514024; `analysis_checks/engineering_1514024.json` |
| 03:50 | Verdict audit of the ablation's service log, split by variant. `current_only`: 121 stage-1 replies, all parsed, no "contradicted". `arrival_only`: 121 stage-1 and 85 stage-2 replies, all parsed; "contradicted" for arrival 9 times, all at stage 1. Outcomes under "Ablations on the development episodes" | `outputs/verifier_service_1514024/audit/requests.jsonl` |
| 07:23–08:03 | Full runs ended: SV-R at 07:23 on `gpu-0911-01` after 4 h 43 min, SV-J at 08:03 on `gpu-0911-03` after 5 h 17 min, both `COMPLETED` with exit 0 | jobs 1514022, 1514023 |
| 10:35–10:50 | Engineering checks before any outcome was read: both runs completed 1,839 of 1,839 episodes with exit 0 and no technical error, their identities are comparable with M1's, and in every episode the actions before the first proposed stop equal M1's (`prefix_mismatches` 0). Then the analysis against M1 and the paired V-J − V-R comparison (same bootstrap seed); outcomes under "Full runs" | `analysis_checks/engineering_full_v6.json` |

## Results

### Development grid (SV-dev: 121 val-seen episodes, 2026-10-29)

Gate-off development baseline `sv_dev_none`: SR 75.21% (91 of 121), SPL 0.684. ΔSR in points against it, paired by episode, with the 95% bootstrap CI over episodes:

| Unresolved policy | R | N | recent | JEPA τ 0.95 | JEPA τ 0.90 |
| --- | --- | --- | --- | --- | --- |
| accept | 1 or 2 | 4, 8 or 16 | 0.00 (no stop rejected) | 0.00 (no stop rejected) | 0.00 (no stop rejected) |
| reject | 1 | 4 | −4.96 [−9.11, −0.83] | −4.13 [−9.09, 0.00] | −5.79 [−10.74, −1.65] |
| reject | 1 | 8 | −4.96 [−9.11, −0.83] | −4.13 [−9.09, 0.00] | −5.79 [−10.74, −1.65] |
| reject | 1 | 16 | −9.09 [−15.70, −3.31] | −6.61 [−12.40, −1.65] | −8.26 [−14.05, −2.48] |
| reject | 2 | 4 | −9.09 [−15.70, −3.31] | −7.44 [−13.22, −2.48] | −9.09 [−14.88, −3.31] |
| reject | 2 | 8 | −9.09 [−14.90, −3.31] | −6.61 [−13.22, −0.83] | −8.26 [−14.88, −2.48] |
| reject | 2 | 16 | −9.92 [−16.53, −3.31] | −8.26 [−14.88, −1.65] | −10.74 [−17.36, −4.13] |

**Why the gate never helped.** The judge never answered "contradicted" for a listed condition or for arrival (run log, 02:05–02:20), so every rejection came from the unresolved policy. The first proposed stop is the same in every run of an arm, because the gate acts only from there. The judge left it unresolved in:

| Evidence | Unresolved first stops | Of the 30 failing stops (≥ 3 m) | Of the 91 succeeding stops |
| --- | --- | --- | --- |
| recent | 41 | 13 (43%) | 28 (31%) |
| JEPA τ 0.95 | 36 | 14 (47%) | 22 (24%) |
| JEPA τ 0.90 | 41 | 14 (47%) | 27 (30%) |

Stage 1 (current view only) left 67 of the 121 first stops unresolved in every arm. The two evidence views then led to acceptance for 26 of them with recent evidence, 31 with JEPA τ 0.95 and 26 with JEPA τ 0.90. Rejecting the unresolved stops seldom helped. With R 1, 1 or 2 of the 13–14 rejected failing stops ended in success (corrected episodes), while 6–13 episodes that succeeded in the baseline failed. With R 1 the longer mask lost more: 10–13 episodes with N 16 against 6–8 with N 4 or 8. With R 2, 2–4 episodes were corrected and 11–16 lost.

**Cost.** With unresolved → accept an episode took 22.2 s (recent) or 24.4–24.6 s (JEPA) instead of 16.7 s, with three navigator processes sharing one service. The verification calls took 2.0–2.3 s per episode; the rest of the difference was not broken down. Checklists had 1.21 conditions on average.

**Reading (development episodes only).** As specified, the gate cannot raise SR here. Under "accept" it never acts. Under "reject" it removes more successes than it recovers, for two reasons. An unresolved verdict is a weak sign of failure: it flags 43–47% of the failing stops but also 24–31% of the succeeding ones, and only a quarter of all stops fail. And a rejected stop seldom turns into a success. JEPA evidence with τ 0.95 left fewer succeeding stops unresolved than recent evidence (22 instead of 28) and flagged one more failing stop. These are few episodes, and the development set is not powered for that comparison.

### Ablations on the development episodes (2026-10-29)

Each run changes one thing in V-J with the chosen settings (JEPA τ 0.90, N 16, R 1, unresolved → accept) and is paired with `sv_dev_none` (report `analysis_checks/engineering_1514024.json`). The first row is the grid run with these settings:

| Run | ΔSR, points [CI over episodes] | Rejected stops (of them < 3 m from the goal) | Episodes gained / lost | Unresolved stops accepted by the policy | Seconds per episode (verification calls) |
| --- | --- | --- | --- | --- | --- |
| V-J, chosen settings (`sv_dev_v6_jepa_t90_n16_r1_accept`) | 0.00 | 0 | 0 / 0 | 41 | 24.4 (2.2) |
| V-0, current view only (`current_only`) | 0.00 | 0 | 0 / 0 | 67 | 22.5 (1.1) |
| V-J without the checklist (`arrival_only`) | −2.48 [−5.79, 0.00] | 9 (7) | 0 / 3 | 70 | 20.6 (0.6) |

**V-0.** Stage 1 accepted 54 of the 121 first stops and left 67 unresolved, as in every grid arm. The policy accepted these, so every trajectory equals the baseline's. Under "accept" the second stage of V-J only changes how many stops end unresolved (41 instead of 67), not the outcome.

**V-J without the checklist.** Asked only whether the robot has arrived, the judge does answer "contradicted": for 9 of the 121 first stops, always at stage 1 and always as the bare reply `{"arrival": "contradicted"}`. Otherwise stage 1 accepted 27 stops and left 85 unresolved. With the two evidence views stage 2 accepted 15 of these, and the policy accepted the other 70. The rejections did not point at failures: 7 of the 9 rejected stops were 0.11–1.62 m from the goal, and the other two 3.01 and 3.65 m. With R 1 the next stop was accepted by the cap. Of the 7 episodes rejected near the goal, 4 still succeeded and 3 failed, their next stops 3.06–4.55 m from the goal; the 2 others failed as in the baseline. McNemar p = 0.25; ΔSPL −0.030 [−0.059, −0.007]. The CI over scene clusters, [−4.72, −0.74], rests on only 6 scenes.

**Reading (development episodes only).** That the checklist judge never answers "contradicted" depends on the prompt: without the checklist the same judge sometimes does. Those answers are no sign of failure here, though: 2 of the 9 rejected stops would have failed, against 30 of all 121 first stops. The timings come from different jobs and nodes and include parts that were not broken down (sending keyframes to the service, the V-JEPA embedding of every keyframe in JEPA mode, the checklist call).

### Full runs (SV-R and SV-J: 1,839 val-unseen episodes, 2026-10-29)

Paired with M1 (`hpc_m1_uniform_full`: SR 56.39%, SPL 0.501), with 95% bootstrap CIs over episodes and over scene clusters (report `analysis_checks/engineering_full_v6.json`):

| Endpoint | SV-R (recent) | SV-J (JEPA τ 0.90) |
| --- | --- | --- |
| SR | 56.44% | 56.33% |
| ΔSR, points: episodes; scene clusters | +0.05 [0.00, +0.16]; [0.00, +0.16] | −0.05 [−0.22, +0.11]; [−0.25, +0.12] |
| Exact McNemar p (episodes gained / lost) | 1.0 (1 / 0) | 1.0 (1 / 2) |
| ΔSPL | +0.0003 [−0.0005, +0.0015] | −0.0007 [−0.0024, +0.0010] |
| Rejected stops (of them < 3 m from the goal) | 7 (3) | 9 (5) |
| Corrected episodes; false rejections that still succeeded | 1; 3 of 3 | 1; 3 of 5 |
| Seconds per episode (M1: 20.5) | 27.1 | 30.4 |
| Seconds of verification calls per episode | 2.05 | 2.08 |

The primary endpoint, ΔSR(V-J − B), is −0.05 points [−0.22, +0.11] with McNemar p = 1.0: **no improvement**. ΔSR(V-J − V-R) is −0.11 points [−0.27, 0.00] (scene clusters [−0.28, 0.00]), with 0 episodes gained and 2 lost (p = 0.5): **retrieval does not help**. Both outcomes were predicted before the runs (see "Settings chosen on the development grid").

Verdicts on the 1,751 first proposed stops (88 episodes never stopped):

| Evidence | Unresolved first stops | Of the 714 failing stops (≥ 3 m) | Of the 1,037 succeeding stops | Failing among the unresolved |
| --- | --- | --- | --- | --- |
| recent | 739 | 397 (55.6%) | 342 (33.0%) | 53.7% |
| JEPA τ 0.90 | 731 | 383 (53.6%) | 348 (33.6%) | 52.4% |

In both arms 1,152 of the 1,751 first stops went on to stage 2. The judge answered "contradicted" at 7 (SV-R) and 9 (SV-J) first stops, 3 and 5 of them within 3 m of the goal.

**Reading.** On val-unseen an unresolved verdict carries more information than on the development episodes (53–54% of the flagged stops fail, against 41% of all stops), but far less than rejecting them would need. As specified, the gate can only accept a stop or send the agent onward. Neither helps the largest group of stop failures: in 134 of M1's val-unseen episodes the agent passed through the goal circle and stopped outside it, and going onward takes it further away.

## Evidence, conclusions and limitations

- **Conclusion (endpoints fixed in advance).** The training-free stop verifier (frozen Qwen2.5-VL-7B judge, V-JEPA 2.1 keyframe memory, checklist prompts `sv-prompts-v6`) does not change SR on R2R-CE val-unseen: ΔSR −0.05 points [−0.22, +0.11] with JEPA-retrieved evidence and +0.05 [0.00, +0.16] with the two latest keyframes. JEPA retrieval does not beat the latest keyframes (−0.11 [−0.27, 0.00]). With the settings chosen on development, the gate acts only on "contradicted" verdicts. These were rare (7–9 of 1,751 stops) and unreliable (3–5 of them at stops that would have succeeded).
- **Why, from development and full runs.** (1) Absolute verdicts: with the checklist the judge almost never answers "contradicted"; without it, it does, but as often at succeeding stops as at failing ones (ablation). (2) "Unresolved" is a weak sign of failure on both splits. (3) A rejected stop seldom becomes a success, because the policy's continuation after a wrong stop seldom reaches the goal (development grid).
- **Limitations.** One judge (7B) and one prompt family were tried. The GPU checklists had one generic condition above the limit (run log, 16:43–17:17). Development used 121 val-seen episodes in 6 scenes. Timings come from shared nodes. val-unseen was used once, for the two full runs.
- **What this does not show.** It does not show that stop verification cannot help a frozen policy. It shows that this gate does not, because it can only accept a stop or send the agent onward. A follow-up that changes where the agent stops has its own record ([look-back stopping](2026-10-29_lookback_stopping.md)).
