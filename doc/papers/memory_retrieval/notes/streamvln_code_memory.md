# StreamVLN and peers: how visual memory is constructed, trained and ablated (code-level audit)

Scope note. All StreamVLN quotes below come from a local clone of `https://github.com/InternRobotics/StreamVLN` whose HEAD is exactly the team's pinned commit `e48f6ff7e9201d93aae003e8f64b04c00cec13bc` ("Merge pull request #62 from Sisyphus-hxy/patch-1"; the clone's full history is 16 commits from `bbbeb49 Initial commit`). Line numbers are from that commit. Peer code was read from shallow clones: JanusVLN `MIV-XJTU/JanusVLN` @ `8cfe3129f7af4ca276bd5e38f1fae7e5367a09ec` (2026-08-17), NaVILA `AnjieCheng/NaVILA` @ `76b98f233dd0fff05dfcd69435eec6740febff9d` (2025-08-19), Uni-NaVid `jzhzhang/Uni-NaVid` @ `79ef5ea3fea14c205342d1ab070563d84c7a966a` (2025-12-16). Papers were read through the arXiv HTML/PDF renderer (summaries by a fetch tool; numbers were requested verbatim). Fetch failures are listed in the Gaps of each section. The session's egress proxy blocks `raw.githubusercontent.com`, `github.com` (HTML/issues) and direct `arxiv.org` downloads; only git clones and the WebFetch renderer worked, and the renderer rate-limited several arXiv pages.

---

## KQ1. How training samples are built in StreamVLN (window, memory frames, time_ids, step counter)

### Takeaway
At the pinned commit, every training sample is a 32-action window starting at a multiple of 32 (`n*num_frames`); if and only if the window starts after step 0, the sample gets exactly `num_history`=8 memory frames sampled with stride `start//8` from frames `[0, start)` **and** the text "These are your historical observations: <memory>." There is no random memory dropout, no explicit step counter in the prompt, and `time_ids` is used by the model only to test `time_ids[0] == 0`. A "non-initial window without memory" therefore never occurs in training; "no memory" is perfectly confounded with "window starts at step 0".

### Cited Findings
- Window enumeration: `streamvln/dataset/vln_action_dataset.py` lines 657-661 (commit e48f6ff):
  ```python
  num_rounds = (actions_len - valid_idx) // self.num_frames
  for n in range(num_rounds + 1):
      if n * self.num_frames == actions_len - valid_idx:
          continue
      self.data_list.append((ep_id, ins_id, n * self.num_frames, valid_idx))
  ```
  so one sample per 32-action window, windows start only at 0, 32, 64, ... — [StreamVLN repo, vln_action_dataset.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py)
- Actions and time ids per sample, lines 743-750: `actions = data['actions'][1+valid_idx:] + [0]` (the first annotated action is dropped and a STOP (`0`) is appended at the end of every trajectory), `time_ids = np.arange(start_idx, min(start_idx + self.num_frames, actions_len))`, `sample_step_ids = np.arange(start_idx, end_idx, interval)` with `interval = num_future_steps` (=4), i.e. one current-observation frame per 4-action chunk — [same file](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py)
- Memory frames, lines 753-757:
  ```python
  if time_ids[0] != 0:
      history_step_ids = np.arange(0+valid_idx, time_ids[0]+valid_idx, max(time_ids[0] // self.num_history, 1))
      history_frames = [os.path.join(video_path, 'rgb', video_frames[i]) for i in history_step_ids]
  else:
      history_frames = []
  ```
  With `start = 32n` and `num_history = 8` the stride is `4n`, giving exactly 8 frames at indices `0, 4n, 8n, ..., 28n` (always includes frame 0, never the frame immediately before the window) — [same file](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py)
- Memory sentence, lines 772-773: `if start_idx != 0: sources[0]["value"] += f' These are your historical observations: {DEFAULT_MEMORY_TOKEN}.'` (note the colon; see KQ2 for the eval string) — [same file](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py)
- Image order: history frames first, then the per-chunk current frames (`for image_file in history_frames + sample_frames`, line 760). This order was a bug fix: commit `9a19ed7` (2025-08-09, "Fix a bug in vln_action_dataset.py") changed `sample_frames + history_frames` to `history_frames + sample_frames` — [git history of the file, commit 9a19ed7](https://github.com/InternRobotics/StreamVLN/commit/9a19ed7b57a4a8da8b35992d548c379e5b7d7e65)
- Base prompt (line 691): "You are an autonomous navigation assistant. Your task is to <instruction>. Devise an action sequence to follow the instruction using the four actions: TURN LEFT (←) or TURN RIGHT (→) by 15 degrees, MOVE FORWARD (↑) by 25 centimeters, or STOP." Per-turn user text is `random.choice(self.conjunctions) + "<image>"` (lines 713-731, conjunctions such as "you can see ", "in front of you is "); answers are action strings from `{'0':'STOP','1':'↑','2':'←','3':'→'}` (lines 663-668). No step index, elapsed-step count or progress statement is ever written into the text — [same file](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py)
- `time_ids` consumption: `streamvln/model/stream_video_vln.py` lines 111-130 (`encode_rgbd`):
  ```python
  if time_ids[b] is not None: start_idx = time_ids[b][0]
  else: start_idx = 0
  if start_idx == 0:
      memory_features.append(None); image_features_.append(image_features[b]); continue
  else:
      history_idx = self.model.num_history
      image_features_.append(image_features[b, history_idx:])
  his_image_feature = image_features[b, :history_idx]...; mm_projector; get_2dPool(..., 2)  # [N, 196, 1152]
  ```
  `time_ids` is not used anywhere else (not as position ids, not as text); `depths`, `poses`, `intrinsics` are accepted but unused in this file (no voxel pruning in the released model) — [stream_video_vln.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/model/stream_video_vln.py)
- Token splice: lines 182-230 of the same file place image features at `IMAGE_TOKEN_INDEX` (-200) and the concatenated 8x196 memory features at `MEMORY_TOKEN_INDEX` (-300); `prepare_inputs_labels_for_multimodal` recomputes `position_ids = arange(cur_len)` per sample (lines 253-274), so positions restart at 0 for every window/session — [stream_video_vln.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/model/stream_video_vln.py)
- Defaults and launch flags: `streamvln/args.py` lines 89-95: `num_future_steps=1`, `num_frames=32`, `num_history=None`, `data_augmentation=False`, `remove_init_turns=False`; both training scripts set `--num_history 8 --num_future_steps 4 --num_frames 32 --data_augmentation True`; run names `StreamVLN_Video_qwen_1_5_1epoch_196token_8history_32frame[_stage_two]`; base `lmms-lab/LLaVA-Video-7B-Qwen2`, SigLIP so400m-384 — [scripts/streamvln_train_slurm.sh](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/scripts/streamvln_train_slurm.sh), [scripts/streamvln_stage_two_train_slurm.sh](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/scripts/streamvln_stage_two_train_slurm.sh)
- Augmentation is photometric only (`ColorJitter`, `RandomPosterize`, `RandomAdjustSharpness`, `RandomAutocontrast`, `streamvln/streamvln_train.py` lines 1803-1813) and is applied identically to memory and current frames; there is no frame dropping, shuffling or masking of memory anywhere in the dataset or model — [streamvln_train.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_train.py)
- `grep -n -i "dropout\|random" streamvln/dataset/vln_action_dataset.py` only hits `random.choice` on conjunction wording (lines 707, 719); the only dropout flag in the repo is `lora_dropout` (args.py line 115), unused in the released full-finetune scripts — local grep of the clone at e48f6ff.
- Paper statement of the same design (v1 supplement): "we uniformly sample a fixed number of frames (8) to store in memory" and "Each interaction session consists of 8 dialogue turns, resulting in a total of 32 actions" — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)

### Inferences
- Because windows start only at multiples of 32 and STOP is appended to every trajectory, STOP is supervised in a no-memory window only for trajectories shorter than 32 actions; for the typical R2R-CE trajectory (team's baseline median 60 steps) the STOP label sits in a memory-bearing window. The model has therefore learned "STOP tends to come in sessions that carry <memory>", which is consistent with the team's observed STOP collapse under `none` (inferred from lines 657-661 and 743).
- The implicit elapsed-time cue available to the model is only the visual spread of the 8 memory frames (stride grows with `start`), since the frame count is constant (8) and no step counter exists (inferred from lines 753-757).
- `remove_init_turns=True` would shift `valid_idx` but the released scripts never set it, so `valid_idx=0` for the pinned checkpoint (inferred from args defaults and scripts).

### Gaps
- Whether the authors ever trained a variant with memory dropped at random is not answerable from the code (no such code path) and is not reported in the paper.
- The DAgger-collected data (stage two) is produced by `streamvln/streamvln_dagger.py`, which appends the memory sentence whenever a new session starts at `step_id != 0` (line 265) and adds memory frames at the first model call of each 32-step window (`add_mem_or_not`, lines 283-296); the resulting trajectories are then re-windowed by the same `VLNActionDataset`, so DAgger data does not add history-free mid-trajectory windows either. I did not run the collector, so edge cases (e.g. first model call before step 32 after an expert-only start) are not verified.

---

## KQ2. Memory sentence/token insertion in training vs evaluation; any dropout

### Takeaway
Training and evaluation both add the `<memory>` token in the user turn that opens a session, both only when the session starts after step 0; the only differences are cosmetic (training string has a colon, eval string has none; eval uses an extra "Please devise an action sequence ..." replacement that is a no-op). There is no memory dropout in either path. The 2025-07-18 `num_history` bug made the model silently use all 9 frames as memory and the first history frame as the "current" image.

### Cited Findings
- Constants: `streamvln/utils/utils.py` lines 9-16: `IMAGE_TOKEN_INDEX = -200`, `DEFAULT_IMAGE_TOKEN = "<image>"`, `DEFAULT_VIDEO_TOKEN = "<video>"`, `MEMORY_TOKEN_INDEX = -300`, `DEFAULT_MEMORY_TOKEN = "<memory>"` — [utils.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/utils/utils.py)
- Training tokenization, `vln_action_dataset.py` `preprocess_qwen` lines 229-307: `<image>` and `<memory>` are added as special tokens to a deep-copied tokenizer (238-239); after `apply_chat_template`, ids equal to the `<memory>` id are replaced by `MEMORY_TOKEN_INDEX` (296-297); user/system turns are label-masked, assistant turns supervised (285-288) — [vln_action_dataset.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py)
- Evaluation prompt, `streamvln/streamvln_eval.py` lines 290-299: at the first generation of a session (`output_ids is None`) the base prompt is copied, `' Where should you go next to stay on track?'` is replaced (that substring is not in the prompt, so no change), and `if step_id != 0: sources[0]["value"] += f' These are your historical observations {DEFAULT_MEMORY_TOKEN}.'`; the `<video>\n` prefix is stripped; within-session turns send an empty human value that `preprocess_qwen` fills with `conjunction + "<image>."` (lines 424-428) — [streamvln_eval.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)
- Train/eval string mismatch: training uses "These are your historical observations: <memory>." (colon, dataset line 773); evaluation and DAgger use "These are your historical observations <memory>." (no colon, eval line 295, dagger line 265) — [both files at e48f6ff](https://github.com/InternRobotics/StreamVLN/tree/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln)
- Evaluation memory frames, eval lines 313-321:
  ```python
  if step_id != 0 and step_id % self.num_frames == 0:
      if self.num_history is None:
          history_ids = slice(0, time_ids[0], self.num_future_steps)
      else:
          history_ids = slice(0, time_ids[0], (time_ids[0] // self.num_history))
      images = rgb_list[history_ids] + images
  ```
  and session reset lines 346-350: `if step_id % self.num_frames == 0: self.model.reset_for_env(idx); output_ids = None; past_key_values = None; time_ids = []` — [streamvln_eval.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)
- Eval defaults (lines 497-500): `--num_future_steps 4`, `--num_frames 32`, `--num_history 8`; and line 531 `model.model.num_history = args.num_history` — [streamvln_eval.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)
- The 2025-07-18 fix is commit `8661872` ("Fix bug: num_history not set", author Meng Wei, 2025-07-18 19:53 +0800), a 2-line diff adding `model.model.num_history = args.num_history` before `model.requires_grad_(False)` — [commit 8661872](https://github.com/InternRobotics/StreamVLN/commit/8661872b4dd34cf54907ada6382a8e9ff08fb972)
- README news entry: "[2025-07-18] We've fixed a bug where num_history was not correctly passed to the model during evaluation, causing it to default to None. This had a significant impact on performance. Please make sure to pull the latest code for correct evaluation." — [README.md at e48f6ff, line 47](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md)
- Eval fallback when the LLM output has no parsable action: `if len(action_seq) == 0: action_seq = [0]` (STOP), lines 340-341 — [streamvln_eval.py](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)
- Episode limit and success: `config/vln_r2r.yaml` line 16 `max_episode_steps: 500`, `success_distance: 3.0`, measure type `Success` (Habitat's built-in) — [config/vln_r2r.yaml](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/config/vln_r2r.yaml)
- No README entry, code flag, or script in the repo implements a "no memory", "shuffled memory", "blank memory" or "all frames" evaluation; `num_history=None` is the only alternative path and it is the bug path (`history_ids = slice(0, start, 4)` would be all chunk frames, but the model then mis-splits features) — local grep of the clone.

### Inferences
- With `num_history=None` before the fix, `encode_rgbd` computed `image_features[b, None:]` and `image_features[b, :None]`, i.e. all 9 frames became both the memory tensor (9x196 tokens) and the per-turn image list, so the first "current" image was history frame 0. The README's "significant impact" is therefore the effect of (wrong current frame + 9-frame memory), not a clean memory ablation (inferred from stream_video_vln.py lines 124-128).
- Habitat's `Success` requires the STOP action to have been called (`task.is_stop_called`), so a 500-step limit hit is a failure even inside 3 m; the team's `limit_after_entering` category is consistent with that definition (inferred; Habitat source not re-read in this session).

### Gaps
- GitHub issues for `InternRobotics/StreamVLN` could not be read: `github.com` HTML is blocked for the session's curl, the WebFetch renderer required an interactive permission that was not granted, and `gh api` is refused because the repo is not attached. No issue numbers/dates about no-memory behaviour, STOP failures or the "all frames" ablation can be cited. A web search surfaced the repo title "[ICRA 2026] Official implementation ..." but no issue content — [search listing](https://github.com/InternRobotics/StreamVLN).

---

## KQ3. Paper ablations (arXiv 2507.05240 v1/v2): memory size, window, pruning, STOP

### Takeaway
The v1 paper's Table 4 varies memory 2/4/8/all x window 8/4/2 (stage-1 model, baseline SR 45.5) and never includes a no-memory row; "all" frames as memory is worse than 8 (SR 40.0 vs 45.5). Neither version reports STOP timing, episode length or OS under ablations; v2 adds voxel-pruning variants ("Prune-Mem", "Prune-All") on the v1-3 checkpoint.

### Cited Findings
- v1 Table 4 (VLN-CE R2R val-unseen, first-stage training; columns Memory | Window | NE | OS | SR | SPL): `2*196 | 8 | 6.96 | 48.2 | 37.3 | 34.2`; `4*196 | 8 | 6.62 | 49.1 | 38.9 | 35.4`; `8*196 | 8 | 6.05 | 53.8 | 45.5 | 41.6`; `all | 8 | 6.76 | 49.5 | 40.0 | 36.4`; `8*196 | 4 | 6.31 | 51.1 | 41.4 | 37.5`; `8*196 | 2 | 6.16 | 52.8 | 43.7 | 40.3`. "Window" counts dialogue turns (8 turns = 32 actions) — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- v1 text: "increasing the memory size from 2*196 to 8*196 while keeping the window size fixed at 8 significantly improves ..." (SR 37.3 -> 45.5); "Notably, using the entire visual context (all) as memory doesn't yield the best results" (attributed to bias from an overly long, varied token sequence); "A smaller window size leads to more frequent shifts, resulting in a significantly larger number of training samples" (~450K at window 8, ~815K at 4, ~1.5M at 2); "We find that retaining 8 continuous dialogue turns achieves the best balance" — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- v1 Table 3 (data): R2R+RxR only 6.05/53.8/45.5/41.6; +DAgger +VideoQA 5.47/57.8/50.8/45.7; +MMC4 5.43/62.5/52.8/47.2; +ScaleVLN 5.10/64.0/55.7/50.9; "DAgger data plays a crucial role (+5.5 SR / +3.8 SPL)" — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- v1 Table 5 (voxel pruning, ~20% tokens): without 5.10/64.0/55.7/50.9 (R2R), with 4.98/64.2/56.9/51.9 (R2R) and RxR 6.16/52.9/46.0/61.9; "Despite the reduction in input tokens, voxel pruning consistently improves navigation performance" — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- v1 supplement Table A1 (action token design): "forward/left/right/stop" 4 tokens 0.27 s 6.25/52.2/44.4/41.0; "move forward 25cm/turn left" 23 tokens 1.00 s 5.74/55.4/47.2/42.9; "↑←→stop" 4 tokens 0.27 s 6.05/53.8/45.5/41.6 — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- v1 renderer explicitly reported: no "w/o memory"/"no memory"/"0 frames" row exists; the ablation prose contains no sentence about STOP, stopping, episode length or oracle success — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- v2 (arXiv stamp 2507.05240v2) Table I rows on the v1-3 checkpoint: StreamVLN 4.90/63.6/56.4/50.2 (R2R) and 5.65/54.4/45.4/63.7 (RxR NE/SR/SPL/nDTW); "StreamVLN-Prune-Mem" 4.73/65.5/57.4/51.1 and 5.72/53.9/45.1/63.3; "StreamVLN-Prune-All" 4.82/65.7/56.0/48.5 and 5.86/53.3/44.0/63.5; text: "Pruning is applied only on 8 memory frames, reducing memory tokens by 28% on R2R and 22% on RxR without noticeably affecting performance" and "Pruning is applied to both memory tokens and the KV cache of streaming frame tokens, reducing visual tokens by 32% on R2R and 30% on RxR, with only a slight decrease in performance"; v2 also says "the current memory still contains redundant tokens for some tasks" — [arXiv 2507.05240v2 HTML](https://arxiv.org/html/2507.05240v2)
- v2 training cost: "Each training step processes 128 video clips", "around 1500 A100 GPU hours", LR 2e-5 LLM / 5e-6 vision — [arXiv 2507.05240v2 HTML](https://arxiv.org/html/2507.05240v2)
- README 2025-09-28 entry gives the checkpoint the team uses: `StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`, "R2R (NE:4.90, OS:63.6, SR:56.4, SPL:50.2)" — matches the team's 56.28 within run noise — [README.md at e48f6ff, line 39](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md)

### Inferences
- The "all" row is the closest published control to a memory-content manipulation: more (true) content made SR worse by 5.5 points, so SR is not monotone in memory information even with the format fixed (inferred from Table 4).
- The ablation numbers are from stage-1 models (SR 45.5 baseline) and are not directly comparable to the team's v1-3 checkpoint (SR 56.3) (inferred from Table 3 row 1 = Table 4 row 3).

### Gaps
- The v2 HTML renderer did not surface a memory-size/window table; whether v2 dropped or kept Table 4 is unverified (the renderer only returned the pruning rows and ScanQA table from v2).
- The v1 submission date was not shown on the abstract page; the README says "Release the arXiv paper (Jul. 8, 2025)".

---

## KQ4. Peers: memory construction, implemented controls, STOP effects, history-free windows

### Takeaway
Among the peers, only NaVILA's released code keeps the history slot format constant from step 0 (black-frame padding in both training and eval); JanusVLN and Uni-NaVid code feed history from step 0 at every step so "no history" again coincides with episode start; Efficient-VLN reports a train/test sampling-mismatch ablation; Uni-NaVid and JanusVLN report retrained "no memory" rows (SR 48.7->9.61 and 52.8->24.8). No peer reports STOP timing or limit-hit rates under memory removal.

### Cited Findings

**JanusVLN (arXiv 2509.22548v2, 25 Feb 2026; code public at MIV-XJTU/JanusVLN)**
- Paper: dual implicit memory = KV caches of a VGGT spatial encoder and the Qwen2.5-VL semantic encoder; "the initial and sliding window size to 8 and 48 frames"; sliding window is a FIFO of the most recent n frames, initial frames kept as "Attention Sinks" — [arXiv 2509.22548 HTML](https://arxiv.org/html/2509.22548)
- Paper Table 3 (R2R-CE, no extra data): JanusVLN 5.17/58.0/52.8/49.2; w/o Spatial Implicit Memory 6.58/54.3/47.0/40.9; w/o Semantic Implicit Memory 6.75/53.1/45.5/40.0; w/o Dual Implicit Memory 7.85/36.9/24.8/16.8 — [arXiv 2509.22548 HTML](https://arxiv.org/html/2509.22548)
- Code, training data: `create_data/create_data.py` lines 12, 29-33: `max_history_images = 8`; per step `i`, `idxs = list(range(i+1))` if `i <= 8` else `np.linspace(0, i, 9, dtype=int)`; prompt "This is your historical observation:{his_img_tags}\n This is your current observation:<image>\n Your task is to {instruction} ..." where `his_img_tags = "<image>" * (len(sampled_imgs) - 1)` (so at `i=0` the sentence stays but with zero history images); label is `'STOP'` at the last frame — [JanusVLN create_data.py @ 8cfe312](https://github.com/MIV-XJTU/JanusVLN/blob/main/create_data/create_data.py)
- Code, eval: `src/evaluation.py` lines 191-197: `history_len = len(rgb_list) - 1`; if `history_len <= num_history (8)` use all frames, else `indices = np.linspace(0, history_len, self.num_history + 1)`; the LLM is called fresh each step with these 9 images (`call_model`, lines 269-330, prompt "These images are your historical observations and your current observation. ..."); `--num_history` default 8, `--max_steps` default 400 and `if step_id >= self.args.max_steps: action = 0` (forced STOP at the limit) — [JanusVLN evaluation.py](https://github.com/MIV-XJTU/JanusVLN/blob/main/src/evaluation.py)
- Code, sink+FIFO: `src/qwen_vl/model/modeling_qwen2_5_vl.py` lines 1607-1650 `class StartRecentKVCache(start_size=4, recent_size=48, k_seq_dim=2 ...)` keeps `[0:start_size]` and `[seq_len-recent_size:seq_len]` along dim 2; instantiated at line 1676 as `StartRecentKVCache(start_size=8, recent_size=48, k_seq_dim=2, v_seq_dim=2)` and applied only to `self.past_key_values_vggt` in evaluation mode (lines 2006-2028); `past_key_values_vggt` is reset to `None` at each episode start (evaluation.py line 179) — [JanusVLN modeling_qwen2_5_vl.py](https://github.com/MIV-XJTU/JanusVLN/blob/main/src/qwen_vl/model/modeling_qwen2_5_vl.py)
- No flag or script in the JanusVLN clone implements shuffled/blank/random/truncated memory controls; the only memory knob is `--num_history` (grep of `src/` and `scripts/`) — local grep.

**NaVILA (arXiv 2412.04453v2, 17 Feb 2025; code public at AnjieCheng/NaVILA, training code released)**
- Paper: "we first extract the most recent frame t as the current observation", "uniformly sample frames from the preceding t-1 frames, ensuring the first frame is always included"; text cues "a video of historical observations:" and "current observation:"; stop-action rebalancing is mentioned for "underrepresentation of the stop action"; Fig. 3 "tested configurations with 8 to 64 frames" — [arXiv 2412.04453 HTML](https://arxiv.org/html/2412.04453)
- Code, shared sampler `llava/mm_utils.py` lines 31-49 `vlnce_frame_sampling(frames, num_frames=8)`: if fewer than 8 frames, `frames.insert(0, Image.new("RGB", (448, 448), (0, 0, 0)))` until 8 (black frames prepended); then `np.linspace(0, len-1, num=num_frames-1, endpoint=False)` + latest frame — [NaVILA mm_utils.py @ 76b98f2](https://github.com/AnjieCheng/NaVILA/blob/main/llava/mm_utils.py)
- Code, training dataset `llava/data/dataset.py` `LazyVLNCEDataset` (line 2156 ff.): `_load_video` calls `vlnce_frame_sampling(video_paths, num_video_frames)`; prompt built as `"Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations {image_tokens}, and current observation <image>\n. Your assigned task is: ..."` with `image_tokens = "<image>\n" * (num_frames_loaded - 1)`; on load failure the sample becomes 8 black frames — [NaVILA dataset.py](https://github.com/AnjieCheng/NaVILA/blob/main/llava/data/dataset.py)
- Code, eval `evaluation/vlnce_baselines/navila_trainer.py` lines 38-51 `sample_and_pad_images` (same black-frame padding, 512x512) and lines 166-180 (same prompt, `num_video_frames = model.config.num_video_frames`); the eval therefore always presents 7 history slots + current, with black frames at episode start — [NaVILA navila_trainer.py](https://github.com/AnjieCheng/NaVILA/blob/main/evaluation/vlnce_baselines/navila_trainer.py)
- No ablation flag for no-history/shuffled/random history exists in the eval trainer (grep); the only knob is `num_video_frames` — local grep.
- Paper appendix A3, Table IX (R2R-CE val-unseen, models trained without human touring videos; NE/OSR/SR/SPL): NaVid 5.47/49.0/37.0/35.0; NaVILA 8 frames 5.37/57.6/49.7/45.5; 16 frames 5.63/55.8/48.6/44.4; 32 frames 5.74/55.9/49.5/44.1; 64 frames 5.63/60.5/50.1/45.4; prose: "8 frames are sufficient to cover most instruction horizons, with limited performance gains from increasing the memory size" and "For real-world experiments, we use an 8-frame memory size due to latency constraints"; no row removes history; training samples are "a (t+1)-frame video and the corresponding oracle action at time step t" with consecutive actions merged (max three); stop action is "underrepresented" and "we apply a rebalancing technique for a more even distribution"; no episode-length or stop-timing analysis — [arXiv 2412.04453v2 PDF](https://arxiv.org/pdf/2412.04453v2)

**Uni-NaVid (arXiv 2412.06224v2, 06 Feb 2025; code public at jzhzhang/Uni-NaVid, training + offline eval, 30 files)**
- Paper Table X (ablation, retrained variants; VLN SR / ObjNav SR / EQA ACC / Follow SR): Curr. only 9.61/44.3/32.5/56.3; Curr.+Short 39.7/67.8/44.1/59.7; Curr.+Short+Long (full) 48.7/73.7/47.3/61.2; text: "the VLN task shows the most significant performance drop (-80.3% SR) when visual memory is removed", "For the Following task, the absence of memory results in only a minor performance decline (-8% SR)"; max 500 steps; "calls STOP once the first predicted action is a stop action" — [arXiv 2412.06224 PDF](https://arxiv.org/pdf/2412.06224)
- Paper memory design: current frame 64 tokens, short-term 4 tokens/frame with buffer B=64, long-term 1 token/frame merged when cosine > 0.95 — [arXiv 2412.06224 HTML](https://arxiv.org/html/2412.06224)
- Code: `offline_eval_uninavid.py` line 45 prompt "You have been given a video of historical observations and an image of the current observation <image> ... determine your next four actions"; `rgb_list` accumulates from `reset()` and `new_frames = len(rgb_list)` (lines 52-57); `uninavid/model/uninavid_arch.py` lines 125-151 implement the short->long merge with `CosineSimilarity` and a running mean (`weight`) — [Uni-NaVid repo @ 79ef5ea](https://github.com/jzhzhang/Uni-NaVid)
- Code: training samples are pre-extracted feature videos (`video_info['feats']`, train.py lines ~1040-1055) with the same prompt; no option for history-free mid-trajectory samples or memory controls was found (grep) — local grep.

**NaVid (arXiv 2402.15852v7, 30 Jun 2024; eval code public at jzhzhang/NaVid-VLN-CE, not cloned)**
- History frames get 4 instruction-agnostic tokens each, the current frame 64 ("we set the number of instruction-agnostic tokens to 64 for the current frame while 4 for each historical frame"); `<HIS>/</HIS>`, `<OBS>/</OBS>`, `<NAV>` special tokens; "we keep all the frames for navigation-action data, mostly smaller than 300 frames"; success requires STOP within 3 m; ~5.91% of episodes exceed 90 steps, ~74.3% in 35-75 steps; Table I NaVid R2R val-unseen TL 7.63 / NE 5.47 / OS 49.1 / SR 37.4 / SPL 35.9 — [arXiv 2402.15852 HTML](https://arxiv.org/html/2402.15852)
- Paper Table VII (R2R-CE val-unseen; TL/NE/OS/SR/SPL): No co-training 6.76/6.33/30.8/24.7/23.6; No instruction reasoning sample 9.46/6.51/46.7/31.1/29.1; No non-oracle navigation sample 8.73/5.82/46.4/34.2/32.0; No [NAV] 8.71/5.62/48.1/35.9/33.5; **No [HIS] and [OBS]** (history/current marker tokens removed, retrained) 8.45/5.56/46.2/35.7/33.4; Waypoints prediction 13.65/10.8/11.5/0.00/0.00; Full 7.63/5.47/49.1/37.4/35.9; prose "We observe that the removal of special tokens leads to a noticeable performance drop" — [arXiv 2402.15852v7 PDF](https://arxiv.org/pdf/2402.15852v7)
- Paper Table VIII (instruction-agnostic tokens per frame; TL/NE/OS/SR/SPL/time): 1 token 9.01/8.13/30.4/23.9/20.5/0.87 s; 4 tokens 7.63/5.47/49.1/37.4/35.9/1.22 s; 16 tokens 9.10/5.38/51.1/38.0/36.1/2.72 s — [arXiv 2402.15852v7 PDF](https://arxiv.org/pdf/2402.15852v7)
- Paper Table IV (past-trajectory representation; TL/NE/OS/SR/SPL): (A) Text-based 1.45/8.82/0.0/0.0/0.0; (B) Map-text 2.76/7.12/9.51/9.13/8.97; (C) Ego-view-text 5.05/8.85/35.5/23.5/20.8; Video-based (NaVid) 7.63/5.47/49.1/37.4/35.9 — the degraded-history variants have *shorter* trajectories (TL 1.45-5.05 m vs 7.63 m), i.e. they stop early rather than late; no row removes history outright and no shuffled/blank control exists; training observations are defined as O_t = {x_0, ..., x_t} (prefix from step 0) — [arXiv 2402.15852v7 PDF](https://arxiv.org/pdf/2402.15852v7)

**Efficient-VLN (arXiv 2512.10310v2, 2026-06-29; no code URL in the paper)**
- Qwen3-VL-8B; KV cache stored before RoPE, "assign contiguous position IDs to this combined sequence and apply the RoPE transformation on the fly"; no eviction ("still grows linearly"); N=16 history frames; two samplers: Uniform (default) and Sliding ("retains the most recent frames using a stride of 4") — [arXiv 2512.10310v2 HTML](https://arxiv.org/html/2512.10310v2)
- Table 4 (train / test sampler; R2R NE/OS/SR/SPL, RxR NE/SR/SPL): Sliding/Sliding 3.89/71.8/66.6/57.6, 3.94/71.3/56.8; Sliding/Uniform 4.07/70.4/63.8/55.6, 4.16/68.2/54.3; Uniform/Sliding 3.34/77.5/72.2/64.1, 3.24/74.1/59.3; Uniform/Uniform 3.29/78.2/73.2/65.0, 3.18/75.6/60.0 — [arXiv 2512.10310v2 HTML](https://arxiv.org/html/2512.10310v2)
- Table 3: KV reuse vs recompute 159 ms vs 898 ms with SR 73.2 vs 72.5 (R2R); Table 5: packed + causal mask 62.3 SR vs packed + action-isolating mask 73.2 SR; episode ends at STOP or 500 steps; no dedicated STOP analysis; packed sequences contain N=16 frames with only the last M=4 chunks supervised, start-at-step-0 not stated — [arXiv 2512.10310v2 HTML](https://arxiv.org/html/2512.10310v2)

**Dual-Anchoring (arXiv 2604.17473v4, 23 Jun 2026; code promised, not released)**
- "We adopt the architecture of StreamVLN [46] as our backbone"; the paper runs no diagnostic that removes/shuffles memory or measures STOP timing or limit hits; evidence is a length-binned analysis (Short 3.85-7.55 m, Medium 7.55-9.81 m, Long 9.81-21.04 m; SPL relative gain +12.6% short to +33.2% long) and a qualitative premature turn — [arXiv 2604.17473 HTML](https://arxiv.org/html/2604.17473)
- Table 3 (R2R-CE val-unseen; IPA | MLA | setting | NE | OSR | SR | SPL): - - Standard 6.49/46.9/40.8/37.4; IPA 6.27/51.9/45.4/41.1; MLA 6.01/53.6/47.7/43.3; both 5.73/55.8/49.5/44.9; All-data baseline 4.98/64.2/56.9/51.9; IPA 4.72/66.5/60.8/55.1; MLA 4.51/67.0/62.5/57.3; both 4.15/69.2/65.6/62.1 — [arXiv 2604.17473 HTML](https://arxiv.org/html/2604.17473)
- Progress labels: ground-truth action prefixed with a synthesized progress description sampled at stride n; landmark data retrieves the most recently passed landmark frame t* <= t; stage-2 DAgger ~240K samples — [arXiv 2604.17473 HTML](https://arxiv.org/html/2604.17473)

**DecoVLN (arXiv 2603.13133v1, 13 Mar 2026, CVPR 2026; no code URL on the abstract page)**
- Abstract: long-term memory framed as an optimization that selects frames from a historical candidate pool by a single score balancing "semantic relevance to the instruction, visual diversity among selected memories, and temporal coverage of the trajectory"; plus state-action-level corrective finetuning using geodesic deviation — [arXiv 2603.13133 abs](https://arxiv.org/abs/2603.13133)

**AwareVLN (arXiv 2605.22816v1, 21 May 2026, CVPR 2026; project page only, no GitHub)**
- Abstract: structural reasoning module for spatial and task-oriented self-awareness plus a data engine with "progress division"; no runtime memory mechanism described in the abstract — [arXiv 2605.22816 abs](https://arxiv.org/abs/2605.22816)

### Inferences
- For every peer whose code was read (JanusVLN, NaVILA, Uni-NaVid) the training sample at step t always contains frame 0 (linspace from 0, or the whole video), so none of them trains "mid-trajectory window without history" either; NaVILA is the only one where the *format* (8 image slots + fixed sentence) is identical at step 0 and later, because missing history is filled with black frames (inferred from the cited sampler code).
- JanusVLN's forced `action = 0` at `max_steps=400` means a never-stopping agent is scored at its final position, whereas StreamVLN's protocol lets it run to 500 and fail; the two protocols would score the team's `none` episodes very differently (inferred from the two eval scripts).
- The retrained no-memory rows (Uni-NaVid 48.7->9.61, JanusVLN 52.8->24.8) bracket the team's inference-time `none` drop (56.3->12.6), but because they retrain without memory they do not isolate the format effect (inferred).

### Gaps
- DecoVLN full text (HTML and PDF) and AwareVLN HTML were refused by the fetch proxy (HTTP 429 rate limit, "do not fetch again"); their ablation tables, memory sizes and any STOP analysis are unverified.
- NaVid-VLN-CE code was not cloned (eval-only repo per its README as recalled; not verified this session).
- NaVid Fig. 4 (success vs. step horizon) and NaVILA Fig. 3 numeric values are only in figures and were not extracted.
- Uni-NaVid supplementary ablations (buffer length B, pooling scales) were not in the rendered PDF text.
- Dual-Anchoring, DecoVLN, AwareVLN and Efficient-VLN have no released code found as of the fetch, so "what is in the code" cannot be answered for them.

---

## KQ5. Any paper or code measuring "format vs content" of memory for a video-LLM navigator

### Takeaway
No source read in this session replaces memory frames with noise, blank, shuffled, repeated-current or foreign frames at inference and reports SR for a video-LLM navigator; the closest published items are StreamVLN's "all frames" row (more true content, lower SR), Efficient-VLN's train/test sampler mismatch, NaVILA's built-in black-frame padding (a design choice, not an ablation), and the retrained no-memory variants of Uni-NaVid and JanusVLN.

### Cited Findings
- StreamVLN v1 Table 4 "all" memory: SR 40.0 vs 45.5 with 8 frames (format identical, content superset) — [arXiv 2507.05240v1 HTML](https://arxiv.org/html/2507.05240v1)
- Efficient-VLN Table 4: train Uniform / test Sliding SR 72.2 vs 73.2; train Sliding / test Uniform 63.8 vs 66.6 (content distribution shift with format fixed) — [arXiv 2512.10310v2 HTML](https://arxiv.org/html/2512.10310v2)
- NaVILA code pads absent history with black frames in training and eval (`llava/mm_utils.py` 31-49; `navila_trainer.py` 38-51) — [NaVILA repo](https://github.com/AnjieCheng/NaVILA)
- Uni-NaVid Table X "Curr." (no memory, retrained): VLN SR 9.61 vs 48.7 — [arXiv 2412.06224 PDF](https://arxiv.org/pdf/2412.06224)
- JanusVLN Table 3 "w/o Dual Implicit Memory": SR 24.8 vs 52.8, OS 36.9 vs 58.0 — [arXiv 2509.22548 HTML](https://arxiv.org/html/2509.22548)
- The StreamVLN, JanusVLN, NaVILA and Uni-NaVid clones contain no code path for shuffled, blank, random, repeated-current or truncated memory (greps for `shuffle|random|blank|black|Image.new|zeros_like` in the dataset/eval files; only NaVILA's padding and conjunction-wording randomness hit) — local greps at the cited commits.
- NaVid Table VII "No [HIS] and [OBS]" (retrained without the tokens that mark which frames are history vs current): SR 35.7 vs 37.4, OS 46.2 vs 49.1 — the only published navigator ablation that touches the *format marker* of memory rather than its content, and it is small (-1.7 SR) — [arXiv 2402.15852v7 PDF](https://arxiv.org/pdf/2402.15852v7)
- NaVid Table IV: text-only history gives TL 1.45 m and SR 0.0; map-text TL 2.76 m, SR 9.13; ego-view-text TL 5.05 m, SR 23.5; video 7.63 m, SR 37.4 — degraded history shortened trajectories (early stopping), the opposite direction from the team's `none` STOP collapse — [arXiv 2402.15852v7 PDF](https://arxiv.org/pdf/2402.15852v7)
- NaVILA Table IX: 8/16/32/64-frame memory gives SR 49.7/48.6/49.5/50.1 (flat), "limited performance gains from increasing the memory size" — [arXiv 2412.04453v2 PDF](https://arxiv.org/pdf/2412.04453v2)

### Inferences
- The team's `foreign` (same-scene other-route frames, format preserved) and the proposed `current`/`shuffle` controls have no published precedent among these navigators; the nearest analogue in spirit is the "all" row and the sampler-mismatch table, both of which show SR responding to content distribution rather than to the mere presence of memory (inferred).
- Across the literature, degrading history representation (NaVid Table IV) produced *short* trajectories, while the team's inference-time removal of the memory slot produced *500-step* trajectories; this asymmetry supports treating the team's result as a prompt-format/distribution effect at session boundaries rather than a generic "memory is needed to stop" effect, but it is a cross-paper comparison between retrained and non-retrained conditions (inferred).

### Gaps
- I found no paper or code, among the sources reachable, that reports SR for noise/blank/shuffled memory in a video-LLM navigator; the unread DecoVLN and AwareVLN full texts are the only candidates not checked.
