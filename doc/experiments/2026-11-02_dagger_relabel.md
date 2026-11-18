# Experiment: exploring rollouts with the expert's labels (DAgger with LoRA)

English | [简体中文](2026-11-02_dagger_relabel.zh-CN.md)

## Identity and status

- Author: fangming (execution and record: Claude)
- Date: from 2026-11-02 (Asia/Dubai)
- Experiment IDs: `DL5-D` (the rollouts), `DL5-T` (LoRA training on top of the continued navigator) and `DL5-N` (the resulting navigator alone on val-unseen); paired with `HPC-M1` of the [HPC record](2026-10-27_hpc_madar_streamvln.md), `DL3-N` of the [DL3 record](2026-11-02_dagger_continue.md) and `DL4-N` of the [DL4 record](2026-11-02_dagger_further.md), which is the control
- Category: `comparison` (method against the previous best navigator)
- Review status: draft
- Background: on 2026-11-02 the user set the goal of publication level, read as the state of the art on R2R-CE val-unseen, and chose to run two cheap experiments before any large training. This is the first. A survey of stronger navigators found that our DAgger rounds differ from Efficient-VLN's (arXiv 2512.10310v2), whose ablation credits its rollout schedule alone with +7.5 points (60.3 → 67.8, full training of a Qwen3-VL-8B model on R2R, RxR, DAgger and ScaleVLN data)
- Maintenance: protocol below written before any DL5 run or result. Each completed step adds one row to the run log. The Chinese and English versions are kept in sync.
- Status: complete. DL5-N is an improvement over DL3-N by the rule (+4.02 [+1.58, +6.47], p = 0.0014), and the best navigator of the project (64.98); the modules are not tested here

## Question and protocol fixed in advance

**Question.** Does a DAgger round in which the navigator keeps exploring, every visited state is labelled by the expert and nearly all rollouts are kept raise SR on R2R-CE val-unseen over the navigator it starts from (DL5-N against DL3-N), and more than the same round with upstream's collector (DL5-N against DL4-N)?

**Why.** Upstream's collector, used so far, differs in three ways from DAgger as the literature describes it:

| | Upstream's collector (DL, DL2, DL3, DL4) | This record, as Efficient-VLN describes |
| --- | --- | --- |
| Who drives | The navigator, until its deviations exceed a tolerance; then the expert until the next reference waypoint. The expert took over in about 96% of the episodes | The expert with probability 1 − α^(t/T) at each decision, so the navigator drives early and the expert more and more later |
| Labels | The executed actions, so the parts the navigator drove are labelled with its own moves, right or wrong | The expert's action at every visited state |
| Kept rollouts | Those that reach the goal with a clear detour, about 24% | Those that reach the goal, nearly all |

Efficient-VLN removes earlier actions from its model's input in training and in inference. StreamVLN's inference is a dialogue that shows the earlier actions, so here the dialogue keeps the executed actions, which match the images, and only the training targets change. This is possible because each of the four actions is exactly one token, for every sequence of up to four actions (checked with the tokenizer on 2026-11-02).

**Data.** As in the earlier records: the R2R-CE v1-3 train episodes of the 53 houses on the cluster, with no val-seen, val-unseen or test episode. Nothing in this design was chosen by looking at val-unseen.

### Fixed design

- **Rollouts (DL5-D).** As DL4-D (the merged DL3 model as the policy, all 10,365 train episodes, 24 parts in 8 jobs of three processes), with the collector of `integrations/streamvln/training/adaptive_dagger.py`: at each decision the expert acts with probability 1 − α^(t/T), where t is the number of steps so far and T the expert's action count of the episode, with α = 0.6 as in the paper; the tolerance for deviations is removed; a wrong STOP (3 m or more from the goal) still hands over to the expert until the next reference waypoint; every rollout that ends within 0.5 m of the goal is kept; the expert's action at every visited state is recorded. A test on a few train episodes measures the expert's share of the steps before the full run. If it is outside 20–45% (the paper reports about 30%), α is amended here before DL5-D runs.
- **Training (DL5-T).** As DL4-T: a new LoRA on top of the merged DL3 model with DL-T's settings. Data: DL5-D's kept rollouts and DL-E's expert trajectories, with the DAgger parts listed by the DL record's rule. For DL5-D's rollouts the training targets are the expert's actions, and the dialogue keeps the executed actions (`with_expert_targets` in `dl_common.py`); the expert trajectories are unchanged. The time budget is fixed from the number of steps once DL5-D is complete.
- **Merge and smoke test.** As in the earlier records.

### Tests

- **DL5-N: the navigator alone.** As DL4-N: the patch-v14 evaluator with every module off, M1's layout, each third in nine parts, with the episodes that a misalignment leaves undone run again; misaligned episodes count as failures. Third a first: if its ΔSR against DL3-N is below +2 points, the experiment stops there (amended on 2026-11-03 from −1 point, before any DL5 training or test; see the run log). **Primary endpoint: DL5-N against DL3-N over all 1,839 episodes; an improvement if the CI's lower bound is above 0 and p < 0.05.** Also reported: against DL4-N, the control for the collector, once it has run those episodes, and against M1. Endpoints as in the look-back record (95% bootstrap CI over episodes and over scene clusters, 2,000 resamples, seed 20261028; exact McNemar test).
- **No modules here.** If DL5-N improves, a separate record tests the modules with a probe fitted without any val-unseen house.
- **Expectation, stated in advance.** DL5-N against DL3-N: 0 to +4 points. The paper's +7.5 comes from full training on far more data; a LoRA on top of a navigator that already had three kinds of DAgger data may gain much less.
- **Caveats.** One training run. Another variant among several, so a positive result is one of several attempts and is reported as such.

### Cost, stated in advance

About 20 GPU-hours for DL5-D, 9 for DL5-T and 4 for the tests; about 60 GB of images.

## Reproducible setup

- Checkout `VLM-Navigation-dl5` (of the commit that adds this record) with its own data root `lora5`: links to the DL record's training episodes, expert trajectories and training environment, and to the merged DL3 model under the name the upstream training script needs; its own rollouts, adapter and merged model. The runtime root is the DL record's (`vln-runtime-lora`, a clean upstream clone at `e48f6ff`); the collector's changes are applied to upstream's source when it is loaded, and each checks that its anchor occurs exactly once.
- The val-unseen tests use the patch-v14 checkout and its runtime root with the merged DL5 model as the model directory.

## Run log

| Time (2026-11-02) | Step | Record |
| --- | --- | --- |
| 22:15–22:34 | Setup: checkout `VLM-Navigation-dl5` at `1848cb8` with data root `lora5`; the collector's nine changes apply to upstream's `e48f6ff` and the result compiles. Test of the collector on the 26 train episodes of part 1 of 400 (one process, 170 s): the expert drove 27.0% of the steps, inside the 20–45% fixed in advance, so α stays 0.6; all 26 rollouts kept; 48 steps per episode against 44 for the expert; 42 MB of images, so about 17 GB for all episodes. Check of the training side with the real dataset and tokenizer on these rollouts (52 samples): the dialogue is identical to upstream's, only the action targets change, and they equal the expert's actions; 23.3% of the targets differ from the executed action. DL5-D submitted at 22:33 with a 2-hour limit per job. The remaining steps run as a chain under `nohup` on the login node (`dl5_chain.sh`: DL5-D complete with re-submissions, the budget from the number of steps, DL5-T, gate, smoke test, third a and its rule against DL3-N, thirds b and c, and the tests) | jobs 1531042, 1531397–1531404 |
| 2026-11-03 00:48 | Amendment before any DL5 training or test: the third-a rule is now a go/no-go at +2 points against DL3-N, in place of a futility rule at −1. The user asked on 2026-11-03 not to spend experiment time without result value. DL5 is worth continuing only if it lifts the final system's gain on the released navigator beyond the 8.48 points that ReInsVLN reports, which needs about +3 points on DL3-N; the threshold is a point lower because third a is noisy (standard error about 1.9 points), so a true +3 passes about 70% of the time and a true 0 about 15%. Third a is also part of the full comparison, so passing this rule biases that comparison upward a little, and the result must say so. The chain still waited for DL5-D when it was restarted with this rule. DL4 was stopped at the same time, so DL4-N will not exist as a control | `lora5/tmp/dl5_chain.sh`, earlier version `dl5_chain_before_1103.sh` |
| 2026-11-03 10:46 | DL5-D complete in its first pass, with no re-submission: 10,365 of 10,365 train episodes, all kept, 677,088 steps, the expert driving 24.0% of the steps (27.0% in the test). Mix as computed: 10,365 expert trajectories (24,537 segments) and the 10,365 DL5-D rollouts listed once (26,652 segments), 51,189 training segments. DL5-T started at 10:46 on one H200 without queueing: 3,199 steps at about 8.7 s each, a 483-minute budget and a 523-minute limit; the gate, the smoke test and the nine jobs of third a wait behind it | jobs 1540875 (DL5-T), 1540876 (follow-up link), 1540877 (gate), 1540878 (smoke test), 1540879–1540887 (third a) |
| 18:16 | DL5-T complete: 3,199 of 3,199 steps in 448 minutes (about 7.5 GPU-hours, within the 483-minute budget). The training loss, averaged over 500 steps, fell from 0.121 (steps 1–500) to 0.084 (steps 3,001–3,199; DL3-T ended at 0.006): 23.3% of DL5's targets differ from the action the navigator took, which keeps the loss higher. The merge wrote 392 LoRA tensors; the gate found the merged model at 18:16 and cancelled the follow-up link | jobs 1540875, 1540876 (cancelled), 1540877 |
| 18:43 | Smoke test (24 val-seen episodes): all 24 completed, no invalid output, no technical error, so the tests go on (its SR is not used) | job 1540878 |
| 20:25 | Third a complete (613 of 613; no misalignment, no invalid output). Against DL3-N: 61.50 → 65.74, ΔSR +4.24 [−0.00, +8.32], scene CI [+0.58, +6.53], +97/−71, p = 0.053, ΔSPL +5.95: the go/no-go rule (+2 points) passed, and thirds b and c were submitted. Against M1: 57.42 → 65.74, +8.32 [+4.08, +12.89], p = 0.00018 | jobs 1540879–1540887; `lora5/analysis/dl5n_vs_dl3n_a.json`, `dl5n_vs_m1_a.json` |
| 22:26 | Thirds b and c complete (1,226 of 1,226; no misalignment, no invalid output); the primary endpoint and the comparison with M1 computed by the chain (results below). DL4-N does not exist, as DL4 was stopped before training | jobs 1547841–1547858; `dl5n_vs_dl3n_abc.json`, `dl5n_vs_m1_abc.json` |
| 22:30–22:40 | Two further comparisons on the same runs, added after the results: thirds b and c alone (the episodes the third-a rule did not use), and DL5-N against DL-F, the course report's final system | `dl5n_vs_dl3n_bc.json`, `dl5n_vs_m1_bc.json`, `dl5n_vs_dlf_abc.json` |

## Results

| Comparison | Episodes | SR | ΔSR [episode CI] | Scene CI | +/− | p | ΔSPL |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| **DL5-N against DL3-N (primary)** | 1,839 | 60.96 → 64.98 | **+4.02 [+1.58, +6.47]** | [+1.70, +6.42] | 298/224 | 0.0014 | +5.87 [+3.59, +8.02] |
| the same, thirds b and c only | 1,226 | 60.69 → 64.60 | +3.92 [+0.82, +6.77] | [+1.33, +7.03] | 201/153 | 0.012 | +5.83 [+3.16, +8.43] |
| DL5-N against M1 | 1,839 | 56.39 → 64.98 | +8.59 [+5.98, +11.04] | [+6.43, +10.61] | 348/190 | 9.3 × 10⁻¹² | +8.57 [+6.31, +10.80] |
| the same, thirds b and c only | 1,226 | 55.87 → 64.60 | +8.73 [+5.87, +11.50] | [+6.23, +11.64] | 232/125 | 1.6 × 10⁻⁸ | +8.86 [+6.20, +11.61] |
| DL5-N against DL-F (navigator alone against the course report's final system with its modules) | 1,839 | 62.26 → 64.98 | +2.72 [+0.33, +5.06] | [−0.07, +5.60] | 281/231 | 0.03 | +5.63 [+3.59, +7.69] |

DL5-N produced no malformed output in any of the 1,839 episodes; DL3-N's three are counted as failures. Bootstrap with 2,000 resamples (seed 20261028) over episodes and over scene clusters; exact McNemar test.

## Evidence, conclusions and limitations

- **Primary endpoint: an improvement by the rule.** DL5-N is 4.02 points above DL3-N ([+1.58, +6.47], p = 0.0014; scene CI [+1.70, +6.42]), at the top of the range expected in advance (0 to +4).
- **Not an artefact of the third-a rule.** Third a decided whether to continue, which makes the full comparison slightly optimistic. On the 1,226 episodes of thirds b and c, which that rule did not use, the gain is +3.92 ([+0.82, +6.77], p = 0.012).
- **The best navigator of the project.** Alone, without any module, it is 8.59 points above the released checkpoint and 2.72 above the course report's final system, DL-F (episode CI [+0.33, +5.06]; the scene CI, [−0.07, +5.60], just includes zero). Labelling every state with the expert's action also removed the malformed outputs of the earlier fine-tuned navigators (DL-N 10, DL3-N 3).
- **Limitations.** One training run. DL5 is the fourth fine-tuning variant after DL2 and DL3 (DL4 was stopped), and val-unseen decided which variants continued, so a positive result is one of several attempts. Without DL4-N, the effect of the expert's labels cannot be separated from one more round on the navigator's own rollouts. The modules are not tested here: by the protocol, that needs a separate record with a probe fitted without any val-unseen house. The course report does not use DL5 (decision of the user pending).
