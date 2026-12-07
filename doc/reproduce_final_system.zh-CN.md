# 复现课程报告的最终系统

[English](reproduce_final_system.md) | 简体中文

本页面向想把课程报告和代码对照检查的读者。它说明报告及其补充材料（S1–S4 节，即最终系统之外的部分；S5–S6 节，即模块和微调的完整开发记录）的每一部分在本仓库的什么位置，并给出生成最终系统（三轮微调的导航器）以及它加三个模块的命令。所有内容都在默认分支 `main` 上；工作分支 `hpc-madar` 的文件与它相同。

## 报告各部分对应的位置

| 报告内容 | 代码 | 实验记录（`doc/experiments/`） |
| --- | --- | --- |
| 基线与 GPU 集群（第 4.1 节，附录 A） | `integrations/streamvln/`、`scripts/run_legacy.sh`、`scripts/submit_legacy_slurm.sh` | `2026-09-16_r2r_baseline.zh-CN.md`、`2026-10-27_hpc_madar_streamvln.zh-CN.md` |
| 微调，三轮（第 3.3 节，附录 B，补充材料 S6） | `integrations/streamvln/training/`（第三轮：`adaptive_dagger.py`）、`scripts/submit_dl.sh`、`integrations/streamvln/slurm/dl_task.sbatch` | `2026-10-31_dagger_lora.zh-CN.md`、`2026-11-01_dagger_round2.zh-CN.md`、`2026-11-02_dagger_continue.zh-CN.md`、`2026-11-02_dagger_further.zh-CN.md`、`2026-11-02_dagger_relabel.zh-CN.md` |
| 探针停止门控（第 3.4 节，附录 B、C，补充材料 S5） | `integrations/streamvln/scripts/stop_gate.py`、`scripts/probe_geometry.py`、`scripts/probe_lookback.py`、`scripts/export_probe_gate.py` | `2026-10-29_lookback_stopping.zh-CN.md`、`2026-11-03_dl5_final_system.zh-CN.md`（用 val-seen 拟合的探针） |
| 碰撞恢复（第 3.4 节，补充材料 S5） | `integrations/streamvln/scripts/collision_recovery.py` | `2026-10-29_lookback_stopping.zh-CN.md` |
| 镜像集成（第 3.4 节，补充材料 S5） | `integrations/streamvln/scripts/mirror_ensemble.py` | `2026-10-29_lookback_stopping.zh-CN.md` |
| 提案的验证器（第 3.2、4.6 节，补充材料 S1） | `integrations/streamvln/scripts/verifier_server.py`、`verifier_prompts.py`、`verifier_protocol.py`、`scripts/submit_verifier_slurm.sh`、`scripts/analyze_stop_verifier.py` | `2026-10-28_stop_verifier.zh-CN.md` |
| 迁移到 RxR-CE（第 4.5 节，表 1） | `integrations/streamvln/scripts/prepare_rxr.py`、`scripts/compare_systems.py`（`--within` 选项） | `2026-11-09_rxr_transfer.zh-CN.md` |
| 指令提醒（补充材料 S1） | `scripts/analyze_text_arm.py` 和 `run_eval.sh` 的 `--prompt-arm` 选项 | `2026-10-27_hpc_madar_streamvln.zh-CN.md`（M4） |
| 所有比较的统计 | `scripts/compare_systems.py`、`scripts/analyze_probe_gate.py` | |
| 记忆实验（补充材料 S2） | `scripts/analyze_memory_probe.py` 和 `run_eval.sh` 的 `--memory-mode` 选项 | `2026-10-10_g1_memory_probe.zh-CN.md`、`2026-10-27_hpc_madar_streamvln.zh-CN.md` |
| 失败分析（补充材料 S3） | `scripts/analyze_r2r_failures.py` | `2026-09-17_failure_analysis.zh-CN.md`、`2026-09-17_failure_case_review.zh-CN.md` |
| LangMap（补充材料 S4） | `integrations/langmap/` | `2026-10-15_langmap_public_acceptance.zh-CN.md` |
| 图 1 和图 2（总览、一个回合） | 写作项目的 `figure/src/`：`make_episode_assets.py`、`fig_overview.tex`、`fig_episode.tex` | 相机画面、平面图和路线取自 `doc/demos/2026-11-10_r2r_final_system/` 的 01 号视频（回合 QUCTc6BB5sX/97） |

评测程序对 StreamVLN 的修改是一个补丁，`integrations/streamvln/patches/streamvln.patch`，打在 `integrations/streamvln/upstream.lock.json` 固定的上游提交上。每份记录都写明运行了什么、按什么顺序、结果如何，包括失败的部分。

## 需要准备什么

- 带 NVIDIA GPU 的 Linux。报告的运行使用一块 NVIDIA H200，由三个导航进程共用，每个进程约需 24 GB 显存。只有 `submit_*` 脚本需要 Slurm。
- 不在本仓库中：Matterport3D 场景（向其作者申请，学术许可）、R2R-CE 标注和模型权重。第 1 步的脚本会下载标注和权重，并按固定版本校验。

不同型号的 GPU 结果略有差异：同一模型在我们的两种 GPU 之间，1,839 个回合中有 132 个结果不同，两个方向都有（附录 A）。比较系统时只用同一型号 GPU 上的运行。

## 第 1 步：环境和数据

把 `configs/paths.env.example` 复制为 `.local/paths.env` 并设置路径，然后按 [`integrations/streamvln/README.zh-CN.md`](../integrations/streamvln/README.zh-CN.md) 中为新成员搭建完整环境的部分操作：

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
```

使用 Slurm 脚本时，`.local/paths.env` 还要设置 `VLN_SLURM_ACCOUNT` 和 `VLN_VERIFIER_ROOT`。最终系统通过验证器的作业脚本运行，所以该目录要有验证器服务的环境和权重，尽管探针门控从不调用这个服务。

## 第 2 步：基线

```bash
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- \
  --stage full --run-id baseline_full --procs-per-gpu 3
```

在一块 H200 上约需 3 小时 40 分钟，SR 为 56.39（两块 RTX 4090 上为 56.28；论文报告 56.4）。

## 第 3 步：微调，三轮

训练环境，以及为什么运行时根目录下的 `src/StreamVLN` 必须是干净的上游检出，见 [`integrations/streamvln/training/README.zh-CN.md`](../integrations/streamvln/training/README.zh-CN.md)。每一轮在 `.local/paths.env` 里有自己的 `VLN_DL_ROOT`，即这一轮的数据文件夹；其中的 `models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` 链接到这一轮的起始模型，它也是 `VLN_MODEL_DIR`，即驾驶这一轮轨迹的模型。第一轮从发布的检查点开始：

```bash
python integrations/streamvln/training/select_train_episodes.py --archive R2R_VLNCE_v1-3.zip \
  --scenes "$VLN_RUNTIME_ROOT/data/scene_datasets/mp3d" --output "$VLN_DL_ROOT/data"
# 专家轨迹和 DAgger 轨迹，分部分采集，作业提前结束时可续跑（每个部分重复提交）
bash scripts/submit_dl.sh --name expert_1 -- expert 16 1 2 3
bash scripts/submit_dl.sh --time 01:40:00 --name dagger_1 -- dagger 24 1 2 3
# 在所有部分上训练 LoRA；训练完成时把适配器合并到 $VLN_DL_ROOT/models/streamvln_v1_3_dl
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
```

DAgger 轨迹约需 11 GPU 小时，训练约 7 到 8 GPU 小时。提前结束的训练作业重新提交后会接着训练。

第二、三轮都从上一轮合并后的模型开始。每一轮新建一个数据根目录，链接到第一轮的专家轨迹和训练环境，用该模型采集轨迹，并在它上面再训练一个适配器；训练时 DAgger 部分的重复次数沿用第一轮的规则。第三轮设置 `VLN_DAGGER_ALPHA=0.6`，轨迹改由 `integrations/streamvln/training/adaptive_dagger.py` 的采集器采集：每次决策由专家来走的概率是 1 − 0.6^(t/T)，每个到过的状态都记录专家的动作作为训练标签，终点距目标 0.5 m 以内的轨迹全部保留。

```bash
# 第二轮（轨迹：记录 2026-11-01_dagger_round2；训练：记录 2026-11-02_dagger_continue）
export VLN_DL_ROOT=/path/to/round2 VLN_MODEL_DIR=/path/to/round1/models/streamvln_v1_3_dl
bash scripts/submit_dl.sh --time 01:40:00 --name dagger_1 -- dagger 24 1 2 3   # 每个部分重复提交
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
# 第三轮（记录 2026-11-02_dagger_relabel）
export VLN_DL_ROOT=/path/to/round3 VLN_MODEL_DIR=/path/to/round2/models/streamvln_v1_3_dl VLN_DAGGER_ALPHA=0.6
bash scripts/submit_dl.sh --time 02:00:00 --name dagger_1 -- dagger 24 1 2 3   # 每个部分重复提交
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
```

第三轮的轨迹不到 16 GPU 小时（8 个作业，每个都在 2 小时时限内完成），训练约 7.5 GPU 小时。

## 第 4 步：最终系统

最终系统就是第三轮的导航器单独运行：

```bash
export VLN_MODEL_DIR=/path/to/round3/models/streamvln_v1_3_dl
O=$VLN_RUNTIME_ROOT/outputs
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- \
  --stage full --run-id final --procs-per-gpu 3
```

## 第 5 步：最终系统加三个模块

模块用的探针在最终导航器跑全部 778 个 val-seen 回合的结果上拟合，不接触任何测试房屋，然后为 11 栋 val-unseen 房屋各写一份。拟合探针需要 scikit-learn，在 CPU 上运行：

```bash
python integrations/streamvln/scripts/prepare_sv_dev.py --data-root "$VLN_RUNTIME_ROOT/data" \
  --manifest-dir "$VLN_RUNTIME_ROOT/configs/manifests" --scenes-out sv_scenes.txt
python integrations/streamvln/scripts/prepare_sv2_dev.py --data-root "$VLN_RUNTIME_ROOT/data" \
  --manifest-dir "$VLN_RUNTIME_ROOT/configs/manifests" --scenes-out sv2_scenes.txt   # 全部 val-seen：sv2_dev.json
export VLN_HIDDEN_STATE_LAYERS=28
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 03:00:00 --name seen -- \
  --manifest "$VLN_RUNTIME_ROOT/configs/manifests/sv2_dev.json" --run-id seen --procs-per-gpu 3
python scripts/probe_geometry.py --own-outcomes --probe-run "$O/seen" \
  --data-root "$VLN_RUNTIME_ROOT/data" --output geometry_seen.json
python scripts/export_probe_gate.py --geometry geometry_seen.json --output probe_gate_l28_seen.npz --single-for \
  $(for h in 2azQ1b91cZZ 8194nk5LbLH EU6Fwq7SyZv QUCTc6BB5sX TbHJrupSAjP X7HyMhZNoso Z6MFQCViBuw oLBMNvg9in8 \
    pLe4wQe7qrG x8F5xyUWy9e zsNo4HB9uLZ; do printf 'mp3d/%s/%s.glb,' $h $h; done)
export VLN_PROBE_GATE=$PWD/probe_gate_l28_seen.npz VLN_PROBE_GATE_HIGH=0.9
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 12:00:00 --name final_modules -- \
  --stage full --run-id final_modules --procs-per-gpu 3 \
  --stop-gate probe --gate-suppress-steps 16 --gate-max-rejections 1 \
  --recovery escape --recovery-blocked 4 --ensemble mirror
```

由于镜像集成，计算量约为导航器单独运行的两倍。报告中较早的系统在原版导航器和第一轮的导航器上运行同样的模块，每栋房子的探针用该导航器在另外十栋 val-unseen 房屋上的运行拟合（`export_probe_gate.py` 不加 `--single-for`；见记录 `2026-10-29_lookback_stopping`）。

## 第 6 步：比较

```bash
python scripts/compare_systems.py --baseline-run "$O/baseline_full" \
  --a "$O/baseline_full" --b "$O/final" \
  --count-as-failure memory_session_misaligned --output final_vs_baseline.json
python scripts/compare_systems.py --baseline-run "$O/baseline_full" \
  --a "$O/final" --b "$O/final_modules" \
  --count-as-failure memory_session_misaligned --output modules_vs_final.json
```

报告中的比较都来自这个脚本（由多个运行组成的系统）和 `scripts/analyze_probe_gate.py`（一个系统对一个基线）。报告给出最终系统的 SR 64.98、SPL 58.70、OSR 72.87（比基线高 8.59 个点），加模块后 SR 67.05（比最终系统高 2.07，CI [0.00, +4.03]，按规则不算提升）。

## 与报告中运行方式的差异

报告的运行把回合分成三份和若干部分，让每个作业都能放进繁忙队列的短时段（`scripts/subset_manifest.py --part I/K`）；记录中列出了这些部分。每个中间模型都来自自己的检出和运行时根目录，这样排队中的作业不会碰到改动过的代码。按上面的方式从一个检出运行，运行指纹不同，但逻辑相同。在最终导航器加模块的那次运行中，九个部分有六个达到时限，没有任何部分完成的 16 个回合用相同设置重跑。

## 测试

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

测试共 312 个。装有 NumPy 和 scikit-learn 时，309 个通过，3 个跳过（它们需要真实的 Habitat 运行环境，默认不启用）。没有 NumPy 或 scikit-learn 时，需要它们的测试也会跳过。`integrations/streamvln/tests` 中的测试需要先激活环境（`source scripts/activate.sh`）。

## 制作源代码包

课程要提交的源代码包包含代码、本指南、文档索引、实验记录（`doc/experiments/`）、测试和看板要读取的分析文件（`doc/analysis/`），以及最终系统的六个 R2R-CE 视频（`doc/demos/2026-11-10_r2r_final_system/`）：共 311 个文件，zip 约 31 MB，其中视频占 30 MB。其余文档和另外三组视频（144 MB）只在本仓库中。

```bash
git archive --format=zip --prefix=VLM-Navigation/ -o VLM-Navigation-source.zip main -- \
  .gitattributes .githooks .github .gitignore CONTRIBUTING.md README.md SECURITY.md THIRD_PARTY.md pyproject.toml \
  configs examples integrations scripts src tests \
  doc/README.md doc/README.zh-CN.md doc/reproduce_final_system.md doc/reproduce_final_system.zh-CN.md \
  doc/experiments doc/analysis doc/demos/2026-11-10_r2r_final_system
```
