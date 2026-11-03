# 复现课程报告的最终系统

[English](reproduce_final_system.md) | 简体中文

本页面向想把课程报告和代码对照检查的读者。它说明报告及其补充材料（S1–S4 节，即最终系统之外的部分）的每一部分在本仓库的什么位置，并给出生成最终系统的命令。所有内容都在 `hpc-madar` 分支上。

## 报告各部分对应的位置

| 报告内容 | 代码 | 实验记录（`doc/experiments/`） |
| --- | --- | --- |
| 基线与 GPU 集群（第 4.1 节，附录 A） | `integrations/streamvln/`、`scripts/run_legacy.sh`、`scripts/submit_legacy_slurm.sh` | `2026-09-16_r2r_baseline.zh-CN.md`、`2026-10-27_hpc_madar_streamvln.zh-CN.md` |
| 微调（第 3.3 节，附录 C） | `integrations/streamvln/training/`、`scripts/submit_dl.sh`、`integrations/streamvln/slurm/dl_task.sbatch` | `2026-10-31_dagger_lora.zh-CN.md`、`2026-11-01_dagger_round2.zh-CN.md`、`2026-11-02_dagger_continue.zh-CN.md`、`2026-11-02_dagger_further.zh-CN.md` |
| 探针停止门控（第 3.4 节，附录 B） | `integrations/streamvln/scripts/stop_gate.py`、`scripts/probe_geometry.py`、`scripts/probe_lookback.py`、`scripts/export_probe_gate.py` | `2026-10-29_lookback_stopping.zh-CN.md` |
| 碰撞恢复（第 3.5 节） | `integrations/streamvln/scripts/collision_recovery.py` | `2026-10-29_lookback_stopping.zh-CN.md` |
| 镜像集成（第 3.6 节） | `integrations/streamvln/scripts/mirror_ensemble.py` | `2026-10-29_lookback_stopping.zh-CN.md` |
| 提案的验证器（第 3.7、4.5 节，补充材料 S1） | `integrations/streamvln/scripts/verifier_server.py`、`verifier_prompts.py`、`verifier_protocol.py`、`scripts/submit_verifier_slurm.sh`、`scripts/analyze_stop_verifier.py` | `2026-10-28_stop_verifier.zh-CN.md` |
| 指令提醒（第 4.2 节，补充材料 S1） | `scripts/analyze_text_arm.py` 和 `run_eval.sh` 的 `--prompt-arm` 选项 | `2026-10-27_hpc_madar_streamvln.zh-CN.md`（M4） |
| 所有比较的统计 | `scripts/compare_systems.py`、`scripts/analyze_probe_gate.py` | |
| 记忆实验（补充材料 S2） | `scripts/analyze_memory_probe.py` 和 `run_eval.sh` 的 `--memory-mode` 选项 | `2026-10-10_g1_memory_probe.zh-CN.md`、`2026-10-27_hpc_madar_streamvln.zh-CN.md` |
| 失败分析（补充材料 S3） | `scripts/analyze_r2r_failures.py` | `2026-09-17_failure_analysis.zh-CN.md`、`2026-09-17_failure_case_review.zh-CN.md` |
| LangMap（补充材料 S4） | `integrations/langmap/` | `2026-10-15_langmap_public_acceptance.zh-CN.md` |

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

## 第 3 步：微调

训练环境，以及为什么运行时根目录的 `src/StreamVLN` 必须是干净的上游检出，见 [`integrations/streamvln/training/README.zh-CN.md`](../integrations/streamvln/training/README.zh-CN.md)。`.local/paths.env` 中的 `VLN_DL_ROOT` 是这一轮的数据目录，`$VLN_DL_ROOT/models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` 链接到发布的权重。`VLN_MODEL_DIR` 是驾驶 DAgger 轨迹的模型。

```bash
python integrations/streamvln/training/select_train_episodes.py --archive R2R_VLNCE_v1-3.zip \
  --scenes "$VLN_RUNTIME_ROOT/data/scene_datasets/mp3d" --output "$VLN_DL_ROOT/data"
# 专家轨迹和 DAgger 轨迹，分成若干部分，作业提前结束时可以接着跑（每个部分都要提交）
bash scripts/submit_dl.sh --name expert_1 -- expert 16 1 2 3
bash scripts/submit_dl.sh --time 01:40:00 --name dagger_1 -- dagger 24 1 2 3
# 在所有部分上训练 LoRA；完成后把适配器合并到 $VLN_DL_ROOT/models/streamvln_v1_3_dl
bash scripts/submit_dl.sh --time 09:00:00 --name train -- train 500 16 24
```

DAgger 轨迹约需 11 个 GPU 小时，训练约需 7 到 8 个。训练作业提前结束时重新提交即可接着跑。

## 第 4 步：探针

单独运行微调后的导航模型，并记录探针要读取的隐藏状态。无效回复会让进程在该回合之后结束（附录 C），所以要把没跑到的回合重跑一次：

```bash
export VLN_MODEL_DIR=$VLN_DL_ROOT/models/streamvln_v1_3_dl
export VLN_HIDDEN_STATE_LAYERS=28
O=$VLN_RUNTIME_ROOT/outputs
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 06:00:00 --name nav -- \
  --stage full --run-id nav --procs-per-gpu 3
python scripts/subset_manifest.py --manifest "$VLN_RUNTIME_ROOT/configs/manifests/full.json" \
  --unfinished-in "$O/nav" --except-error memory_session_misaligned --output nav_rest.json
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 01:00:00 --name nav_r1 -- \
  --manifest nav_rest.json --run-id nav_r1 --procs-per-gpu 3
```

然后为每栋房子用其余十栋房子拟合探针。第二条命令需要 scikit-learn，在 CPU 上运行：

```bash
python scripts/probe_geometry.py --own-outcomes --probe-run "$O/nav" --probe-run "$O/nav_r1" \
  --data-root "$VLN_RUNTIME_ROOT/data" --output geometry.json
python scripts/export_probe_gate.py --geometry geometry.json --output probe_gate_l28.npz
```

## 第 5 步：最终系统

```bash
export VLN_PROBE_GATE=$PWD/probe_gate_l28.npz VLN_PROBE_GATE_HIGH=0.9
bash scripts/submit_verifier_slurm.sh --cpus 3 --time 12:00:00 --name final -- \
  --stage full --run-id final --procs-per-gpu 3 \
  --stop-gate probe --gate-suppress-steps 16 --gate-max-rejections 1 \
  --recovery escape --recovery-blocked 4 --ensemble mirror
```

由于镜像集成，计算量约为只用导航模型时的两倍。

## 第 6 步：比较

```bash
python scripts/compare_systems.py --baseline-run "$O/baseline_full" \
  --a "$O/baseline_full" --b "$O/final" \
  --count-as-failure memory_session_misaligned --output final_vs_baseline.json
```

报告中的比较来自这个脚本（由多次运行组成的系统）和 `scripts/analyze_probe_gate.py`（一个系统对基线）。报告给出的最终系统结果是 SR 62.26、SPL 53.08、OSR 71.18，相对基线 +5.87 个点。

## 与报告中运行方式的差异

报告的运行把回合分成三份和若干部分，让每个作业都能放进繁忙队列的短时段（`scripts/subset_manifest.py --part I/K`）；记录中列出了这些部分。每个中间模型都来自自己的检出和运行时根目录，这样排队中的作业不会碰到改动过的代码。按上面的方式从一个检出运行，运行指纹不同，但逻辑相同。

## 测试

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

在项目环境中，276 个测试通过，3 个跳过。在其他环境中，有两个测试模块需要 NumPy，跳过的测试也会更多。`integrations/streamvln/tests` 中的测试需要先激活环境（`source scripts/activate.sh`）。

## 制作源代码包

课程要提交的源代码包就是这个分支去掉演示视频（zip 约 2 MB；视频单独就有 104 MB）：

```bash
git archive --format=zip --prefix=VLM-Navigation/ -o VLM-Navigation-source.zip hpc-madar -- . ':(exclude)doc/demos'
```
