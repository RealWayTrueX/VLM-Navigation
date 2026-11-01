# 用 LoRA 做一轮 DAgger（DL 记录）

[English](README.md) | 简体中文

这里是上游 StreamVLN 自带的轨迹生成器、DAgger 收集器和训练程序的包装脚本，供 [DL 记录](../../../doc/experiments/2026-10-31_dagger_lora.zh-CN.md) 使用。轨迹、DAgger 和训练的逻辑以及数据集都是上游的（干净的检出 `e48f6ff`，不含本项目的评测补丁）。包装脚本只负责：选择回合，把工作拆成作业结束后能续跑的部分，用检查点自己的配置建训练用的模型（上游的 `train()` 会把检查点微调过的视觉编码器换成原版 SigLIP），在加 LoRA 之前设种子，把 LoRA 限制在语言模型上，以及按时间预算停止训练，使每个作业都在一小时左右完成。

| 步骤 | 脚本 | 输出 |
| --- | --- | --- |
| 房屋在磁盘上的训练回合 | `select_train_episodes.py` | `data/train/train.json.gz`、`selection.json` |
| 专家轨迹（DL-E） | `generate_expert.py --part I/K` | `expert/part_*/`（图像、`summary.json`、`annotations.json`） |
| DAgger 轨迹（DL-D） | `collect_dagger.py --part I/K` | `dagger/part_*/`（保留回合的图像、`result.json`、`annotations.json`） |
| LoRA 训练（DL-T） | `train_lora.py --budget-minutes M` | `adapter/`（检查点；完成最后一步后写入 `COMPLETE`） |
| 合并 | `merge_lora.py` | 供评测程序使用的模型目录，带 `merge.json` |

作业：`scripts/submit_dl.sh --name NAME -- expert K I [I ...]`、`-- dagger K I [I ...]` 或 `-- train MINUTES KE KD`（KE 个专家部分，以及 `VLN_DL_ROOT` 下每个 `dagger*` 目录中的 KD 个部分，这样第二轮的数据根目录可以把第一轮的轨迹链接为 `dagger_r1`；`integrations/streamvln/slurm/dl_task.sbatch`）。`submit_dl.sh --gpus G` 在同一节点的 G 块 GPU 上训练（torchrun，梯度累积 8/G，每个优化步仍是 16 条序列）；时间预算用完时各进程在同一步停下。收集器使用 `VLN_MODEL_DIR` 的模型。`.local/paths.env` 设置 `VLN_DL_ROOT`（数据、输出和训练环境；训练环境是在导航模型环境之上建的虚拟环境，装有 `peft` 0.13.2）和 `VLN_VISION_TOWER`；运行根目录的 `src/StreamVLN` 必须是干净的上游检出，并且 `$VLN_DL_ROOT/models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3` 必须链接到发布的检查点（上游的 `train()` 根据检查点路径中是否含有 'qwen' 来选择分词器）。提前结束的部分或训练作业，重新提交即可。每个训练作业都记录它开始时的步数和 LoRA B 权重的范数（只有第一步之前为零），所以续训的作业能显示它载入了检查点。`COMPLETE` 存在之后，训练作业跳过训练，把适配器合并到 `models/streamvln_v1_3_dl`。
