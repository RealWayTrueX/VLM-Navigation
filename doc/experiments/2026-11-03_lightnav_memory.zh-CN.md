# 实验：第二个导航器（LightNav-0）上的记忆阶梯，用于 CVPR 记忆研究

[English](2026-11-03_lightnav_memory.md) | 简体中文

## 身份与状态

- 作者：fangming（方案与代码：Claude；集群运行：一位合作者，用他自己的账号，在他用公开资源自己搭建的运行环境里，按[操作手册](../cvpr_memory_runbook.zh-CN.md)执行）
- 日期：自 2026-11-03 起（Asia/Dubai）
- 实验编号：`LM-S`（冒烟测试，每个条件 10 个回合）、`LM-ST`（`standard`，原样的 LightNav-0）、`LM-N`（`nocache`，配对基线）、`LM-R`（`removed`）、`LM-C`（`current`）、`LM-B`（`black`）、`LM-SH`（`shuffle`）、`LM-RV`（`reverse`），都在 R2R-CE val-unseen 上；[LightNav-0 复现记录](2026-11-02_lightnav_reproduction.zh-CN.md)的 `LN-R` 是 `LM-ST` 的参照
- 类别：`diagnostic`（冻结的导航器从记忆里取用什么）
- 审阅状态：草稿
- 背景：CVPR 2027 草稿（“What Does a Video-LLM Navigator Read from Its Memory?”）建立在 StreamVLN 上。它在 H200 上的完整阶梯现已齐全（[汇总](../analysis/g1_h200_ladder.json)，由 `scripts/summarize_memory_ladder.py` 从 [HPC 记录](2026-10-27_hpc_madar_streamvln.zh-CN.md)的 M2、M3 运行生成）：删除记忆后 74.9% 的回合不发出 STOP，SR 为 12.23；而由 8 份当前画面（SR 38.44，18.8% 从不停）或 8 张黑帧（SR 38.44，24.9% 从不停）组成的记忆块能恢复大部分停车。草稿把第二个导航器列为最主要的缺口。2026-11-03 用户选定 LightNav-0：它能在我们的集群上复现（[LN-R](2026-11-02_lightnav_reproduction.zh-CN.md)），并且以帧的形式保存记忆
- 维护：下面的方案写于本记录任何运行之前。每完成一步，运行日志加一行。中英文版本保持同步。
- 状态：方案已定；冒烟测试已提交

## 事先确定的问题与方案

**问题。** 另一个架构、记忆设计和训练方式都不同的视频 LLM 导航器，是否以和 StreamVLN 相同的两种方式依赖记忆：删除记忆是否主要让它停不下来，而保留格式但不含历史的记忆能否恢复停车？它是否读取记忆的内容和顺序？

**LightNav-0 如何保存记忆。** 每次调用它都看到当前观测（SlowFast 的 `current` 层：最新的两帧，全分辨率）和由另外四层组成的记忆，这四层一直采样到回合开头的两帧（`fast`、`mid`、`long`、`anchor`），每段有自己的 `<video>` 占位符和时间戳。与 StreamVLN 不同，记忆从第三步起、每次调用都进入模型。

**条件**（`integrations/lightnav/memory_conditions.py`；只改记忆里放什么；分段布局、帧编号和时间戳、池化和提示词都不变，`removed` 除外）：

| 条件 | 记忆 | StreamVLN 中的对应条件 |
| --- | --- | --- |
| `nocache` | 不变，但不用 LightNav-0 的 ViT 缓存 | Standard |
| `removed` | 去掉记忆段；提示词里只剩一个 `<video>`，和每个回合前两步一样 | Removed |
| `current` | 每个记忆帧换成当前帧 | Current ×8 |
| `black` | 每个记忆帧换成黑帧 | Black ×8 |
| `shuffle` | 记忆的帧对（ViT tubelet）随机排序，按回合和步数设种子 | Shuffled |
| `reverse` | 记忆的帧倒序 | Reversed |

`nocache` 是所有比较的基线：其他条件用不了 ViT 缓存（缓存按帧编号作键），所以基线也走同一条代码路径。`standard`（原样的 LightNav-0，带缓存）在同一运行环境里跑，作为检查：它的强制停车 SR 与 LN-R 的 67.70 相比，说明运行环境复现了 LN-R；它与 `nocache` 的比较说明去掉缓存带来什么变化。需要参考路径的条件（Other route、True-route pick）不在 LightNav-0 上跑：它们需要用它的相机重新渲染。

**设置。** 沿用 LN-R 记录中发布的检查点和评测（仓库 `3015508`，检查点版本 `826dc5f`，贪心解码，步数上限 500），在仓库的一份副本上应用 `samples_memory.patch`；运行环境由 `integrations/lightnav/setup_runtime.sh` 用公开资源搭建（官方 R2R-CE v1-3 回合数据，用 SHA-256 与本项目的数据核对；Matterport3D 场景来自运行者自己的许可）；val-unseen 全部 1,839 个回合，分 9 片。按本项目的方式计分：达到步数上限的回合算失败（LightNav-0 自己的评测在上限处强制 STOP，3 m 内算成功；这种读法保留为强制停车 SR）。

**终点**（`scripts/analyze_lightnav_memory.py`）：每个条件的 SR、SPL、OSR，相对 `nocache` 的配对 SR 差及按回合和按房屋的 95% bootstrap 区间（2,000 次重采样，种子 20261010），精确 McNemar 检验；以及 StreamVLN 研究中的停车终点：从不停车比例、停车回合中的 SR、强制停车 SR、进过 3 m 后停错的回合、进过 3 m 却到达上限的回合；步数中位数。

**事先写下的预测。** 如果 LightNav-0 像 StreamVLN 那样，把记忆的存在当作“走到回合哪一步”的线索：`removed` 的从不停车比例比 `nocache` 至少高 20 个点，而 `current` 和 `black` 与 `nocache` 相差不超过 10 个点。如果它的停车主要依赖当前画面（它的提示词说自己可能处在任务的开头、中间或结尾，而且训练用了 DAgger 和强化学习）：`removed` 通过路线降低 SR，从不停车比例与 `nocache` 相差不超过 10 个点。两种结果都写进论文。如果它读取记忆的顺序，`shuffle` 和 `reverse` 会降低 SR（按回合的区间在零以下）。

**判定规则。** 当按回合的区间不含零且 p < 0.05 时，认为该条件改变了 SR；只有整个区间落在 ±2 个点内才算等价。只在技术故障后重跑（作业号和原因写进运行日志），从不因结果重跑；看到结果后不增删条件，也不改阈值。

**检查。** 全量运行之前先做冒烟测试：每个条件都跑完 10 个回合，且客户端导入的是打过补丁的副本（否则作业会停止）。`standard` 与 LN-R 比较：强制停车 SR 与 67.70 相差不超过 1 个点（否则先检查运行环境，再解读任何结果）。`nocache` 与 `standard` 在全部回合上比较：报告结果和步数都相同的回合比例，它衡量去掉缓存带来的变化。每个条件必须恰好包含全部 1,839 个回合各一次。

**事先写下的成本。** LN-R 带缓存用了 3.27 GPU 小时。不用缓存，再加上 `removed`、`current` 和 `black` 可能更常走到步数上限，每个条件约 5 到 15 GPU 小时；加上 `standard`，共 35 到 95 GPU 小时。

## 可复现的设置

代码：`integrations/lightnav/`（条件、补丁、`slurm/memory_part.sbatch`、`setup_runtime.sh`）、`scripts/analyze_lightnav_memory.py`，测试在 `tests/test_lightnav_memory_conditions.py` 和 `tests/test_analyze_lightnav_memory.py`。运行环境按 LN-R 的方式搭建（`repo`、`env_habitat`、`env_client`、`checkpoints/LightNav-0`、`data`），另加打过补丁的副本 `repo-mem`，由 `setup_runtime.sh` 在运行者自己的文件夹里完成；输出写到单独的文件夹。所有命令见[操作手册](../cvpr_memory_runbook.zh-CN.md)。

## 运行日志

| 时间（2026-11-03） | 步骤 | 记录 |
| --- | --- | --- |
| 20:40–21:02 | 搭建：从 LN-R 的仓库（`3015508`）克隆出 `repo-mem` 并打补丁（`samples.py` 改 12 行）。在登录节点上用 LightNav-0 自己的 `slowfast_segments` 和检查点的分层配置检查：在第 1、2、40、150 步，每个条件的布局都符合预期（`standard` 和 `nocache` 与 LightNav-0 的分段完全相同；当前观测从不改变；`shuffle` 和 `reverse` 只移动记忆内容）。仅为检查代码，用项目账号在 LN-R 的运行环境里提交了冒烟作业，每个条件 10 个回合（不含 `standard`）；它们不属于本记录的运行。本记录的运行交给合作者，在他自己的运行环境里完成（用户 2026-11-03 的决定） | 作业 1547894–1547899 |
| 21:45 | 用于检查代码的 6 个冒烟作业在开始运行前撤销：合作者的冒烟测试（操作手册第 4 步）会在他自己的运行环境里覆盖同样的代码路径（用户 2026-11-03 的决定） | 作业 1547894–1547899 已撤销 |

## 结果

暂无。

## 证据、结论与局限

暂无。
