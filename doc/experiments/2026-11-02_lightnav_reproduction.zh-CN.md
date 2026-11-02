# 实验：在我们的集群上复现 LightNav-0

[English](2026-11-02_lightnav_reproduction.md) | 简体中文

## 身份与状态

- 作者：fangming（执行与记录：Claude）
- 日期：自 2026-11-02 起（Asia/Dubai）
- 实验编号：`LN-R`（发布的 LightNav-0 权重加它自己的评测代码，在全部 R2R-CE val-unseen 上运行）；与 [HPC 记录](2026-10-27_hpc_madar_streamvln.zh-CN.md) 的 `HPC-M1` 和 [DL 记录](2026-10-31_dagger_lora.zh-CN.md) 的 `DL-F` 配对
- 类别：`reproduction`（复现已发表的结果，作为可能的底座）
- 审阅状态：草稿
- 背景：2026-11-02 用户把目标定为发表水平，即 R2R-CE val-unseen 上的最高水平，并选择在任何大规模训练之前先做两个便宜的实验。这是第二个；第一个是 [DL5 记录](2026-11-02_dagger_relabel.zh-CN.md)。在公开权重的更强导航模型中，LightNav-0（arXiv 2608.30935，单相机，Apache-2.0）报告的 SR 最高，为 68.5。检索没有发现对这个数字的外部确认
- 维护：下面的方案写于任何 LN-R 运行或结果之前。每完成一步，在运行日志中加一行。中英文两版保持同步。
- 状态：方案已确定；尚未运行

## 事先确定的问题与方案

**问题。** 发布的 LightNav-0 权重在我们的集群上能否达到它报告的 SR？它能否作为本项目的底座？

**设计。** 仓库（`github.com/lightorigins/LightNav-0`）和权重（`huggingface.co/LightOriginsHQ/LightNav-0`）固定版本，不做修改，使用它们自己的评测：环境服务（Python 3.9、habitat-sim 0.3.1、habitat-lab 0.3.20231024）和客户端（Python 3.11、vLLM 后端），`habitat_server/configs/vlnce_r2r.yaml`，贪心解码，在 H200 GPU 上跑全部 1,839 个 R2R val-unseen 回合，分片运行（`--split-id`、`--split-num`），让每个作业都能放进队列的短时段。只改指向我们数据的路径。

**与我们评测的差异，比较时要写明。** 相机 480 × 270，水平视场 120°，离地 0.88 m（我们：640 × 480、79°、1.25 m）。`velocity_control`，每步最多 0.25 m 和 30°，每步调用一次模型（我们：前进 0.25 m、转 15°，约每四步调用一次）。模拟器版本不同，并在第 500 步强制 STOP。

**终点。** 全部 1,839 个回合上的 SR、SPL、OSR 和 NE；用尽步数的回合比例；与 M1 和 DL-F 逐回合配对（按回合和按场景聚类的 95% bootstrap CI，2,000 次重抽样，种子 20261028；精确 McNemar 检验），并注明上述差异；它的失败回合与 DL-F 的重合程度。

**事先确定的判断规则。**
- SR 不低于 66：LightNav-0 作为后续工作的候选底座。
- SR 在 62 到 66 之间：先用同样方式测试发布的 OmniNav-Flow 权重，再选底座。
- SR 低于 62：把精力放在项目自己的训练路线上（DL5 及其后续）。

**注意事项。** 这个权重上的任何结果都是别的团队的模型，它本身不算本项目的贡献。这里不会看着 val-unseen 上的失败设计任何东西。

### 事先写明的成本

两个环境约一天，GPU 10 到 25 小时。

## 可复现设置

与其他运行时根目录并列的 `lightnav` 目录：`repo`（固定版本的克隆）、`env_habitat`、`env_client`、`checkpoints`、`outputs`、`logs`。仓库代码在运行前先阅读。仓库和权重都不复制到本仓库。

## 运行日志

| 时间（2026-11-02） | 步骤 | 记录 |
| --- | --- | --- |

## 结果

尚无。

## 证据、结论与限制

尚无。
