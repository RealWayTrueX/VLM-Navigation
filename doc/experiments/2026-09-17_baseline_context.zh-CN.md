# 主流方法、版本与比较边界

[English](2026-09-17_baseline_context.md) | 简体中文

核对日期：2026-09-17。

本项目当前完成的是 **StreamVLN 的部署、全量复现与失败诊断**。通用 Dataset / Backend / Policy 接口方便后续替换模块，但还没有产生一种经过验证、优于基线的新导航算法。我们在 1,839 个 R2R-CE `val_unseen` 回合中取得 **SR 56.28%、SPL 50.05%**，成功 1,035 例、失败 804 例。
[Our audited full R2R-CE baseline (2026-09-16)](https://github.com/RealWayTrueX/VLM-Navigation/blob/main/doc/experiments/2026-09-16_r2r_baseline.md)

## 参考方法

下表全部是 **作者报告值**，本项目没有重新运行其他方法。SR 与 SPL 均按百分数表示；例如 SPL 50.05% 对应原始比例 0.5005。表中均为 R2R-CE `val_unseen`，但观测、训练与发布版本不同，因此用于理解研究路线，不能直接作为受控排名。

| 方法与版本 | 核心方法 | 观测 | SR % | SPL % | 原始来源 |
| --- | --- | --- | ---: | ---: | --- |
| Seq2Seq — 论文，PM + DAgger + 数据增强 | 循环网络融合指令与图像特征，逐步预测动作。 | 单视角 RGB + 深度 | 25.0 | 22.0 | [Beyond the Nav-Graph (Krantz et al., ECCV 2020)](https://arxiv.org/html/2004.02857v2) |
| CMA — 官方经排行榜评估的发布版本 | 跨模态注意力选择指令与视觉特征，供循环动作策略使用。 | 单视角 RGB + 深度 | 29.0 | 27.0 | [VLN-CE official repository: baseline performance](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/README.md#baseline-performance) |
| ETPNav — 论文表 II | 将已观测航点组织为持续更新的图，并在图上规划。 | 全景 RGB + 深度 + 里程计 | 57.0 | 49.0 | [ETPNav (An et al., arXiv 2023 / TPAMI 2024)](https://arxiv.org/html/2304.03047v2) |
| NaVid — 发布权重 | 视频语言模型结合当前视野与历史画面选择导航指令。 | 单视角 RGB 视频 | 41.9 | 36.5 | [NaVid / Uni-NaVid official evaluation repository](https://github.com/jzhzhang/NaVid-VLN-CE/blob/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4/README.md) |
| Uni-NaVid — 发布权重 | 多个导航任务共用一个视频动作模型，在线合并较旧的视觉 token。 | 单视角 RGB 视频 | 51.8 | 47.7 | [NaVid / Uni-NaVid official evaluation repository](https://github.com/jzhzhang/NaVid-VLN-CE/blob/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4/README.md) |
| StreamVLN — v1_3 权重 / 论文 v2 | 复用近期对话 KV 状态，并抽样历史视觉记忆，持续生成动作。 | 部署中的非裁剪路径使用单视角 RGB 视频 | 56.4 | 50.2 | [StreamVLN pinned official README](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md) |
| DualVLN — 论文，ICLR 2026 代表方法 | 把语义规划与快速运动分开：VLM 预测像素目标，小型扩散策略预测轨迹。 | 报告的 VLN-CE 策略采用第一视角 RGB | 64.3 | 58.5 | [DualVLN: Ground Slow, Move Fast (arXiv 2025; ICLR 2026)](https://arxiv.org/html/2512.08186v1) |

## 为什么同一个方法有多个成绩？

| 方法 | 历史论文 SR / SPL % | 本表采用的版本 SR / SPL % |
| --- | ---: | ---: |
| CMA | 32.0 / 30.0 | 29.0 / 27.0 |
| NaVid | 37.4 / 35.9 | 41.9 / 36.5 |
| Uni-NaVid | 47.0 / 42.7 | 51.8 / 47.7 |
| StreamVLN | 56.9 / 51.9 (arXiv v1) | 56.4 / 50.2 (v1_3 / arXiv v2) |

CMA 官方说明，同一模型在不同硬件 / Habitat 构建上的评估出现漂移，并建议采用排行榜评估值。这里的 CMA 指最初的单视角 RGBD 方法，不是后来同名的全景航点改造版。 [VLN-CE official repository: baseline performance](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/README.md#baseline-performance)

NaVid 的官方发布说明指出，发布模型采用 R2R/RxR 训练集并使用 Uni-NaVid 训练策略；因此不能把更新权重成绩回写成 RSS 2024 原论文成绩。Uni-NaVid 发布表与原论文也分别记录。 [NaVid / Uni-NaVid official evaluation repository](https://github.com/jzhzhang/NaVid-VLN-CE/blob/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4/README.md)

StreamVLN v1 的 56.9 / 51.9、更新 README 的 56.4 / 50.2，以及 2026-07-09 发布的论文 v2，必须分别注明。本项目锁定的 v1_3 权重对应后者，实测相差 **SR −0.1194 个百分点、SPL −0.1535 个百分点**，属于接近参考值，不能据此声称逐位相同。 [StreamVLN, arXiv v1 (2025-07-07)](https://arxiv.org/html/2507.05240v1)；[StreamVLN pinned official README](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md)；[StreamVLN, arXiv v2 (2026-07-09; ICRA 2026)](https://arxiv.org/html/2507.05240v2)

## 当前模型在做什么？

**骨干与规模。** 论文的语言骨干是 Qwen2-7B，基于 LLaVA-Video-7B；锁定配置的视觉编码器是 SigLIP SO400M/14，连接两层 GELU 投影器。本地权重头与 GPU 加载检查均计得 **8,030,345,248 个总参数**（含视觉等组件），检查原件保留在私有运行目录。`qwen_1_5` 是权重名称的一部分，不能据此说模型只有 1.5B 参数。 [StreamVLN, arXiv v2 (2026-07-09; ICRA 2026)](https://arxiv.org/html/2507.05240v2)；[StreamVLN v1_3 pinned checkpoint configuration](https://huggingface.co/mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3/blob/f1f76c66083c362ddfcd2610167f9c4e4a46c027/config.json)

**观测 → 记忆 → 动作。** 按语言指令处理连续相机画面，将近期观测与动作组成对话，通过 KV cache 复用已有计算，并保留抽样历史视觉记忆。当前动作是前进 0.25 m、左右转 15° 与 STOP。我们正在研究失败发生在目标判断、路线跟随、进度记忆还是局部运动，并将这些假设转换成受控实验。 [StreamVLN pinned official README](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/README.md)；[Our audited full R2R-CE baseline (2026-09-16)](https://github.com/RealWayTrueX/VLM-Navigation/blob/main/doc/experiments/2026-09-16_r2r_baseline.md)

**论文设计与部署路径。** 论文还研究利用深度和位姿做体素裁剪；v2 表 1 将 Prune-Mem 的 57.4 / 51.1 单独列出。我们的锁定 `encode_rgbd` 路径实际仅编码 RGB，没有运行这项体素裁剪。评估器每 32 步重置，配置为历史 8、未来动作参数 4。4096 / 32768 不是经验证的整个 KV cache 硬上限，未来动作参数 4 也不是动作队列硬截断。 [StreamVLN pinned model implementation](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/model/stream_video_vln.py)；[StreamVLN pinned evaluation implementation](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)；[StreamVLN, arXiv v2 (2026-07-09; ICRA 2026)](https://arxiv.org/html/2507.05240v2)

## 如何把比较用于后续实验

1. **先固定评估协议。** 复用当前 1,839 回合清单、起点、原始 navmesh、种子、传感器、动作与 500 步预算；修复不同方法接口时单独记录偏差。
2. **把方法拆成可检验假设。** 记忆压缩路线（Uni-NaVid / StreamVLN）、显式地图规划（ETPNav）和高低层分工（DualVLN）提供不同实验方向。观察到堵塞或错停并不能单独证明需要哪一种架构。
3. **先做逐案例对照，再评估全量收益。** 对相同失败案例核对动作、目标距离变化与 RGB 回放；报告修复了多少原失败、损伤了多少原成功，以及全量 SR/SPL、延迟与显存变化。
4. **保留独立验证。** 当前 val_unseen 已用于失败分析，后续在它上面反复设计方法会形成开发集偏差；最终论文需要独立冻结的验证方案或合规的 test 评估。

这些是本项目的实验设计建议，不是文献已经证明对当前失败有效的结论。DualVLN 仅作为较新代表；本次有限检索没有穷尽截至核对日期的所有方法。

机器可读数字、版本与逐条出处：[baseline JSON](../analysis/baselines_2026-09-17.json)。
