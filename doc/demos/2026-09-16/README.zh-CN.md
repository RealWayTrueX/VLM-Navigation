# R2R 导航研究视频（2026-09-16）

[English](README.md) | 简体中文

8 段 StreamVLN 在 Habitat 中运行的 R2R-CE 导航录像，覆盖 7 个 Matterport3D 场景，含成功与失败案例。点击下表查看文件；若浏览器未提供预览，可下载 MP4 播放。

## 来源与解读

录像来自固定的 `R2R_VLNCE_v1-3 / val_unseen` 20 回合测试 `r2r_smoke20_20260916`。该次 20 回合的 SR 为 35%，SPL 为 0.2805687782。8 段按结果类型、观察到的失败现象和场景多样性选择，包含 1 个成功、6 个区域外停止、1 个达到步数上限的回合；这是有目的的案例集合，合集的成功比例不代表模型性能。

后续完整 1,839 回合评估的 SR 为 **56.2806%**，SPL 为 **0.5004651**。完整结果、协议和局限见[基线报告](../../experiments/2026-09-16_r2r_baseline.zh-CN.md)。录像仍标记为 20 回合测试产物；视频所对应回合的动作、轨迹和指标已在后续全量运行中核对一致。

发布文件保持原 MP4 字节，未改帧、未重跑策略。每个文件的 SHA-256、大小、种子、动作摘要、指标和帧数见 [manifest.json](manifest.json)。共 61,650,484 字节，H.264 编码，画面高度 480 像素，宽度随地图变化。**6 fps 是播放速度，不是模型推理速度。** 每段包含初始帧，因此帧数为动作步数加 1。

画面左侧是渲染的机器人视角，右侧是用于事后分析的地图，顶部是任务指令和动作信息。地图、目标标记及事后评估信息不作为策略的输入。

## 视频

| 回合 | 结果 | 步数 / 帧数 | 终点测地距离（m） | 视频 |
| --- | --- | ---: | ---: | --- |
| 433 | 达到步数上限 | 500 / 501 | 16.592594 | [播放 / 下载](01_episode_433_QUCTc6BB5sX_step_limit.mp4) |
| 495 | 区域外停止 | 45 / 46 | 3.615244 | [播放 / 下载](02_episode_495_2azQ1b91cZZ_stop_outside_success_region.mp4) |
| 1460 | 成功 | 56 / 57 | 2.260638 | [播放 / 下载](03_episode_1460_2azQ1b91cZZ_success.mp4) |
| 211 | 区域外停止 | 55 / 56 | 3.265757 | [播放 / 下载](04_episode_211_EU6Fwq7SyZv_stop_outside_success_region.mp4) |
| 730 | 区域外停止 | 66 / 67 | 22.086956 | [播放 / 下载](05_episode_730_8194nk5LbLH_stop_outside_success_region.mp4) |
| 1121 | 区域外停止 | 65 / 66 | 16.370054 | [播放 / 下载](06_episode_1121_TbHJrupSAjP_stop_outside_success_region.mp4) |
| 47 | 区域外停止 | 114 / 115 | 12.255424 | [播放 / 下载](07_episode_47_X7HyMhZNoso_stop_outside_success_region.mp4) |
| 1590 | 区域外停止 | 36 / 37 | 17.927187 | [播放 / 下载](08_episode_1590_Z6MFQCViBuw_stop_outside_success_region.mp4) |

## 已完成的核查与显示限制

- 原始 20 回合的 5 项指标均用原导航网格在 CPU 上独立重算，误差全部为 0。
- 8 段视频全文件解码和帧数核对通过；每段首、中、末帧均经过两次视觉核查。
- 本次发布前再次比对文件 SHA-256，检查全部 MP4 的容器与视频流元数据，并查看每段首帧。未发现私人桌面、账户或本机路径。

扫描纹理可能有空洞，部分初始视角朝向近墙，二维地图在跨高度路线中可能呈现大片白底或边界裁切。回合 433 中近乎原地的前进由保存的动作和位姿支持，不能仅凭相似画面归因为播放器卡顿。录像检查通过表示录像与记录一致，不代表导航成功。

## 来源、引用与使用条件

这些视频用于非商业学术研究，场景影像属于 Matterport3D 数据的衍生成果。使用或再分享相关影像时应保留 [Matterport3D 学术使用协议](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) 链接及来源说明。该协议 §2.2 和 §2.4 限定非商业学术用途；§2.4(b) 要求发布衍生成果时附协议或链接，对实质部分的数据分发另有接受协议和记录要求。本目录只收录这 8 段研究演示，不提供场景、导航网格或模型权重；数据本身需按官方流程申请。

- **场景：Matterport3D。** Angel Chang 等，*Matterport3D: Learning from RGB-D Data in Indoor Environments*，3DV 2017。[项目与引用](https://niessner.github.io/Matterport/)。数据和相关权利保留给原权利人。
- **任务：R2R / VLN-CE。** 使用 `R2R_VLNCE_v1-3` 验证标注。[VLN-CE 数据说明](https://jacobkrantz.github.io/vlnce/data)。
- **仿真：Habitat。** [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) 与 [Habitat-Sim](https://github.com/facebookresearch/habitat-sim)，本次使用 v0.2.4。
- **策略：StreamVLN。** [官方项目](https://github.com/InternRobotics/StreamVLN)，本次固定源码提交 `e48f6ff7e9201d93aae003e8f64b04c00cec13bc`，权重来源和配置见基线报告。

其他第三方组件和本项目许可状态见[第三方说明](../../../THIRD_PARTY.md)。这些视频的公开展示不改变原数据、模型或代码的许可条件。
