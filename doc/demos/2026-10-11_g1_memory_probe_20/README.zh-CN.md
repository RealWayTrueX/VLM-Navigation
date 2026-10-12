# G1 记忆探针并排视频（20 回合阶段）

[English](README.md) | 简体中文

本目录收录 G1 诊断性 20 回合阶段的 6 段并排录像。左列是冻结的上游 `uniform` 记忆规则，中列是 `none`，右列是 `foreign`。每帧下方的缩略图带显示模型在每 32 步会话边界实际收到的 8 帧记忆；它只用于展示，不进入模型。

视频来自 `g1_20_uniform`、`g1_20_none` 与 `g1_20_foreign`。四个 20 回合运行均为 20/20 有效完成，技术错误尝试为 0。20 回合配对结果只是低功效的初步观察：`none` 的 SR 从 35% 变为 15%，`oracle` 从 35% 变为 50%，`foreign` 仍为 35%；三者的逐回合 bootstrap SR 区间都包含 0。必须等待 1,839 回合全量结果后，才能形成 G1 结论或决定后续方法路线。

## 视频

| 排名 | 场景 | 回合 | 源帧数（`uniform`、`none`、`foreign`） | 视频 |
| ---: | --- | ---: | --- | --- |
| 1 | `2azQ1b91cZZ` | 495 | 46、501、59 | [播放 / 下载](01_2azQ1b91cZZ_ep495_uniform_vs_none_vs_foreign.mp4) |
| 2 | `QUCTc6BB5sX` | 1421 | 103、501、38 | [播放 / 下载](02_QUCTc6BB5sX_ep1421_uniform_vs_none_vs_foreign.mp4) |
| 3 | `oLBMNvg9in8` | 1736 | 56、501、54 | [播放 / 下载](03_oLBMNvg9in8_ep1736_uniform_vs_none_vs_foreign.mp4) |
| 4 | `x8F5xyUWy9e` | 555 | 35、501、36 | [播放 / 下载](04_x8F5xyUWy9e_ep555_uniform_vs_none_vs_foreign.mp4) |
| 5 | `zsNo4HB9uLZ` | 367 | 47、161、39 | [播放 / 下载](05_zsNo4HB9uLZ_ep367_uniform_vs_none_vs_foreign.mp4) |
| 6 | `zsNo4HB9uLZ` | 53 | 84、501、36 | [播放 / 下载](06_zsNo4HB9uLZ_ep53_uniform_vs_none_vs_foreign.mp4) |

排序优先考虑成功翻转、结果类别变化，以及记忆进入后的最早动作分歧。较短录像会保持末帧，直到最长一列结束。播放速度为 6 fps，不是真实推理速度。

## 证据与限制

- 所有源视频和合成视频都通过 FFmpeg 全文件解码；复核联系表覆盖每段视频的首帧、中间帧和末帧。
- 视频复核后按原字节复制，大小与 SHA-256 见 [manifest.json](manifest.json)。
- `foreign` 与 `oracle` 使用参考路径信息，只能作为诊断干预，不能当作可部署导航方法。
- 地图、目标标记、结果覆盖层和记忆缩略图带都是事后展示；策略只收到已记录的模型输入。
- 20 回合是固定工程子集，不能作为无偏性能估计。

详见[中英双语 HTML 报告](../../analysis/g1_memory_probe_20.html)、[公开分析 JSON](../../analysis/g1_memory_probe_20.json)与[预先固定的 G1 协议](../../experiments/2026-10-10_g1_memory_probe.zh-CN.md)。

这些录像来自 Matterport3D 场景的衍生成果，继续受 [Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) 约束，仅用于非商业学术研究；目录不包含场景、导航网格、模型权重或源数据集。
