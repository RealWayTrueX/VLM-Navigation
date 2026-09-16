# 第三方来源与许可状态

本仓库不捆绑 StreamVLN 或 Habitat 的完整上游源码目录、模型权重、场景或任务数据。需要这些依赖时，从官方来源按相应条件单独获取。依赖代码的许可不会自动覆盖模型或数据。

`integrations/streamvln/` 包含接入脚本与适配补丁；补丁包含上游代码上下文，不应当作完全不含第三方内容。公开分享这些片段的许可范围仍需随来源一起核对，不能因只分发 diff 而推定已经获得授权。

## 核查过的来源

| 组件 | 核查版本 | 官方来源与核查结论 |
| --- | --- | --- |
| StreamVLN | `e48f6ff7e9201d93aae003e8f64b04c00cec13bc` | [官方源码快照](https://github.com/InternRobotics/StreamVLN/tree/e48f6ff7e9201d93aae003e8f64b04c00cec13bc)。该提交的完整文件树未检出文件名含 LICENSE、COPYING 或 NOTICE 的文件；这不足以确认整套源码的再分发许可。 |
| Habitat-Lab / habitat-baselines | v0.2.4，`1639e1ae732ba1e84199a1a04b79c7243c3f8586` | 已读该快照的根 [LICENSE](https://github.com/facebookresearch/habitat-lab/blob/1639e1ae732ba1e84199a1a04b79c7243c3f8586/LICENSE)，声明为 MIT。 |
| Habitat-Sim | v0.2.4，`f179b584bcd713c5a2a998132211e2cae881d6d1` | [官方版本](https://github.com/facebookresearch/habitat-sim/tree/f179b584bcd713c5a2a998132211e2cae881d6d1)对应标签已核对；该版本的 [LICENSE](https://github.com/facebookresearch/habitat-sim/blob/f179b584bcd713c5a2a998132211e2cae881d6d1/LICENSE)与核查过的发行包元数据均声明为 MIT。 |
| StreamVLN Benchmark 权重 | v1_3；具体 revision 随实验记录固定 | 从 [StreamVLN 官方说明](https://github.com/InternRobotics/StreamVLN)指向的模型页获取；不随本仓库分发。模型卡与配套文件仍需单独核对。 |
| SigLIP 视觉塔 | 具体 revision 随实验记录固定 | [Google 官方模型页](https://huggingface.co/google/siglip-so400m-patch14-384)。权重与配套文件单独获取，不因依赖库许可而推定分享范围。 |
| R2R-CE 任务标注 | R2R_VLNCE_v1-3 | [VLN-CE 官方数据说明](https://jacobkrantz.github.io/vlnce/data)。本仓库不附带真实标注或训练轨迹。 |
| Matterport3D 场景 | 按任务实际需求获取 | 使用 [Matterport3D 官方页面](https://niessner.github.io/Matterport/)规定的访问流程；不附带场景、导航文件或绕过访问限制的下载入口。 |

以上是对指定快照的核查，不代表所有后续版本或其中每项第三方组件均采用相同条件。引用依赖的文件时，还要保留该文件及其来源要求的说明。

## 本项目的公开许可

### 研究演示影像

[8 段导航演示](doc/demos/2026-09-16/README.md)是 StreamVLN 在 Habitat 中运行的
Matterport3D 场景可视化，来源为固定 20 回合验收阶段。该目录附原始视频的字节校验值、
逐条结果、来源和 [Matterport3D 学术使用协议](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf)。
这是有限研究演示的发布，影像的使用条件仍受原协议约束；公开展示不授予模型权重、
原始场景或上游代码的再分发许可。详见视频目录的来源与使用说明。

### 仓库代码

本项目自身的公开许可选择尚待团队决定，当前不自动添加 MIT、Apache 或其他 LICENSE，也不将“可公开浏览”写成“已经获得开源授权”。第三方来源列表和安装指引不替代许可确认。

如果后续需要复制、修改后分发第三方源码，或公开模型、数据及运行产物，应先核对对应内容的明确授权和分享范围，再保留必要的来源、版权与许可说明。StreamVLN 指定快照的许可缺失不能用本项目新建 LICENSE 补足。
