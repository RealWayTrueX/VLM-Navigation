# R2R 场景与计分协议验收

## 标识与状态

- 作者：Codex。
- 日期：2026-09-16，Australia/Brisbane。
- 分类：`diagnostic`；检查正式任务的场景、起点和传感器，不执行导航策略。
- 状态：协议源码、11 场景全部 1839 起点及正式单回合轨迹/视频核查通过；固定 20 回合评估进行中。
- 工作主题：[导航基线](../workstreams/navigation_baseline/README.md)。
- 审阅状态：待团队审阅。

## 固定协议及源码核对

目标任务为 `R2R_VLNCE_v1-3 / val_unseen`。首个预先固定的回合为
`1460`，场景为 `2azQ1b91cZZ`。从受控运行目录读取原有 manifest，
不因结果更改回合选择。标注 SHA256 为
`d173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8`。

| 项目 | 已核对的行为 |
| --- | --- |
| 正式成功 | 已执行 STOP，且最终目标测地距离严格小于 3.0 m |
| 等于 3.0 m | 不满足成功条件 |
| STOP | 设置任务停止标志并返回当前位置观测；不移动机器人 |
| Oracle success | 轨迹曾出现目标测地距离严格小于 3.0 m；不要求当时 STOP |
| DistanceToGoal | `POINT` 配置下使用到目标点的测地距离，不是欧氏距离 |
| 动作 | 前进 0.25 m，左右转 15° |
| 相机 | RGB/depth 均为 640 × 480，HFOV 79°，相机高度 1.25 m |
| 终止上限 | 正式配置为 500 步 |
| 模型观测 | RGB、depth、GPS/compass 及高度派生的相机位姿、相机内参 |

依据锁定 [Habitat-Lab v0.2.4 的导航任务实现](https://github.com/facebookresearch/habitat-lab/blob/v0.2.4/habitat-lab/habitat/tasks/nav/nav.py)，
`Success.update_metric` 同时检查停止标志和严格距离比较；
`StopAction.step` 不执行运动；`DistanceToGoal` 调用测地距离计算。
StreamVLN 的 `OracleSuccess` 注释写成了 `<=`，但锁定实现实际执行
`d < 3.0`，本验收和后续解释以实现为准。

StreamVLN 输入处理保持原有顺序：归一化 depth 经原过滤函数处理后恢复
米制深度，再按上游图像预处理进入模型。GPS/compass 和高度构成相机位姿。
目标点、reference path、oracle 路径用于任务计分或显示，没有新增到模型输入。

## 场景验收方式

脚本：[check_mp3d_scene.py](../../scripts/check_mp3d_scene.py)。

1. 核对 manifest 数量、回合身份及标注哈希。
2. 仅访问 manifest 指定的本地 GLB 和原配 navmesh；核对 GLB 容器头和文件长度。
3. 通过实际 Habitat Env 加载任务，保持官方起点与朝向。
4. 检查起点可导航、起点未被替换、传感器和初始计分值有限。
5. 检查真实 NVIDIA EGL 上下文与配置要求的物理 GPU。
6. 保存原始观测、文件哈希及报告，并比较验收前后的 navmesh 哈希。

不下载数据、不生成替代 navmesh、不加载模型。原始场景、观测和完整日志
仅保存于受控运行目录；公开仓库只保留代码与本摘要。

```bash
source scripts/activate.sh
CUDA_VISIBLE_DEVICES=1 python scripts/check_mp3d_scene.py \
  --runtime-root "$VLN_RUNTIME_ROOT" \
  --manifest "$VLN_RUNTIME_ROOT/configs/manifests/1.json" \
  --gpu-device-id 0 --expected-physical-gpu 1 \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/mp3d_scene_one_check"
```

## 首场景实测结果

`outputs/mp3d_scene_one_check/report.json` 记录了真实执行结果：

| 检查 | 结果 |
| --- | --- |
| 官方回合与场景 | `1460 / 2azQ1b91cZZ` |
| 原配 navmesh | 加载成功；检查前后 SHA256 相同 |
| 原始起点 | 未修改；`is_navigable=True`；到网格最近点的距离为 0 m |
| 初始目标测地距离 | 5.3725433349609375 m |
| 传感器 | RGB `(480,640,3)`、depth `(480,640,1)`、GPS `(2,)`、compass `(1,)`，全部数值有限 |
| 图像检查 | 原始 RGB 首帧已查看，可辨认有纹理的室内场景；RGB 像素标准差 54.75 |
| 渲染设备 | NVIDIA EGL 1.5 / RTX 4090，实测物理 GPU 1 |
| 总验收耗时 | 5.085 s；完成后进程退出并释放 GPU |

起点可导航判断沿用 Habitat-Sim 默认 `max_y_delta=0.5 m`；报告另外记录每个
起点的三轴网格偏差与精确距离，不能把这个容差解释为强制贴地或位置修正。
只读计算最近网格点用于诊断，从未用它替换官方起点。

## 已完成轨迹的独立核查

[audit_r2r_trace.py](../../scripts/audit_r2r_trace.py) 在正式运行退出后，要求
完整有效覆盖和两个退出码均为 0。它只加载原配 navmesh 的 CPU PathFinder，
按保存的实际位置重算测地距离、Oracle、STOP 成功及 SPL，并比对生成文本、
完整动作队列、每步轨迹和回合汇总。navmesh SHA256 必须匹配运行身份记录。
恢复运行时按首次生成边界分段，保留历史失败段，只接受与完成记录严格相符的
轨迹；身份串线、缺边界、完成后出现未完成尝试或非等价多解均报错。
计算复现 Habitat-Lab 的位置更新容差和 float32 步长；比较误差保存到运行数据盘。

可选视频检查只解码已存在的 MP4，核对帧数为执行步数加初始帧，抽取首、中、
末帧供查看。显示图中的目标与地图不进入模型输入。

首个正式回合 `r2r_one_20260916 / 1460` 已完成，两个退出码均为 0。
`outputs/r2r_one_20260916_audit/report.json` 与 `visual_review.json` 记录：

| 检查 | 实测 |
| --- | --- |
| 终止与动作 | 56 步，最后执行 STOP；14 次生成，无无效输出 |
| 正式指标 | Success 1；SPL 0.6714902053970067；终点测地距离 2.2606375217437744 m |
| Oracle | Success 1；最小目标测地距离 0.23507310450077057 m |
| CPU 独立重算 | 上述五项指标与保存结果的绝对误差全部为 0 |
| 实际路径长度 | 用于 Habitat SPL 的累积长度 8.000925838947296 m |
| 原始位姿与动作记录 | 官方起点一致；56 条动作及14条生成记录与完整动作队列、回合轨迹一致 |
| 原始视频 | H.264，1456 × 480（RGB 与地图组合），6 fps，57 帧，9.5 s；全部解码通过 |
| 首中末帧 | 已查看帧 0 / 28 / 56，起点、楼梯上的移动视角、终止字幕与轨迹吻合 |

导航成功使用官方 STOP 与严格 3 m 判据；不能由该结果断言准确停在指令
指定的某一级台阶。播放速度 6 fps 不是模型真实推理速度。单回合成功也不是
完整 val_unseen 性能估计。后续正式集合核查完成后继续补充证据。

## 全部 1839 个起点验收

`outputs/mp3d_all_starts_check/report.json` 记录了全量验收：11 个场景、1839 个
起点全部通过，耗时 43.101 s，实测物理 GPU 0 / NVIDIA EGL。所有原始起点未改，
均可导航；RGB/depth/GPS/compass 及初始任务指标全部有限。初始目标测地距离
范围为 3.849664–21.044659 m，没有不可达目标。

15 个起点的最近网格点存在仅浮点精度级别的差异，最大距离为
`4.214685e-8 m`；报告保留三轴偏差。原配 navmesh 前后 SHA256 一致，并在本次
预检中设置了内存重建拒绝保护，未触发任何重建。进程已退出并释放 GPU。

每场景仅保存一组原始观测，11 张 RGB 已实际查看。9 张显示室内结构或家具；
`X7HyMhZNoso / 46` 和 `TbHJrupSAjP / 4` 的官方起始视角主要面向近处低纹理
表面，米制深度分别约 0.539–0.551 m 和 0.446–1.266 m，数据有限、位置可导航。
未为了获得更清楚的画面修改起点。图像外观仅每场景抽查一次，数值检查覆盖全部起点。
