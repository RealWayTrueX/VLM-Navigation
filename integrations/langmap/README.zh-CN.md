# LangMap 项目接入

[English](README.md) | 简体中文

状态：单目标读取器和不依赖模型的 `langmap_habitat` backend 已实现。
CPU 测试通过合成原生 worker 验收共享 runner；新的项目 CLI 仍待 GPU 验收。
此前独立脚本已在公开场景通过检查。
工作位于 `LangMap-Integration`，从 `main` 的 `80227d8` 分出，与 `online-debug`
上的 StreamVLN G1 工作独立推进。

## 来源与协议

于 2026-10-15 核对了[官方发布](https://github.com/bo-miao/LangMap)。
[upstream.lock.json](upstream.lock.json) 锁定代码提交
`3f2cd6e37a7f06818f515b480b0e81293a8269af`、数据版本
`b6683a38d5ed441114cd62bc6426948b3d07a53f`，以及源码和标注校验和。
应以此发布为准，不能直接沿用团队早期综述中的 arXiv v1 协议。

| 项目 | 固定版本的单目标实现 |
| --- | --- |
| 数据 | 36 个 HM3D-Sem validation 场景；现有 MP3D 场景不能替代 |
| 层级 | `object`、`room`、`region`、`instance` |
| 覆盖 | 9,420 个原始任务减去官方排除的 106 个，加载 9,314 个 |
| 分层数量 | object 1,460；room 2,289；region 2,687；instance 2,878 |
| 序列 | 另有 720 个多目标序列回合，只计数、不加载 |
| 成功 | 终点到最近目标 viewpoint 的**测地距离 < 0.25 m**；无 viewpoint 时用物体位置 |
| 终止 | `run.py` 无论 STOP、提前终止还是步数上限，都按最终位置计分 |
| 动作 | 前进 0.25 m、转向 30 度、环境上限 500 步 |
| 相机 | 640 × 480 RGB、水平视场 120 度、高度 1.25 m |
| 导航网格 | 在内存中按 Stretch 参数重建：半径 0.17 m、高度 1.41 m；完整设置见锁文件 |

上游 `NavigationGoal.radius=1.0` **不是**成功距离阈值。后续实现 proposal 的停止指标时，
需要分别记录策略提出的错误 STOP 和强制终止。

官方运行环境采用 Habitat 0.1.7 / Python 3.8；现有 StreamVLN 环境采用 Habitat 0.2.4。
两者在同一进程的兼容性尚未建立。通用 `HabitatBackend` 禁止重建 navmesh，且只提供无正式计分的诊断，
因此目前不能用作 LangMap 基准 backend。新 `langmap_habitat` 适配器由核心 Python 3.9+
runner 驱动原生 Python 3.8 worker。见[项目运行命令](RUNTIME.zh-CN.md)，包含公开示例、
脚本策略、Slurm 提交和距离方法核对，不需要模型。

官方发布还增加了 PlaNaVid：Qwen VLM 规划器、视觉记忆与 Uni-NaVid 底层策略组合。
这与 proposal 中直接输出动作的冻结 Qwen 控制器不同；其记忆机制需要纳入后续方法比较。

## 离线使用

标注验证不需要 Habitat、Torch、模型或场景。只下载固定版本的公开标注到忽略目录：

```bash
hf download bo-miao/LangMap --repo-type dataset --revision b6683a38d5ed441114cd62bc6426948b3d07a53f --include "annotations/*" --local-dir .local/langmap/dataset
python scripts/check_langmap.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val --output .local/langmap/preflight.json
```

报告包含逐文件哈希、所选文件是否匹配锁定发布、任务覆盖、官方排除、跳过及过滤任务、
可迁移的选择指纹、有序任务 ID 和场景文件存在性。每次必须使用新的输出路径。
报告和下载的数据保留在本地。

没有场景时，预期输出为 `annotation_status=valid`、`asset_status=missing`、
`runtime_validation=not_run`，不产生导航分数。服务器检查可加 `--require-assets`，
使缺少 geometry 或 semantic text 时返回失败；即便通过，也只说明文件存在，
不代表可渲染、语义名称已转换、navmesh 正确或起点可达。

选择一个试验场景及与 proposal 相关的任务层级：

```bash
python scripts/check_langmap.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val --scenes 00800-TEEsavR23oF --levels region instance --description concise --output .local/langmap/pilot.json
```

`--description concise|detailed` 显式控制描述长度，与层级过滤独立。
这是对上游加载器的一处明确调整：上游在只选择不超过两种层级时会自动切换为详细描述。
`--episode-ids` 可选择精确 ID，不可用任务会报错。多目标序列不会被拆成独立回合，
也不会自动决定开发集或比较集。

读取器已注册为 `dataset=langmap`，构造选项包括 `path`、`scenes_root`、
`navigation_types`、`description`、`scenes` 和 `episode_ids`。
离线检查允许场景根目录暂不存在。目标位置及目标 ID 保留在 `Episode.reference`，
策略收到的 `Task` 只有 ID 和指令。缺少目标或描述引用时明确报错，不编造替代指令；
按上游规则跳过的无效姿态或无目标任务会记录原因。

## 验证与交接

合成单元测试覆盖四类指令模板、描述控制、目标 viewpoint 与回退、排除清单、
无效数据、显式选择、路径边界、组件构造及预检查失败行为：

```bash
python -m unittest discover -s tests -p test_langmap.py -v
python -m unittest discover -s tests -p test_langmap_runtime.py -v
python -m unittest discover -s tests -p test_langmap_tools.py -v
```

对照验证需要单独获取官方源码并检出固定提交，提供其中的
`VLN_CE/habitat_extensions/task.py`：

```bash
python integrations/langmap/scripts/verify_loader_parity.py --upstream-loader .local/langmap/official/VLN_CE/habitat_extensions/task.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val
python integrations/langmap/scripts/verify_loader_parity.py --upstream-loader .local/langmap/official/VLN_CE/habitat_extensions/task.py --annotations-dir .local/langmap/dataset/annotations --scenes-root .local/langmap/hm3d/val --description detailed
```

harness 先检查官方加载器哈希，再用替代记录类与 registry 执行其数据集类。
两种描述版本均在全部 9,314 个任务上通过指令、场景、起点姿态、目标、目标 ID 和层级对照。
这证明标注转换一致，不证明 Habitat 执行或计分等价。

此前公开示例的独立验收覆盖 226/226 个可导航起点和可达任务、四个脚本动作代表任务，
以及 instance 动作前后两帧复核。这与新注册 backend 的证据分别记录。
下一步是在已准备好的场景上运行[项目脚本配置](RUNTIME.zh-CN.md)，并核对六项距离差异。
语义名称转换及语义传感器仍未验收。
调整提示或检索前固定分离的开发集与比较集清单。多目标序列需要另外实现跨子任务状态保持。

见[工作主题](../../doc/workstreams/langmap_integration/README.zh-CN.md)及
[验证日志](../../doc/worklogs/2026-10-15-langmap-integration.zh-CN.md)。

源码上下文及任务排除清单见[上游许可](UPSTREAM_LICENSE.txt)。标注采用 CC BY-NC 4.0；
HM3D/HM3D-Sem 和模型资产另有条款。真实标注、场景、模型和原始报告不加入 Git。
