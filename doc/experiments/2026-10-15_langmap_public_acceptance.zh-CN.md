# 实验：LangMap 项目接入与公开场景 GPU 验收

[English](2026-10-15_langmap_public_acceptance.md) | 简体中文

## 标识与状态

- 日期：2026-10-15，Asia/Dubai。
- 实验 ID：`LM-I1`；独立运行：`LM-I1-action`、`LM-I1-distance`。
- 分支：`LangMap-Integration`。
- 执行：项目成员在 Madar HPC 提交；整理与源码核对：Codex。
- 分类：`diagnostic`，`modified_config`，所有输出保持 `benchmark=false`、`synthetic=false`。
- 状态：**四任务动作诊断和六任务距离核对完成；正式评分等价性待确认。**
- 审阅状态：草稿；团队审阅者及日期尚未指定。
- 记录性质：配置在运行前已固定；本文于收到运行产物后补写，不作为统计预注册。
- 结构参考：`online-debug` 在 `c312f83` 的 [G1 实验记录](https://github.com/RealWayTrueX/VLM-Navigation/blob/c312f83/doc/experiments/2026-10-10_g1_memory_probe.zh-CN.md)。该分支的实验实现及成绩未迁入本分支。
- 背景：[接入工作日志](../worklogs/2026-10-15-langmap-runtime.zh-CN.md)、[项目运行说明](../../integrations/langmap/RUNTIME.zh-CN.md)。

## 问题与执行前固定的协议

**问题 1：** LangMap 任务能否通过共享项目入口完成真实场景的观测、动作、STOP 和结果记录？

`LangMapDataset → LangMapHabitatBackend → runner → ScriptedPolicy` 在公开场景
`00861-GLAQ4DNUx5U` 上运行。按[四任务配置](../../configs/examples/langmap_public_scripted.json)
选取 instance、region、room、object 的 `_0` 任务，每个任务依次执行
`left, forward, right, forward, stop`。验收条件为四任务全部完成且无技术错误；
初始化、渲染、动作或结果记录失败均应记为接入问题。导航 success 不作为本项通过条件。

**问题 2：** 此前六个距离差异是否来自逐目标查询与多终点查询的区别？

[距离配置](../../configs/examples/langmap_public_distance_audit.json) 固定选择
`region_43`、`room_16`、`room_33`、`object_22`、`object_25`、`object_29`，
均立即 STOP。在相同起点和同一运行网格上比较两种查询，另列标注 `min_dist`
中的最小预存距离。该清单由先前已发现的差异选出，属于定向诊断样本。
若两种运行查询不同，则查询组织方式是需要调查的因素；若相同，仅能排除其对这些样本的解释。

| 协议项 | 固定设置 |
| --- | --- |
| 数据版本 | 标注 revision `b6683a38d5ed441114cd62bc6426948b3d07a53f`；单场景、单目标任务；concise 描述 |
| 场景资产 | 官方公开 HM3D v0.2 示例；几何、navmesh 和语义资产已准备；本项仅使用 RGB |
| 观测 | 480 × 640 RGB PNG，HFOV 120°，相机高度 1.25 m；策略只收到指令与 `rgb_path` |
| 动作 | 前进 0.25 m，左右转 30°；STOP 计一步且不移动 |
| 网格 | 内存重建 Stretch：radius 0.17、height 1.41、max climb 0.10、cell height 0.05 m，max slope 45° |
| 起点 | 保留标注位置和四元数，不做吸附修正 |
| 步数上限 | backend 为 500；动作诊断 runner 为 5，距离诊断 runner 为 1 |
| 种子 | base seed `20261015`；逐回合取紧凑 UTF-8 JSON `[base_seed, episode_id]` 的 SHA-256 前四字节，大端序 |
| 指标 | 最近目标测地距离严格小于 0.25 m；按终点计分；SPL 使用运行时初始距离和三维实测路径长度 |
| 修改范围 | 固定单场景小清单、脚本策略和短步数；没有导航模型、检索、核验器或训练 |

问题 1 与问题 2 使用独立配置及输出目录，不构成方法效果的配对比较。

## 可复现设置

### 代码、环境与身份

- 本地参考提交：`22c1fe237e5512d9422207a297dc8da752db148b`；运行实现引入于 `4ab4633`。
  两次上传 summary 中 dataset、backend、policy 及 worker 的源码哈希一致，且与本地参考源码逐字节匹配。
  运行产物未提供 HPC 完整 Git 提交号，不能据此证明整个 checkout 的身份。
- 固定上游 evaluator：`3f2cd6e37a7f06818f515b480b0e81293a8269af`。
- 原生环境：Python 3.8.20、Habitat-Sim 0.1.7；既有安装记录为 NumPy 1.23.5，上传 summary 未单独报告 NumPy 版本。
- 核心环境：用户个人 Miniconda 的 Python 3.9+；本次上传产物未记录核心 Python 的精确版本。
- 硬件：NVIDIA H200；动作任务资产记录报告 OpenGL 4.6.0、驱动 580.95.05。
- 图形修复：仅向原生 worker 注入系统 GLdispatch、GLX、OpenGL、EGL、GL 和 NVIDIA EGL 库及 vendor JSON，沿用已验证的 EGL 配置。
- 两次配置指纹分别为 `42c6a31db78b7d7696d889dc979759043296694f40e5a60eb417c99def469cca`
  和 `9d41b9fb6de22ca1cc66cad15a3a9f45c2788b2158ce324b6a323d957d887e34`。
  指纹含展开后的环境配置；其他机器复现时可能不同。配置源文件、组件、任务内容和原始证据的完整哈希见[可机读摘要](../analysis/langmap_public_acceptance_2026-10-15.json)。

### 提交与离线分析

预先准备场景及原生环境，在仓库根目录运行。下列命令是使用占位路径的复现步骤；
个人 Miniconda base Python 需为 3.9+。

```bash
export VLN_CORE_PYTHON="$(conda info --base)/bin/python"
export VLN_LANGMAP_RUNTIME_ROOT=/path/to/external/runtime
export VLN_LANGMAP_GL_PRELOAD="/lib64/libGLdispatch.so.0 /lib64/libGLX.so.0 /lib64/libOpenGL.so.0 /lib64/libEGL.so.1 /lib64/libGL.so.1 /lib64/libEGL_nvidia.so.0"
export VLN_LANGMAP_EGL_VENDOR_JSON=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export VLN_LANGMAP_RUN_ID=validate_only

PYTHONPATH=src "$VLN_CORE_PYTHON" -m vln_robot validate \
  --config configs/examples/langmap_public_scripted.json

sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm \
  configs/examples/langmap_public_scripted.json

sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm \
  configs/examples/langmap_public_distance_audit.json
```

两个作业都使用 `--partition=gpu --gres=gpu:1`；资源申请为 8 CPU、32 GB 内存、15 分钟。
每次运行的目录均为外部运行根目录下的 `outputs/public_scripted_<JOB_ID>`，排队期间尚不生成。
确认距离作业的 summary 为 completed、6/6 后，再生成离线报告：

```bash
AUDIT_DIR="$VLN_LANGMAP_RUNTIME_ROOT/outputs/public_scripted_<DISTANCE_JOB_ID>"
"$VLN_CORE_PYTHON" scripts/audit_langmap_distances.py \
  --annotation "$VLN_LANGMAP_RUNTIME_ROOT/data/LangMap/annotations/00861-GLAQ4DNUx5U.json.gz" \
  --episodes "$AUDIT_DIR/episodes.jsonl" \
  --output "$AUDIT_DIR/distance_audit_new.json"
```

离线报告拒绝覆盖已有文件。`validate` 仅检查配置和数据，不能代替 GPU 作业。

### 原始证据索引

| 证据编号 | 已收到的产物 | 用途 |
| --- | --- | --- |
| `LM-I1-E01` | 动作作业 stdout | 配置验证及最终 runner 汇总 |
| `LM-I1-E02` | 动作 summary | 完成状态、覆盖率、计时、组件身份 |
| `LM-I1-E03` | 动作 episodes，4 条 | 动作序列、终止、距离、路径长度及原生资产身份 |
| `LM-I1-E04` | 距离 summary | 六任务覆盖率和完成状态 |
| `LM-I1-E05` | 首次距离审计，5 条 | 保留不完整分析记录，不纳入完整六任务审计结论 |
| `LM-I1-E06` | 重新生成的距离审计，6 条 | 下表的完整距离比较 |

原始文件及来源映射已在本地被 Git 忽略的证据目录归档；公开摘要只包含必要指标、
证据编号和哈希。**原始六任务 episodes、两次项目运行的 PNG 和 native runtime.log 尚未收到。**
因此 `E06` 所记录 episodes 哈希只作来源声明，尚未通过原始文件独立重算。

## 结果与覆盖率

| 运行 | 计划 | 已尝试 | 完成 | 技术错误 | 缺失 | 中断 | runner 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LM-I1-action` | 4 | 4 | 4 | 0 | 0 | 0 | 13.9575 s |
| `LM-I1-distance` | 6 | 6 | 6 | 0 | 0 | 0 | 15.6981 s |

两份 summary 均为 `status=completed`、`coverage=1.0`、`lifecycle_errors=[]`。
GPU 重试历史未报告；离线审计重生成一次。时间直接引用 `summary.elapsed_seconds`，
不包含排队时间，不是模型吞吐或 GPU kernel 耗时；未测峰值显存。
相同任务类别中的样本并非随机抽样，不报告总体 SR 估计或置信区间。

### 四任务动作诊断

| 任务后缀 | 初始测地距离（m） | 终点测地距离（m） | 实测路径（m） | 终止 |
| --- | ---: | ---: | ---: | --- |
| instance_0 | 8.127076 | 7.867183 | 0.441645 | STOP，第 5 步 |
| region_0 | 9.742013 | 10.051354 | 0.500003 | STOP，第 5 步 |
| room_0 | 13.911037 | 13.674946 | 0.500003 | STOP，第 5 步 |
| object_0 | 10.693901 | 10.880449 | 0.500003 | STOP，第 5 步 |

四条记录均包含预定动作序列，原 navmesh 文件均未变化。四条 success/SPL 都为 0；
它们只说明这些固定短动作的终点未进入成功范围，不能作为模型成绩。
summary 中的 `worker_not_started` 是启动前的资产快照；逐回合 `backend_assets.status=recorded`
及原生 renderer 信息才是 worker 已执行的证据。

### 六任务距离核对

| 任务后缀 | 逐目标查询（m） | 分组查询（m） | 标注预存值（m） | 逐目标减标注（m） |
| --- | ---: | ---: | ---: | ---: |
| region_43 | 9.512124 | 9.512124 | 10.485580 | -0.973456 |
| room_16 | 13.640861 | 13.640861 | 17.915960 | -4.275099 |
| room_33 | 11.770398 | 11.770398 | 12.743840 | -0.973442 |
| object_22 | 4.903770 | 4.903770 | 5.047350 | -0.143580 |
| object_25 | 4.408732 | 4.408732 | 8.674320 | -4.265588 |
| object_29 | 6.248648 | 6.248648 | 16.607570 | -10.358922 |

`E06` 与固定六任务清单逐 ID 匹配，无重复；六个 `per_goal_minus_grouped_m` 全为 0，
运行距离均短于标注预存值。标注 SHA-256 与固定发布版一致。
首次报告 `E05` 虽然 `errors=[]`，仍只有五条且缺 `object_29`，不能据此判断六任务审计完成。
重新生成后记录数为六；首次不完整的具体原因未被记录。

## 证据、结论与限制

**已支持的结论。** 共享项目入口在一个真实公开场景中完成了四任务动作链和六任务距离查询；
H200/EGL、双解释器子进程、STOP 与结果记录具备运行证据。六例差异在逐目标查询下仍然存在，
因此查询分组方式无法解释它们。

**尚未支持的结论。** 标注预存距离差异的来源、完整官方评分等价性、全 36 场景可运行性、
语义传感器、多目标序列以及任何模型或方法收益。标注生成时的网格、目标集和软件版本
是待核对因素，本文没有把其中任何一个认定为根因。

**与另一位成员工作的关系。** 本实验提供 LangMap 的数据及模拟器接入；`online-debug`
上的 G1 测试冻结 StreamVLN 的记忆利用度。两项工作的任务集、策略和评分协议不同，
本记录中的小样本结果不能与 G1 的 R2R SR/SPL 直接比较。后续接入 StreamVLN 还需适配
RGB-D 观测；proposal 中的 Qwen/JEPA、检索与核验开关均未在本次运行。

| 下一步 | 负责人 | 完成条件 |
| --- | --- | --- |
| 补齐原始六任务 episodes 与代表 PNG | LangMap 接入成员，显示名待登记 | 重算 episodes 哈希和审计表；视觉复核原始观测 |
| 核对官方评分路径与预存距离生成条件 | LangMap 接入成员 | 相同网格、目标集和起点下，对照固定 evaluator 的结果，记录一致性或有证据的差异解释 |
| 固定后续评估协议与开发数据边界 | 团队共同确认 | 明确任务清单、计分版本、独立开发/留出数据后开展模型评估 |

本阶段的工程接入诊断已完成。正式可比评估仍需以上协议核对；标注 `min_dist`
继续作为审计列，SPL 分母保持运行时重新计算的初始距离。
