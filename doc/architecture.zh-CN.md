# 架构与执行边界

[English](architecture.md) | 简体中文

项目将任务读取、环境执行、策略和结果记录拆成独立组件。核心代码位于 `src/vln_robot`；统一入口的形状为：

```bash
python -m vln_robot run --config <配置文件.json> --output-dir <输出目录>
```

尖括号是需要替换的占位符。JSON 字段和可运行示例以仓库配置与 CLI 帮助为准。本页描述职责，不表示每一种组件组合均已通过运行测试。

安装核心包后，仓库内的二维诊断配置可按以下入口运行，使用新的输出目录保存本次证据：

```bash
python -m vln_robot run --config configs/examples/grid_routes.json --output-dir outputs/grid_routes_diagnostic
```

这是配置与命令示例，不是通过记录。首次安装与其他运行入口见仓库 README；正式评估见[固定 StreamVLN 接入说明](../integrations/streamvln/README.zh-CN.md)。

## 执行流程

```mermaid
flowchart TD
    A[CLI 与 JSON 配置] --> B[运行协调器]
    C[dataset: json / r2r / langmap] -->|任务、起点、指令| B
    B -->|初始化回合| D[backend: grid / habitat / langmap_habitat]
    D -->|新观测| B
    B -->|指令与允许的观测| E[policy: scripted / streamvln]
    E -->|动作| B
    B -->|执行动作| D
    D -->|状态与终止信息| F[结果记录与指标]
    B --> F
    G[legacy 正式 R2R 入口] -->|桥接既有评估流程| H[既有 Habitat 与 StreamVLN evaluator]
    H --> F
```

图中的循环需要实际执行动作并重新观察。配置文件、导入成功或单次模型输出都不能单独证明闭环可运行。

## 组件职责

| 组件 | 职责 | 验证时要检查 |
| --- | --- | --- |
| `dataset=json` | 读取项目定义的 JSON 任务 | 必需字段、ID 唯一性、任务坐标与 backend 是否匹配 |
| `dataset=r2r` | 读取 R2R-CE 任务 | 数据版本、split、清单、起点朝向与场景文件 |
| `dataset=langmap` | 读取 HM3D LangMap 单目标标注 | 显式描述长度、viewpoint 目标、官方排除项 |
| `backend=grid` | 纯 Python 的二维网格动作与状态变化 | 移动、转向、障碍、终止是否符合配置 |
| `backend=habitat` | 三维场景、传感器和仿真动作 | 场景加载、实际渲染、动作后的观测变化 |
| `backend=langmap_habitat` | 通过独立 Python 3.8 / Habitat-Sim worker 执行 LangMap | RGB PNG 观测、生命周期、Stretch 网格及逐目标距离；新 GPU 入口待验收 |
| `policy=scripted` | 按明确规则或动作序列执行 | 行为可解释，适合排查接口和环境问题 |
| `policy=streamvln` | 调用 StreamVLN 导航模型 | 权重与 tokenizer、观测预处理、历史状态和动作解析 |
| 运行协调器 | 连接组件，管理回合和输出 | 错误分类、停止条件、输出目录与恢复行为 |

`grid` 是实际执行二维动作的诊断环境；它不提供三维导航性能证据。`scripted` 也不证明语言理解或模型决策能力。

## 核心接口

接口定义见 [`contracts.py`](../src/vln_robot/contracts.py)：`Dataset.load()` 提供 `Episode`；`Backend.reset()/step()` 产生 `Observation` 与 `Transition`；`Policy.reset()/act()` 接受任务与观测并输出 `Action`。

`Episode` 可以携带起点和评估参考信息。传给策略的 `Task` 只包含回合 ID 与指令，不携带场景 ID 或答案信息。新增策略时保持这一边界，不能为方便实现而把整份 Episode 送入模型。

### 配置和任务路径

配置中的 `${ENV_VAR}` 从本机环境读取，缺失变量会报错。
组件 `options` 下的 `path`、`paths`、`*_path`、`*_paths`、`*_dir`、`*_root` 相对路径以配置文件目录为基准，URI 保持原样。
JSON 任务中的逻辑场景 ID 可以由后端解析；带路径分隔符或场景文件扩展名的相对 `scene_id` 以任务 JSON 所在目录为基准。
R2R 任务含相对 `scene_id` 时必须显式提供 `scenes_root`；相对场景路径不得越出该目录。

LangMap 同样要求显式指定 HM3D validation 场景根目录。离线读取器不代表通用 Habitat
backend 已能对 LangMap 计分：固定版本的官方 evaluator 会重建 Stretch navmesh，
而此 backend 保留原始网格。见[独立接入说明](../integrations/langmap/README.zh-CN.md)。

新 `langmap_habitat` backend 使用独立运行环境，仅暴露 `rgb_path` 传感器观测。
评估目标保留在 worker，指标和 backend 状态由 runner 记录，不传给策略。
核心 Python 保持 3.9+，不依赖原生模拟器。
绝对场景路径可以不提供根目录。读取成功不表示场景存在或正式计分协议已验证。

### 观测和动作约定

通用 `Observation.sensors` 是字典，各策略需明确自己接受的字段。当前 StreamVLN 适配要求：

| 字段 | 含义 |
| --- | --- |
| `rgb` | H×W×3、uint8 的真实彩色观测 |
| `depth_m` | H×W、以米为单位的深度；适配器按上游顺序归一化、过滤和预处理 |
| `gps`、`compass` | 与 Habitat-Lab 相同约定的回合相对平面位置和偏航角（弧度） |
| `height`、`camera_height` | 相对起点高度差、相机安装高度（米） |
| `intrinsic` | 4×4 相机内参矩阵 |
| `depth_min_m`、`depth_max_m` | 深度归一化范围 |
| `forward_step_m`、`turn_angle_deg` | 每次前进和转向的实际动作尺度 |

StreamVLN 的原指令模板固定为前进 0.25 米、转向 15 度，新策略适配器会检查这个尺度。
Grid 的动作是前进一格和转向 90 度，提供的是不同观测，不能直接与 StreamVLN 组合。
接入真实机器人或其他模拟器时，需要实现相应传感器转换与动作执行；仅修改组件名称不会自动完成这一步。

`reset()` 的观测编号必须为 0，每次 `step()`（包括 STOP）递增 1，运行器会校验。
可选 `Backend.end_episode(reason)` 在回合结束时收到通知；正常结束先通知再读取指标，
运行器自己的步数上限和人工中断也会通知后端。内置后端保留结束后的指标，并拒绝继续执行动作。

### 记录和恢复

通用运行器保存 `config.json`、`provenance.json`、`events.jsonl`、`episodes.jsonl` 和 `summary.json`。
记录包含组件来源、配置指纹、稳定回合种子、观测摘要、动作、技术异常和覆盖率。
可选组件 `asset_provenance` 字典或无参方法提供资产内容身份；未提供时明确标为 `not_reported`。
`component_assets` 保存初始化时的报告，每个回合的 `backend_assets` 保存 reset 后的场景身份。
Habitat 记录 geometry 与原 navmesh 的 SHA256；StreamVLN 记录本地模型目录及可解析视觉缓存的文件哈希。
Habitat 接入还会阻止模拟器自动重建内存中的 navmesh；原网格损坏、缺失或与 agent 尺寸不兼容时直接报错。
这些是磁盘文件记录，不是内存张量证明；目录外依赖、远程未解析缓存等边界写在各项 `scope/status` 中。
配置指纹仍只覆盖配置，不能替代数据、源码和资产内容身份。运行期间应保持资产不变。
当前通用运行器按顺序执行并拒绝复用输出目录，尚未提供多 GPU 调度和断点恢复；固定基线入口保留原有多卡与恢复工程。
默认技术错误可继续下一个回合；GPU 模型样例启用 `fail_fast`，发生技术错误即停止本次诊断。
人工中断会保留已完成记录，将当前回合与汇总标为 `interrupted`，关闭资源并以退出码 130 结束。
中断回合不计为技术错误或导航失败；这也不代表运行器已支持恢复。

## 正式基准与桥接

正式 R2R-CE 评估保留既有入口桥接。新接口只有在任务清单、观测、提示、动作解析、随机性和计分规则经过对照后，才能宣称与既有评估协议等价。CLI 接口统一不等于实验协议已经统一。

StreamVLN 评估入口构造并传递 RGB、depth、GPS/compass 派生位姿及相机内参。
但当前锁定模型的 `encode_rgbd` 视觉特征计算只使用 RGB；depth、pose 和 intrinsics
没有进入该函数的实际计算路径。输入签名不能证明已实现几何融合，后续替换模型时需重新核查。
目标、参考路径和 oracle 信息只用于任务管理或评估，不应新增到策略输入。

当前 StreamVLN 策略复用上游 evaluator 的预处理辅助方法，构造策略时仍需要完整 Habitat 运行环境。
它还会修改进程的上游模块搜索路径与离线环境设置，适合放在专用工作进程中；
未来脱离 Habitat 或在同一进程混用不同上游版本前，需拆出独立推理辅助层。

更换 backend、传感器、回合步数或动作规则时，在[实验记录](experiments/TEMPLATE.zh-CN.md)中写清改动；影响长期接口的选择另记[设计决策](decisions/TEMPLATE.zh-CN.md)。
