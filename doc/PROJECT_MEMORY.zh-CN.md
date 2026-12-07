# 项目记忆：给人和 agent 的完整交接手册

[English](PROJECT_MEMORY.md) | 简体中文

- 最后更新：2026-11-01
- 这份文件是什么：VLM-Navigation 项目的"全景说明书"。新成员或新接手的 agent 读完它，应该不用再翻聊天记录就能知道项目在做什么、为什么这么做、做到了哪一步、哪些数字可信、接下来该干什么。
- 数值以链接到的实验记录为准；本文只转述，不新增实验。所有涉及的运行都在仓库里有去敏后的记录，原始日志留在服务器的外部运行目录。
- 维护规则：每完成一个阶段，在文末"交接日志"追加一条；改动了结论或计划时同步修改对应章节。中英两版必须同步。

## 0. 怎么读这份文件

| 你有多少时间 | 读哪些 |
| --- | --- |
| 10 分钟 | 第 1 节（一页纸摘要）、第 7 节（当前结论与计划）、第 9 节（下一步清单） |
| 1 小时 | 再加第 2 节（任务与模型的白话解释）、第 6 节（每个实验的详细解读）、第 8 节（规矩） |
| 要动手跑实验 | 第 5 节（代码地图）、第 9 节、第 11 节（怎么跑）、第 12 节（术语表）、第 13 节（FAQ） |

## 1. 一页纸摘要

**项目是什么。** 一个课程项目，目标是扩展成 CVPR 投稿。研究问题是：如何让真实感室内仿真中的机器人根据一条自然语言指令到达目标并自行停下。基础模型是开源 StreamVLN 视频语言模型；项目现在覆盖冻结模型诊断、免训练控制模块、HPC 可复现性，以及一轮受控的 DAgger+LoRA 训练。

**已经做成的事（按时间）。**

1. 2026-09-16：在两张 RTX 4090 上复现官方 StreamVLN 基线，完成全部 1,839 个 R2R-CE `val_unseen` 回合，SR 56.28%、SPL 0.5005，无技术错误，独立重算通过。
2. 2026-09-17：完成基线全部 804 个失败回合分类。多数回合从未到达目标邻域；停止策略直接可修复的理论上限约为 +7.6 个百分点。
3. 2026-10-10 至 10-14：完成第一轮 G1 记忆反事实实验。StreamVLN 会读取记忆内容和顺序，但删除记忆的大部分损失来自格式缺失导致的 STOP 行为；用参考路径重选自身帧没有有效余量。
4. 2026-10-27 至 10-29：把固定评测器迁移到 Madar H200/Slurm。H200 基线 SR 56.39%，在预注册的 ±2 个百分点范围内与 4090 等价；八种记忆模式和文本臂均已完成。
5. 2026-10-28 至 10-31：完成停止核验、JEPA/最近关键帧证据、隐藏状态探针、碰撞恢复、开局环视和镜像集成实验。最终的探针门控+碰撞恢复+镜像系统 SR 59.87%，比 M1 提高 3.48 个点；JEPA 检索本身没有测出收益。
6. 2026-10-31 至 11-01：完成一轮 R2R 训练集 DAgger 和只训练语言模型的 LoRA 微调。微调导航模型 SR 59.43%；叠加最终控制模块后 SR 62.26%，比 M1 提高 5.87 个点。

**当前状态。** 分支已经有完整、可复现的 H200 实验记录和第一轮训练结果。最强证据都在同一批 1,839 个 `val_unseen` 回合上做了配对，但模块选择和最终比较使用了这批已被逐回合检查过的划分；在把收益视为一般规律前，还需要独立场景、第二个检查点、多训练种子和受限解码验证。

**分支。** `main` 仍是稳定基线，2026-10-25 起还包含 ADR 0002（PR #3）和 LangMap 接入（PR #4）；`hpc-madar` 包含完整 HPC、控制模块和 DAgger-LoRA 结果，正在审阅，准备合并进 `main`；`online-debug` 是早期 G1 工作的来源历史，已合入 `hpc-madar`。

## 2. 这个项目在做什么（白话版）

### 2.1 任务：连续环境视觉语言导航（VLN-CE）

一个"回合"（episode）就是一次导航任务：

1. 机器人被放在一栋真实扫描的房子（Matterport3D 场景）里的指定起点和朝向。
2. 它拿到一句英文指令，例如 "Walk past the couch, go up the stairs and stop at the second door on the left."
3. 每一步它看到一张 640 × 480 的第一人称 RGB 图（水平视场 79°，相机高 1.25 m），然后从 4 个动作里选一个：**前进 0.25 m、左转 15°、右转 15°、STOP**。
4. 执行动作后得到新的画面，如此循环，直到它自己输出 STOP，或者走满 **500 步**被强制结束。

**成功的判定**非常机械：机器人执行 STOP 的那一刻，它和目标点的**测地距离**（沿可行走区域的最短路径长度，不是直线）**严格小于 3 米**，才算成功。走到了 3 米内但没停、或者停在 3.01 米处，都算失败。

常用指标：

| 指标 | 含义 | 本项目基线值 |
| --- | --- | --- |
| SR（Success Rate） | 成功回合占比 | 56.28% |
| SPL | 成功回合按"最短路径 ÷ 实际走的路径"加权，走得绕会被扣分 | 0.5005 |
| OSR / Oracle SR | 轨迹上**任何时刻**曾经进入过 3 米内的回合占比，不管最后停没停 | 63.89% |
| 超时率 / limit-hit | 跑满 500 步从未发 STOP 的回合占比 | 4.46% |
| 停止者内 SR | 只看发出了 STOP 的回合，其中成功的比例 | 58.9% |
| 强制停止 SR | 把跑满 500 步的回合按它最后站的位置计分（好像被强制 STOP），再算 SR | 56.4% |

后三项是本项目在 G1 阶段新增的报告口径，文献里几乎没有人报。

### 2.2 基准数据：R2R-CE `val_unseen`

- 数据版本 `R2R_VLNCE_v1-3`，`val_unseen` 划分：**1,839 个回合**，分布在 **11 个** Matterport3D（MP3D）房子里。这些房子在训练集里没出现过，所以叫 unseen。
- MP3D 场景文件需要向官方申请授权才能下载（团队已获得，11 个场景及原配导航网格 navmesh 已校验）。场景、权重、原始日志都不进 Git。
- 11 个场景的回合数很不均匀（从 18 到 300），所以"按场景聚类"的置信区间会很宽。这是统计上的固有限制。
- 重要约束：`val_unseen` 已经被我们逐回合分析过，不能再当作"没看过的最终测试集"来调方法。方法开发必须用 train split 或独立开发集。

### 2.3 模型：StreamVLN 是怎么工作的

StreamVLN（InternRobotics，上游提交 `e48f6ff`，checkpoint v1-3）是一个约 **80 亿参数**的视频语言模型：SigLIP 视觉编码器 + Qwen2-7B 语言模型（基于 LLaVA-Video-7B）。权重名里的 `qwen_1_5` 容易误导，它**不是** 1.5B 模型。

它的推理方式（这是理解 G1 的关键，已在源码里逐行核实）：

```mermaid
flowchart LR
    subgraph 会话1[会话 1：第 0–31 步]
        I1[指令 + 当前画面] --> M1[模型] --> A1[最多 4 个动作一组]
    end
    subgraph 会话2[会话 2：第 32–63 步]
        MEM2["8 帧记忆<br/>（从第 0–31 步的画面里均匀抽 8 张）<br/>+ 一句话：These are your historical observations"] --> M2[模型]
        I2[指令 + 当前画面] --> M2 --> A2[动作]
    end
    subgraph 会话3[会话 3：第 64–95 步 …]
        MEM3["8 帧记忆<br/>（从第 0–63 步均匀抽 8 张）"] --> M3[模型]
    end
    A1 --> 会话2 --> 会话3
```

- 模型每生成一次，输出 1 到 4 个动作（一个"动作块"）。
- **每 32 个动作重置一次 KV cache**，开始一个新"会话"。
- 新会话的第一次生成会拿到 **8 帧记忆**：从此前所有画面里按固定步长（`会话起始步 ÷ 8`）均匀抽 8 张，每张压成 196 个 token，只用 RGB（深度、位姿、内参虽然传了进去，但固定版本的 `encode_rgbd` 根本不用它们）。
- 第 0–31 步**没有任何记忆**。所以记忆只在第 32、64、96…… 步进入模型。这意味着：任何只改记忆的干预，前 32 步的动作必须和基线完全一样，否则说明有复跑噪声。这被我们当作每次实验的"确定性对照"。
- 训练代码里，"非起始的会话窗口"**永远**带 8 帧记忆和那句话；"没有记忆的非起始窗口"在训练中从没出现过。这是后面解释 `none` 模式崩溃的根源。

### 2.4 研究目标的演变

- **课程 proposal（2026-09-18）**：《Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification》。想法是冻结 VLM 控制器 + 冻结 V-JEPA 2.1 做视觉记忆 + 把指令拆成 checklist + 一个 STOP 闸门。
- **综述后的修正（10-10）**：零样本 Qwen2.5-VL-7B 当控制器在 R2R-CE 上只有 SR 23 左右，离 56 太远，所以改为：StreamVLN 当控制器，Qwen2.5-VL-7B 当旁路"裁判"（只在 STOP 时被调用）。
- **G1 后的叙事（10-14）**：论文形态是"机制 + 可迁移的训练无关修复 + 第二个检查点复现"，不是刷榜（SOTA 已到 65–66 SR，我们建立在 56.3 的基线上）。三条可以支撑的主张见第 7 节。

## 3. 人、机器与协作方式

| 角色 | 谁 / 什么 | 说明 |
| --- | --- | --- |
| 项目负责人 | Xin（GitHub `RealWayTrueX`） | 所有基线、失败分析、G1 提交；用中文沟通 |
| LangMap 接入 | Boyce Yi（GitHub `Yiozolm`，`LangMap-Integration` 分支提交者，PR #4） | 在 HPC 上跑验收；实现与整理由 Codex agent 完成 |
| 早期工程 agent | 文档里称"工程协作代理" | 2026-09-16 做了模块化拆分 |
| 服务器 agent | 按 `doc/overview/*.html` 第 7 节的指令操作 | 负责跑 G1 全量、发布分析 |
| 本次 | Claude（项目线程"项目背景与共享记忆"） | 写这份文件 |

| 机器 | 配置 | 用途 |
| --- | --- | --- |
| 部署服务器 | Ubuntu 24.04、2 × RTX 4090（24 GB）、62 GiB 内存、CUDA 11.8、NVIDIA 驱动 535 | 所有 StreamVLN 正式评测与 G1；Python 3.9 / Torch 2.1.2+cu118 / Transformers 4.45.1 / FlashAttention 2.6.3 / Habitat 0.2.4 |
| Madar HPC | Slurm、9 个节点 × 8 张 H200（141 GB） | StreamVLN/HPC 全量运行、停止模块和 DAgger-LoRA；LangMap 验收仍使用独立 worker（Habitat 0.1.7 / Python 3.8） |
| 本地无 GPU 机器 | 任意 Python 3.9+ | 跑单元测试、二维 Grid 诊断、离线分析脚本 |

**服务器上怎么组织文件。** 代码仓库之外有一个"外部运行目录"（环境变量 `VLN_RUNTIME_ROOT`，由被 Git 忽略的 `.local/paths.env` 指定），里面放上游 StreamVLN 源码、Conda 环境、权重、MP3D 场景、`outputs/<run-id>/` 运行产物。每次运行的 `summary.json`、`episodes.jsonl`、`launcher.log` 都在那里。仓库只保存去敏后的摘要。

**Claude 项目的绑定。** Claude 项目 "vlm" 绑定了本仓库和共享文件夹 `VLM_Robot`。共享文件夹是 `online-debug@c312f83` 的工作副本，外加几样**没提交**的东西：`doc/overview/2026-10-14_project_overview.html`（最新总览）、`doc/overview/2026-10-14_shuffle_s0_paired.{json,md}`（shuffle seed 0 的配对分析）、本地专用的 `doc/internal/` 和服务器部署提示词 `StreamVLN_Ubuntu_Dual4090_Agent_Prompt.md`（按 `.gitignore` 永不入库）。

## 4. 时间线

| 日期 | 事件 | 证据 |
| --- | --- | --- |
| 2026-09-15 | 写好服务器部署提示词：目标是在双 4090 上把 StreamVLN 官方 checkpoint + Habitat + R2R-CE 跑通，顺序为环境 → CUDA 实测 → 无头渲染 → 模型加载 → 1 回合 → 20 回合 → 200 回合 → 全量 | 共享文件夹内的部署提示词（不入库） |
| 2026-09-16 | 模块化框架 `src/vln_robot` 建立；ADR 0001 定下组件边界与公开边界；MP3D 授权到手，11 个场景校验；单回合 / 20 / 200 / 全量 1,839 回合依次完成；8 段演示视频发布 | [基线记录](experiments/2026-09-16_r2r_baseline.zh-CN.md)、[ADR 0001](decisions/0001-components-and-publication.zh-CN.md) |
| 2026-09-17 | 804 个失败全部分类；7 个失败 + 1 个成功逐帧复核；主流方法版本对照；双语交互看板 | [失败分析](experiments/2026-09-17_failure_analysis.zh-CN.md)、[案例复核](experiments/2026-09-17_failure_case_review.zh-CN.md)、[基线背景](experiments/2026-09-17_baseline_context.zh-CN.md) |
| 2026-09-18 | 课程 proposal 提交 | `doc/papers/memory_retrieval/README.zh-CN.md`（online-debug） |
| 2026-10-10 | 文献综述与 5 个 gap；G1 代码（`--memory-mode`、配对分析、CPU 回放 harness）推送到 `online-debug` | `doc/papers/memory_retrieval/2026-10-10_survey_and_gaps.zh-CN.md` |
| 2026-10-11 | 服务器：单回合冒烟；20 回合 uniform / none / oracle / foreign；6 段并排视频 | `doc/demos/2026-10-11_g1_memory_probe_20/`（online-debug） |
| 2026-10-12 | 全量 `none`、`oracle`、`foreign` 完成；发现 STOP 坍塌；协议修订（新增 4 个格式保持对照、STOP 终点、判读规则 R1–R6）；第一版总览页 | [G1 实验记录](https://github.com/RealWayTrueX/VLM-Navigation/blob/online-debug/doc/experiments/2026-10-10_g1_memory_probe.zh-CN.md) 的"修订 2026-10-12" |
| 2026-10-13 | 全量 `current` 完成（用 GPU 空闲守护脚本续跑） | 同上 |
| 2026-10-14 | 全量 `shuffle` seed 0 完成（06:40–12:54 UTC，6.2 h）；总览页重写 | 共享文件夹 `doc/overview/2026-10-14_*`（未提交） |
| 2026-10-15 | LangMap 读取器、原生 backend、公开场景 GPU 验收；修复跨分支 CI 历史扫描 | [LangMap 验收记录](experiments/2026-10-15_langmap_public_acceptance.zh-CN.md) |
| 2026-10-22 | 仓库绑定到 Claude 项目；写这份记忆文件（PR #1） | 本文 |
| 2026-10-22 | 线程"记忆优化方法深度调研"核实 Xin 列出的十篇记忆论文，写成记忆优化文献综述（17 条 gap、8 个双 4090 候选方案、HPC 阶段 LoRA 方案），合并到 `main`（PR #2，合并提交 `2050eab`）；是否放开"提示词模板不变"的约束的决定见 2026-10-25 行 | `doc/research/memory_survey.zh-CN.md`、`doc/research/notes/` |
| 2026-10-25 | Xin 决定放开"提示词模板不变"的约束，记为 ADR 0002：改提示词的干预作为单独报告的一族实验臂，固定提示词臂（记忆槽、外部闸门）仍承担论文主张；综述 7.2 节日程把文本臂 1（ReInsVLN reminder-only 同机复现）提前到第 1–2 周 | [ADR 0002](decisions/0002-prompt-template-relaxed.zh-CN.md)（PR #3）、[综述 6.2 节](research/memory_survey.zh-CN.md) |
| 2026-10-25 | 三个 PR 同日合并进 `main`：PR #3（ADR 0002 与综述更新，`67e6c4b`）、PR #4（`LangMap-Integration` 全部内容，`44d6257`）、PR #1（本记忆文件与视频白名单，`5af700e`）；`online-debug` 成为唯一未合并的工作分支 | [ADR 0002](decisions/0002-prompt-template-relaxed.zh-CN.md)、[LangMap 验收记录](experiments/2026-10-15_langmap_public_acceptance.zh-CN.md)、本文件 |
| 2026-10-27–2026-10-29 | Madar HPC M0–M4 完成：H200 基线与 4090 等价，全部 G1 记忆模式复现，提醒臂为零结果 | [HPC/G1 记录](experiments/2026-10-27_hpc_madar_streamvln.zh-CN.md) |
| 2026-10-28–2026-10-31 | 停止核验、JEPA/最近关键帧证据、隐藏状态探针、碰撞恢复、开局环视和镜像集成完成；最终系统 SR 59.87% | [回看停止记录](experiments/2026-10-29_lookback_stopping.zh-CN.md) |
| 2026-10-31–2026-11-01 | DAgger-LoRA 完成：DL-N SR 59.43%，DL-F SR 62.26% | [DAgger-LoRA 记录](experiments/2026-10-31_dagger_lora.zh-CN.md) |

## 5. 代码地图

### 5.1 目录与职责

```text
src/vln_robot/                 通用导航框架（不依赖 GPU、Habitat 或任何模型）
  contracts.py                 三个接口：Dataset.load() → Episode；Backend.reset/step/metrics/close；Policy.reset/act/close
  registry.py                  按名字或 "module:Class" 加载组件
  runner.py                    把三者串起来：逐回合执行、记录 events.jsonl / episodes.jsonl / summary.json、拒绝覆盖输出目录
  cli.py                       python -m vln_robot {list-components, validate, run}
  provenance.py                记录配置指纹、源码哈希、资产身份
  datasets/json_dataset.py     项目自定义 JSON 任务
  datasets/r2r.py              读 R2R-CE 标注
  backends/grid.py             纯 Python 二维网格环境（诊断用，前进一格、转 90°）
  backends/habitat.py          Habitat 三维环境适配（禁止重建 navmesh）
  policies/scripted.py         按固定动作序列走（诊断用，不理解语言）
  policies/streamvln.py        调用 StreamVLN 模型
integrations/streamvln/        "固定基线入口"：正式 R2R 成绩只从这里来
  upstream.lock.json           上游 StreamVLN 提交、权重 revision、哈希
  patches/streamvln.patch      对上游评测器的补丁（v2 加了 --memory-mode）
  scripts/run_eval.sh          实际的评测启动脚本（多卡、恢复、指纹）
  scripts/eval_support.py      种子、清单、记录、汇总逻辑
  scripts/memory_probe.py      G1 的选帧逻辑（只用标准库，有单元测试）
  scripts/prepare_data.py / prepare_weights.py / check_env.py / check_model.py
  tests/memory_probe_harness.py  不用 GPU 就能验证补丁后评测器的 CPU 回放 harness
scripts/                       工具
  run_legacy.sh                分阶段正式评测：--stage one|20|200|full
  bootstrap_legacy.py          取上游源码、打补丁、--upgrade-patch 升级补丁
  run_benchmark_pipeline.py    监督器：200 → full 自动衔接、估时、恢复
  analyze_r2r_failures.py      804 失败分类（CPU、用原 navmesh 重算距离）
  analyze_memory_probe.py      G1 配对分析（bootstrap、McNemar、转移矩阵、STOP 终点）
  render_memory_probe_html.py  把分析 JSON 渲染成双语 HTML
  compose_probe_videos.py      并排视频 + 记忆缩略图带
  audit_r2r_trace.py           独立 CPU 复核 SR/SPL/OSR 与视频完整性
  build_research_dashboard.py  生成 doc/dashboard/index.html
  check_publication.py         发布检查（路径、令牌、大文件、视频白名单）
  prepare_mp3d.py / check_mp3d_scene.py / prepare_public_scene.py
configs/examples/              可移植配置（grid、habitat 公共场景、LangMap 示例）
tests/                         unittest（CI 在 Python 3.9 和 3.12 上跑）
doc/                           所有团队文档，中英双语
```

LangMap 接入（PR #4 合并后已在 `main`）另有 `integrations/langmap/`、`src/vln_robot/backends/langmap_habitat.py` + `_langmap_worker.py`、`src/vln_robot/datasets/langmap.py`、`scripts/check_langmap.py` 等。

### 5.2 两条入口，为什么要分开

```mermaid
flowchart TD
    A[配置 JSON] --> R[通用 runner<br/>src/vln_robot]
    D[dataset: json / r2r / langmap] --> R
    R --> B[backend: grid / habitat / langmap_habitat]
    B -->|观测| R
    R -->|指令 + 观测| P[policy: scripted / streamvln]
    P -->|动作| R
    R --> O["输出目录<br/>benchmark: false（永远）"]
    L[scripts/run_legacy.sh] --> E[上游 StreamVLN 评测器 + 补丁]
    E --> F["正式 R2R 成绩<br/>SR / SPL / OSR + 独立复核"]
```

- **通用 runner** 是为了以后换环境、换数据、换模型方便；它的所有结果都标 `benchmark: false`，因为还没有证明它和正式协议逐回合等价（种子规则不同、没有目标计分）。
- **固定基线入口**（legacy）复用上游的评测器，保证和作者的协议一致。所有能写进论文的数字都来自它。
- 策略只能收到 `Task`（回合 ID + 指令）和 `Observation`，**看不到**目标位置、参考路径。这是 ADR 0001 定下的边界，防止不小心作弊。

### 5.3 运行指纹

每次运行记录配置指纹、源码哈希、硬件/渲染器身份、干预模式以及探针/闸门/集成设置。任何代码改动都会改变指纹，于是**正在跑的实验不能 `--resume`**；分析工具默认也拒绝跨硬件配对。实际操作规则：只在两次运行之间 `git pull` 并 `python scripts/bootstrap_legacy.py --upgrade-patch`；要续跑旧运行，先检出它启动时的提交。

## 6. 已完成的实验，逐个讲清楚

### 6.1 正式基线（2026-09-16）

**固定了什么。**

| 项目 | 固定值 |
| --- | --- |
| 模型 | StreamVLN 源码 `e48f6ff`；checkpoint `mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3`，revision `f1f76c6`；视觉编码器 `google/siglip-so400m-patch14-384` |
| 数据 | `R2R_VLNCE_v1-3 / val_unseen`，1,839 回合、11 场景；标注 SHA256 已记录 |
| 观测与动作 | 640 × 480、HFOV 79°、相机高 1.25 m；前进 0.25 m、转 15°、上限 500 步 |
| 上下文 | `num_frames=32`、`num_history=8`、`num_future_steps=4` |
| 随机性 | 清单种子 20260915；逐回合种子由基本种子和回合键稳定派生 |
| 工程修复 | v1_3 权重包缺 tokenizer 文件，从更早的官方 revision `1a96b9d` 补了 6 个小文件；没有动权重 |

**分阶段结果。** 子集按场景平衡、提前固定，且 1 ⊂ 20 ⊂ 200 ⊂ full。子集只用于工程验收，不是全量的无偏估计。

| 阶段 | 覆盖 | SR | SPL | 备注 |
| --- | --- | ---: | ---: | --- |
| 单回合（ep 1460，场景 2azQ1b91cZZ） | 1/1 | 100% | 0.6715 | 56 步、14 次模型调用、终距 2.26 m |
| 20 回合 `r2r_smoke20_20260916` | 20/20 | 35% | 0.2806 | 带视频；8 段演示视频来自这里 |
| 200 回合 | 200/200 | 50.5% | 0.4433 | 双卡 45.7 分钟 |
| **全量** `r2r_baseline_20260916_full` | **1,839/1,839** | **56.28%** | **0.5005** | OSR 63.89%；平均终距 4.86 m；双卡 6 h 32 min；0 技术错误 |

**和作者比。** 作者 README 报 SR 56.4 / SPL 50.2；我们低 0.12 / 0.15 个百分点。接近但不是逐位复现（CUDA 11.8 + FlashAttention 2.6.3 组合、tokenizer 修复、本地种子规则都不同）。

**可信度。** 用原配 navmesh 在 CPU 上独立重算全部 1,839 回合的 5 项指标，9,195 项比较误差全部为 0；200 回合子集在单卡录视频和双卡无视频两种条件下动作、轨迹、指标完全一致。

**资源。** 平均每回合 86 步（中位 60，P90 113）、24.9 s；模型生成平均 5.5 s/回合；Torch 峰值显存约 17.6 GiB allocated / 22.3 GiB reserved（单进程统计）。每张卡各加载一份模型。

**分场景。** 场景差异很大：`TbHJrupSAjP` 72.4%（264 回合），`pLe4wQe7qrG` 22.2%（只有 18 回合）。

**演示视频。** 8 段（1 成功、6 区域外 STOP、1 超时），都来自 20 回合阶段，刻意挑选，成功比例不代表总体。文件路径、字节数、SHA-256 都写死在 `check_publication.py` 里。

### 6.2 804 个失败的分类（2026-09-17）

**五个互斥类别**（成功 = 在 <3 m 处 STOP）：

| 结局 | 数量 | 占失败 | 白话 |
| --- | ---: | ---: | --- |
| 入圈后停错 `stop_after_entering` | 136 | 16.9% | 曾走进 3 m 内，但最后在圈外 STOP |
| 入圈后超时 `limit_after_entering` | 4 | 0.5% | 曾进圈，一直没 STOP，跑满 500 步 |
| 未入圈近停 `stop_never_entered_near` | 48 | 6.0% | 最近只到 3–4 m，就停了 |
| 未入圈远停 `stop_never_entered_far` | 538 | 66.9% | 停在 ≥4 m 处，多数是走错方向/房间 |
| 未入圈超时 `limit_never_entered` | 78 | 9.7% | 从未接近，跑满 500 步 |

- 前两类合计 **140 个"到了附近"**：如果事后知道目标、在它曾经进圈的位置停下，SR 最多能从 56.28% 涨到 63.89%（**+7.61 个百分点**）。这是 STOP 核验类方法的硬天花板。
- 后三类合计 **664 个"从没到附近"**（82.6%）：这是失败的主体，STOP 核验帮不了它们。
- 2 个回合（530、1604）一直待在圈内直到 500 步也没停。

**可重叠的行为标记**（失败 804 vs 成功 1,035）：

| 现象 | 失败 | 成功 | 解读 |
| --- | ---: | ---: | --- |
| 至少一次"前进但位移 <2.5 cm" | 150 | 36 | 像撞墙/卡住，但没直接记录碰撞 |
| 连续 ≥8 次低位移前进 | 99 | 8 | 包含全部 82 个超时失败 |
| 走开又回到老地方 | 146 | 94 | 可能是迷路，也可能是正确回退 |
| 进圈又离开 | 138 | 9 | |
| 最近点之后继续 ≥50 步且终距恶化 ≥2 m | 169 | 0 | "晚期回退"，与记忆/进度失效相容 |
| 341 个失败没命中任何标记 | 341 | — | 走错房间、认错物体、漏掉"上楼"这类错误，规则抓不到 |

**8 个逐帧复核的案例**（视频在 `doc/demos/2026-09-16/`）：433 第 19 步后 326 次前进位移全为 0（卡死）；495 最近 3.0107 m，差 1 厘米没进圈；211 在圈内第 43–52 步，然后输出"前进、前进、STOP"走出去了；730 指令要去厨房，它上楼进了健身区；1121 指令要上多段楼梯，它从没上升；47 真的走到了镜子前，但目标在 12 m 外；1590 第一步起就越走越远；1460 是成功对照。这些是观察和假设，不是已确认的内部原因。

### 6.3 文献综述与五个候选缺口（2026-10-10）

四条文献脉络一句话：(1) 视频 LLM 的历史记忆从"全存"到"均匀采 8 帧"再到"按指令打分选帧"；(2) 视频理解社区的关键帧选择配方可移植，但"只按相关度取 top-k 会输给均匀采样"；(3) 停止与目标核验：OSR–SR 差距稳定在 7–12 点，核验器通常只收回其中三分之一到一半，而且绝对式"我到了吗"判断会把 SR 砸下去（C2Nav 31 → 21）；(4) JEPA/世界模型只被用来做规划和写入门控，从没用于 VLN-CE 的记忆检索或停止核验。

五个 gap 与 G1 后的状态：

| Gap | 白话 | G1 后 |
| --- | --- | --- |
| G1 记忆反事实诊断 | 不训练，只在推理时换掉记忆槽的内容，看冻结模型到底用不用记忆 | **基本完成**，是论文的分析核心 |
| G2 训练无关记忆重选 | 推理时用指令/进度相关度替换均匀选帧 | **no-go**：连用参考路径（作弊）选帧都没提升 |
| G3 冻结策略上的 STOP 核验 | 策略说 STOP 时，让另一个 VLM 裁判"比较式"核验 | **已测试**：JEPA/最近关键帧核验器为零结果；探针门控加恢复成为有效控制路径 |
| G4 条件化检索 + 核验 | 以"还没完成的指令子句"为查询，检索历史帧给裁判 | 成立，但故事从"记忆增强"改为"外部证据核验器" |
| G5 离线视图重识别基准 | V-JEPA 2.1 vs DINOv2 vs SigLIP 认"这是来过的地方" | 不变，低优先级、workshop 级 |

2026-10-22 另有一份独立的记忆优化文献综述（PR #2，`doc/research/memory_survey.zh-CN.md`，原始笔记在 `doc/research/notes/`）：核实了 Xin 列出的十篇记忆论文，提出 17 条 gap 和 8 个按双 4090 可行性排序的候选方案，并指出 ReInsVLN（arXiv 2610.26545）是文献中唯一在冻结 StreamVLN 全量 val_unseen 上做训练无关包装的工作（靠改提示词；其自家对照 +2.34 pp，CI 含零）。它留给 Xin 的决定是：是否放开本项目"提示词模板不变"的约束（综述第 6.2 节）。

### 6.4 G1：记忆反事实诊断（2026-10-10 至今）

**要回答的问题。** 冻结的 StreamVLN 做决策时，到底有没有读那 8 帧记忆的**内容**？如果读了，换一种选帧方式还有没有提升空间？

**做法。** 只改 `run_eval.sh --memory-mode`，即每段 32 步会话开始时 8 个记忆槽里放什么；清单、种子、提示词、动作解析、500 步上限、计分全部不变。每个模式跑完整 1,839 回合，与基线逐回合配对比较。

| 模式 | 记忆槽里放什么 | 打个比方 | 它回答什么 |
| --- | --- | --- | --- |
| `uniform` | 上游规则（均匀抽 8 帧） | 正常的旅行日记 | 基线 |
| `none` | 没有帧，也删掉"These are your historical observations"那句话 | 日记整本撕掉，连"你有日记"这句提示也没了 | 记忆整体（内容 + 格式）的总效应，只能当上界 |
| `foreign` ◇ | 同场景另一条路线的 8 张渲染画面（终点相距 ≥3 m） | 换成别人在同一栋楼里写的日记 | 模型用的是记忆**内容**，还是只要有这些 token 就行 |
| `oracle` ◇ | 还是自己走过的帧，但借助参考路径挑"最贴路线"的帧 | 让一个知道答案的人帮你挑日记里最有用的几页 | 改进选帧（G2）的理论上限 |
| `current` | 8 份会话起始那一帧的复制 | 日记每页都是同一张"现在"的照片 | 保留格式、零历史信息，分布内的空对照 |
| `shuffle` | 自己的 8 帧，按种子打乱顺序 | 日记页码打乱 | 时间顺序重不重要 |
| `reverse` | 自己的 8 帧倒序 | 日记倒着读 | 顺序方向（待跑） |
| `black` | 8 张黑图 | 日记每页涂黑 | 保留格式、像素分布外（待跑） |
| `recent` | 会话前最近 8 帧 | 只看最近几页 | 可选近因对照（未跑全量） |

◇ 标记的模式用到了参考路径（自己或他人的），**只能作为诊断干预，永远不能当作导航方法**。

**内置的确定性对照。** 记忆在第 32 步才进入模型，所以所有模式前 32 个动作必须与基线一致。5 个全量干预全部 0 不一致（含 35 个从未暴露记忆的回合），0 技术错误，说明 GPU 复跑噪声为 0。

**20 回合阶段（10-11）的教训。** uniform 35%、none 15%、oracle 50%、foreign 35%。n = 20 的区间宽约 ±20 个百分点，后来全量结果里 oracle 和 foreign 的"信号"方向都反了（oracle 全量 −0.92，foreign 全量 −11.85）。**结论：20 回合以后只用来验收管线和看视频，不写进任何判读。**6 段并排视频（左 uniform、中 none、右 foreign，下方有记忆缩略图带）在 `doc/demos/2026-10-11_g1_memory_probe_20/`。

**全量结果（1,839 回合，逐回合配对，两种 95% CI 各 2,000 次重采样，exact McNemar）：**

| 模式 | SR % | SPL ×100 | OSR % | ΔSR pp [逐回合 CI] | 翻转 +/− | McNemar p | 超时率 % | 停止者内 SR % | 强制停止 SR % |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| uniform（基线） | 56.28 | 50.05 | 63.89 | — | — | — | 4.5 | 58.9 | 56.4 |
| oracle ◇ | 55.36 | 49.15 | 64.38 | −0.92 [−2.39, +0.65] | +105 / −122 | 0.29 | 5.2 | 58.4 | 55.6 |
| shuffle (seed 0) | 52.31 | 47.02 | 61.01 | −3.97 [−5.82, −2.17] | +114 / −187 | 3.1e−5 | 4.4 | 54.7 | 52.5 |
| foreign ◇ | 44.43 | 40.01 | 52.53 | −11.85 [−13.92, −9.84] | +93 / −311 | 1.5e−28 | 3.7 | 46.1 | 44.5 |
| current | 39.53 | 30.19 | 72.16 | −16.75 [−19.20, −14.30] | +130 / −438 | 5.7e−40 | 18.6 | 48.6 | 41.4 |
| none | 12.56 | 6.93 | 76.73 | −43.72 [−46.22, −41.11] | +66 / −870 | 8.3e−180 | 74.8 | 49.8 | 26.1 |

STOP 终点（共同主终点）：

| 指标 | uniform | oracle | shuffle s0 | foreign | current | none |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 跑满 500 步从未 STOP | 82 | 96 | 80 | 68 | 342 | 1,375 |
| 发出 STOP 的回合 | 1,757 | 1,743 | 1,759 | 1,771 | 1,497 | 464 |
| 入圈后停错（停止者中） | 136 | 160 | 155 | 140 | 416 | 161 |
| 步数中位数 | 60 | 60 | 57 | 50 | 96 | 500 |
| 停止者终距中位数 (m) | 1.99 | 2.06 | 2.49 | 3.55 | 3.15 | 3.06 |
| 到过目标却从未停 | 2 | 4 | 3 | 1 | 34 | 249 |
| 墙钟 s/回合 · 模型调用/回合 | 24.9 · 21.8 | 25.9 · 23.0 | 23.7 · 21.2 | 22.1 · 19.3 | 51.8 · 47.5 | 119.8 · 106.0 |

分歧时点：动作序列完全不变的回合 oracle 465（25.8%）、shuffle 209、foreign 125、current 89、none 9；`none` 有 1,200 / 1,795 个回合恰好在第 32 个动作（记忆第一次进入时）就分歧。

**怎么读这组数字（阶梯）。** SR 排成一条清晰的阶梯：uniform 56.28 ≈ oracle 55.36 > shuffle 52.31 > foreign 44.43 > current 39.53 > none 12.56。

1. **记忆内容被用到了。** 换成同场景别人路线的 8 帧（`foreign`），SR 掉 11.85 个百分点，而停止行为完全正常（超时率 3.7% vs 基线 4.5%，强制停止 Δ −11.91 和 Habitat Δ −11.85 几乎相等）。损失全在"走去哪"，不在"何时停"。
2. **时间顺序也有用。** 打乱顺序掉 3.97 个百分点，超时率不变。
3. **重选自身帧没有余量。** 借参考路径挑帧（`oracle`）−0.92 [−2.39, +0.65]，p = 0.29。附带限制：oracle 挑出的帧与 uniform 平均重合 5.39/8 槽，25.8% 的回合动作完全没变；`oracle_distinct`（强制与 uniform 不同，补丁 v15）已于 2026-11-04 在 H200 上运行：−1.41 [−2.99, +0.22]，p = 0.099，同样没有提升空间（[记录](experiments/2026-11-03_streamvln_memory_additions.zh-CN.md)）。
4. **`none` 的崩溃大半是格式效应。** 保留记忆句和 8 个槽、只塞会话起始帧（`current`，零历史信息），超时率就从 74.8% 压回 18.6%，SR 回到 39.53%。也就是说 43.72 个百分点里约 27 个百分点是"没有记忆块这个格式"造成的。原因在训练数据：非起始会话永远带记忆块，模型把"有记忆块"当作"回合已经进行了一段时间"的信号，没有它就以为刚开始、于是不停。
5. **`current` 比 `foreign` 还低 4.9 个百分点。** 8 张一模一样的当前帧被读成"没前进"，入圈后停错从 136 涨到 416；模型还要求记忆帧"看起来像走过的路"。
6. **`none` 的 OSR 上升（63.89 → 76.73）是机械效应**：游荡 500 步更容易路过 3 m 范围，不能读成路线跟随变好。

描述性分解（干预不嵌套，不能当加法）：none → current 26.97 pp ≈ 格式；current → foreign 4.90 pp ≈ "帧像不像历史"；foreign → uniform 11.85 pp ≈ 自己走过的内容；uniform → shuffle 3.97 pp ≈ 时间顺序；uniform → oracle ≈ 0 ≈ 重选余量。

**预注册判读规则（R1–R6，写于 10-12，在见到 oracle/foreign 全量之前）与判定：**

| 规则 | 要求 | 判定 |
| --- | --- | --- |
| R1 格式效应 | 格式保持的空对照（current/black）若把超时率拉回基线量级，`none` 的损失归因于格式缺失 | **部分成立**：current 18.6%（none 74.8%，基线 4.5%）；`none` 只作上界；black 待跑 |
| R2 内容效应 | SR(uniform) − SR(foreign) 与 SR(oracle) − SR(uniform)，等价要求 CI 落在 ±2 pp 内 | **内容被使用**：foreign CI 远在边界外；oracle 无增益但下界 −2.39 略出边界，不能宣称严格等价 |
| R3 STOP 指标随附 | 只改"何时停"不改"去哪"的归为停止效应 | 已执行：foreign 是导航效应；none/current 是混合效应 |
| R4 子集复现 | 内容结论须在 `memory_critical_failures`（386 个带 revisit/入圈后离开/晚期回退标志的基线失败）上复现 | **无法评估**：该子集基线 SR 按构造为 0，任何扰动都只能往上抬（5 个模式全部 +9 到 +19 pp）；需要镜像子集（带同样标志的基线成功回合） |
| R5 G2 go/no-go | oracle − uniform 低于等价边界 → 训练无关重选余量太小 | **no-go**：G2 与 RSI 分支 B1 记为预期零结果 |
| R6 双记分 | 每个模式同时报 Habitat 与强制停止记分 | 已执行 |

**成本。** 正常停止的模式双卡约 6.2–6.5 h；大面积超时的模式（如 none，119.8 s/回合）约 30 h。

### 6.5 RSI（自我改进）分支的评估（2026-10-12）

用户想在不改原方案的前提下加一个小的 RSI（Recursive/Reflective Self-Improvement）分支。结论：

- **B1 首选（Frame-Voyager 式"冻结策略自评的记忆槽选择器"）**：用冻结策略自己的动作似然给候选 8 帧集合打分，在 train split 上训练一个小选择器，冻结后接到 `--memory-mode selector` 评一次。它的 go/no-go 前置条件是全量 oracle − uniform 超过等价边界。**现在是 −0.92，上界 +0.65，没有可学的余量，B1 记为"预期零结果"，不再实现。**
- **B2 备选（train split 自标注的比较式 STOP 闸门）** 已作为停止核验研究实现。冻结的 Qwen2.5-VL-7B 裁判使用最近或 JEPA 检索证据时没有改善全量结果；后续的隐藏状态探针门控和碰撞恢复才是有效跟进，原始 JEPA 闸门记录为零结果。
- **P2 可选（回合内记忆模式自洽性 STOP 门）**：策略发 STOP 时，换一个分布内记忆（recent 或 shuffle）重跑一次，两次都 STOP 才接受。不用 oracle、不跨回合。
- **明确不做**：在 val_unseen 上跨回合累积记忆/规则（11 个场景、平均每场景 167 回合，跑几集后 unseen 就不再 unseen）；由侧车 VLM 自评成败驱动在线更新。已经完成的 LoRA 是训练集对照，不是测试时在线更新。

### 6.6 LangMap 接入（2026-10-15，`LangMap-Integration` 分支；2026-10-25 经 PR #4 合并进 `main`）

**LangMap 是什么。** 一个细粒度语言导航基准（官方发布 `bo-miao/LangMap`，锁定代码提交 `3f2cd6e`、数据版本 `b6683a3`），用 HM3D-Sem 的 36 个验证场景，目标分四个层级：object 1,460、room 2,289、region 2,687、instance 2,878，共 9,420 个任务减去官方排除的 106 个 = **9,314 个单目标任务**；另有 720 个多目标序列（只计数、不加载）。它为 proposal 提供"细粒度目标评估"的第二个基准。

| 协议项 | LangMap（与 R2R-CE 的区别） |
| --- | --- |
| 成功 | 终点到最近目标 viewpoint 的测地距离 **< 0.25 m**（R2R-CE 是 3 m） |
| 终止 | 无论 STOP、提前终止还是步数上限，都按最终位置计分 |
| 动作 | 前进 0.25 m、转向 **30°**（R2R-CE 是 15°）、上限 500 步 |
| 相机 | 640 × 480 RGB、HFOV **120°**、高 1.25 m |
| 导航网格 | 内存中按 Stretch 机器人参数重建（半径 0.17 m、高 1.41 m） |
| 运行环境 | 官方 Habitat 0.1.7 / Python 3.8，与 StreamVLN 的 Habitat 0.2.4 不能同进程 |

**谁做的。** 四个提交都在 2026-10-15，由 Boyce Yi 提交并在 HPC 上执行；工作日志写明代码与文档由 Codex agent 实现。分支基于 `main@80227d8`，没有碰 `online-debug` 上的 G1 代码。

**按提交看做了什么。**

| 提交 | 内容 |
| --- | --- |
| `7a698a1` 读取器与离线预检 | `integrations/langmap/upstream.lock.json` 锁定官方代码提交 `3f2cd6e`、数据版本 `b6683a3`、8 个源码文件和全部 36 个标注文件的 SHA256。新读取器 `dataset=langmap`（只用标准库）按官方规则生成指令："Find the X"、"Find the X in the Y"、区域描述、实例的唯一描述；沿用官方排除的 106 个任务 ID（`_langmap_exclusions.py`）；`description=concise|detailed` 显式指定（上游按层级数自动推断）；目标坐标留在 `Episode.reference`，策略只拿到 ID 和指令；720 个多目标序列只计数不拆。`verify_loader_parity.py` 先校验官方 `task.py` 的哈希，再只抽出其数据集类用替代记录类运行，9,314 个任务的指令、场景、起点位姿、目标、目标 ID、层级在两种描述下全部一致。`check_langmap.py` 无需 GPU 和场景即可预检标注、列出缺失的 HM3D 文件并输出指纹，永不产生导航分数。另有 9 项合成测试、工作主题、工作日志、THIRD_PARTY 与上游许可（代码 MIT，标注 CC BY-NC 4.0）。 |
| `4ab4633` 原生后端接入共享 runner | 新 backend `langmap_habitat`：Python 3.9+ 核心进程启动一个 Python 3.8 的持久子进程（`_langmap_worker.py`，Habitat-Sim 0.1.7），用逐行 JSON 通道传 reset、动作、终止和指标；worker 在内存里按 Stretch 参数重建导航网格，保留原始起点位姿，前进 0.25 m、转 30°，STOP 计一步不移动；按终点位置计分（最近目标 viewpoint 的测地距离 < 0.25 m），逐目标调用 `MultiGoalShortestPath` 取最小值（与 Habitat-Lab 0.1.7 一致），多终点查询另记为核对列，SPL 用重算的初始距离与三维实测路径，不用标注 `min_dist`；记录 glb/navmesh 的 SHA256；观测只给 RGB PNG 路径。配套：`prepare_langmap_example.py`（按 SHA256 和大小固定下载官方公开示例场景 `00861-GLAQ4DNUx5U` 的三个归档，只解压需要的文件）、四任务动作诊断与六任务距离核对两份配置、`audit_langmap_distances.py`、Slurm 模板（1 GPU、8 CPU、32 GB、15 min）、用合成 worker 的 CPU 测试（错误/超时、STOP 与截断、观测隐私、计分边界、下载校验）、RUNTIME 文档。 |
| `22c1fe2` CI 修复 | 把 `online-debug` 上已审阅的 6 段 G1 视频加进 `check_publication.py` 白名单并加回归测试，否则历史扫描在任何基于 `main` 的分支上都会失败。本记忆文件的 PR #1 移植的就是这个修复。 |
| `eddfd3d` 验收记录 LM-I1 | 公开场景上的 H200 结果：四任务动作诊断（每个任务左、前、右、前、STOP）14.0 s，六任务立即 STOP 距离核对 15.7 s，均 0 技术错误、覆盖率 100%；四任务 success/SPL 按设计为 0，实测路径 0.44–0.50 m；六任务中逐目标与多终点查询距离完全相同，但都比标注预存值小 0.14 到 10.36 m，原因未查明。更新 research_status，附可机读 JSON。 |

**对研究的具体帮助。**

- proposal 的题目是"细粒度语言导航 + 目标核验"。R2R-CE 成功半径 3 m、指令是房间级路线，测不出"精确停在哪个物体前"；LangMap 有物体/房间/区域/实例四个层级、0.25 m 成功半径，正是 STOP 核验器（G3/B2）和指令 checklist 能体现价值的基准。
- 它接在同一套 Dataset / Backend / Policy 接口上，以后同一份策略或裁判代码不改就能在两个基准上评；同时证明项目 CLI 能在 HPC 上跑真实场景（观测 → 动作 → STOP → 计分），多了第二条算力路径。
- 严格程度与 StreamVLN 基线一致（锁版本、哈希、与官方逐条对照、发布检查），结果将来可直接引用；并提前抓到两个会悄悄污染指标的坑：上游 `NavigationGoal.radius=1.0` 不是成功阈值；标注预存距离与重算值不一致，不能当 SPL 分母。
- 记录了官方 2026-10 发布新增的 PlaNaVid（Qwen 规划器 + 视觉记忆 + Uni-NaVid 底层策略），是后续记忆方法比较要带上的对手。

**还没做、要注意的。**

- 没有任何模型成绩；正式计分与官方 `run.py` 评估路径的等价性未确认；预存距离差异要先查清；语义传感器未验收；多目标序列未实现。
- 冻结的 StreamVLN 不能直接放上去：它训练时是转 15°、HFOV 79°、RGB-D 传感器字典；LangMap 是转 30°、HFOV 120°、只给 `rgb_path`。RUNTIME 文档写明现有 StreamVLN 策略需要单独适配。"用哪个控制器跑 LangMap"（适配 StreamVLN 的动作/相机尺度，还是 proposal 的 Qwen 控制器）是接下来要定的设计问题。
- 36 个验证场景要先固定分离的开发集与比较集，再调任何方法；公开示例场景属于开发/验收数据。

### 6.7 Madar HPC、停止模块与 DAgger-LoRA（2026-10-27 至 2026-11-01）

这是 `hpc-madar` 上已经完成的结果集；完整表格、清单和限制以所链接的实验记录为准。

**HPC 迁移与 G1 完成。** 修复 HPC 的 C++ 运行库预加载并排除故障 GPU 节点后，M0 通过。单张 H200 上的 M1 达到 SR 56.39%，4090 基线为 56.28%：配对 ΔSR +0.11 个点，95% CI [−1.09, +1.36]，精确 McNemar p = 0.93，因此通过预注册的 ±2 个百分点等价判据。H200 的记忆阶梯复现了 4090 的顺序：`uniform` ≈ `oracle` > `shuffle` > `foreign` > `current` > `none`。相对 M1，`shuffle` seed 1 为 −5.00 个点，`reverse` 为 −7.40 个点，`black` 为 −17.94 个点，`none` 为 −44.15 个点。ReInsVLN 风格提醒臂为 +0.38 个点 [−1.36, +2.12]，p = 0.71，因此没有复现已报告收益。

**JEPA 与停止核验。** 冻结的 Qwen2.5-VL-7B 核验器使用 JEPA 检索关键帧时没有改善全量结果：JEPA SR 56.33%，ΔSR −0.05 个点 [−0.22, +0.11]；最近关键帧为 56.44%，ΔSR +0.05 个点 [0.00, +0.16]；JEPA 相对最近关键帧为 −0.11 个点 [−0.27, 0.00]。隐藏状态探针能区分目标 3 m 内的位置（留出房屋 AUROC 约 0.83–0.95），但单独的探针停止和停止门控都没有带来显著 SR 提升。这里得到的是对当前核验/检索设计的零结果，不能推广成 JEPA 在其他任务中必然无效。

**控制模块。** 探针门控加碰撞恢复达到 SR 59.11%，提升 2.72 个点 [1.74, 3.70]；单独镜像集成为 58.24%，提升 1.85 个点 [0.05, 3.59]；预先确定的最终组合（探针门控 N=16、R=1、阈值 0.9、碰撞恢复 K=4、镜像集成、不含开局环视）达到 SR 59.87%、SPL 52.31，ΔSR +3.48 个点 [1.58, 5.28]，精确 McNemar p = 3.0×10⁻⁴。开局环视损失约 20 个点，因此弃用。各模块收益有重叠，不能线性相加；镜像集成会使决策调用翻倍。

**DAgger 与 LoRA。** 53 栋房屋的 10,365 个训练回合生成 24,537 个专家片段；DL-D 保留 2,525 个回合和 7,144 个 DAgger 片段。只训练语言模型的 LoRA 完成 2,873 个优化步，保留检查点自己的视觉塔，训练损失降至 0.011。DL-N（只有微调导航模型）SR 59.43%，ΔSR +3.05 个点 [0.82, 5.22]，p = 0.0088。DL-F（DL-N 加最终模块，并用 DL-N 隐状态重拟合探针）SR 62.26%，ΔSR +5.87 个点 [3.37, 8.21]，p = 1.4×10⁻⁶，SPL 53.08。

**限制。** 这是一种检查点、一个训练种子和一个已检查过的 `val_unseen` 划分。DL-N 有 10 个非法动作/会话错位回合，按失败计；开启门控的 DL-F 因动作块截取规避了这一失败模式并完成全部回合。最终系统及探针是在查看该划分后选择的，因此在未使用的评测集上验证前，报告收益可能偏乐观。

详见 [HPC/G1](experiments/2026-10-27_hpc_madar_streamvln.zh-CN.md)、[停止核验](experiments/2026-10-28_stop_verifier.zh-CN.md)、[回看停止/最终系统](experiments/2026-10-29_lookback_stopping.zh-CN.md) 和 [DAgger-LoRA](experiments/2026-10-31_dagger_lora.zh-CN.md)。

## 7. 当前结论与计划

**问题陈述已经收窄。** G1 说明 StreamVLN 会读取记忆内容和时间顺序，但删除记忆的大部分损失来自格式缺失和 STOP 行为；从自身历史中换一种选帧方式没有余量。H200 复现了这条阶梯。预设的 JEPA 停止核验器在当前 Qwen 裁判、关键帧检索和接受/拒绝闸门设计下没有改善 SR，因此 JEPA 目前是该设计的负结果，不再是项目的主要机制。

**现有证据支持的结论。**

1. 冻结视频语言导航器会使用记忆内容和时间顺序，但在当前 oracle 定义下，用参考路径重选自身帧没有收益。
2. 必须使用 `current` 这类分布内空对照；只做删除会把信息效应与提示格式和回合阶段线索混在一起。
3. 对连续碰撞做机械脱困是最强的单项控制模块改进；探针门控和镜像集成带来较小且相互重叠的变化。
4. 在 R2R 训练集上做一轮 DAgger 加只训练语言模型的 LoRA，使导航模型提升 3.05 个点；微调模型叠加最终模块达到 SR 62.26%，比 M1 提高 5.87 个点。

**尚未建立的结论。** 这些收益是否迁移到未使用的房屋、另一个检查点、另一个随机种子、另一个基准或另一个导航模型，仍未知。最终系统是在同一批已检查过的 `val_unseen` 回合上选择并做主要比较的。JEPA 尚未在这个停止核验器中显示作用，但本实验没有测试 JEPA 规划、表征学习或训练期使用。

**计划。** 先保留并审阅已完成记录，再在固定的独立划分或第二个检查点上做未使用评测。最终系统和 DL 训练至少重复多个种子，加入受限动作解码以消除非法动作块，并报告镜像集成的时间和调用成本。完成这些之前不把结果表述为普遍导航收益。LangMap 仍是细粒度 STOP 基准的方向；记忆 dropout/进度 token 重训低于独立验证，暂列可选。

## 8. 规矩与决定

### 8.1 设计决定（ADR 0001，2026-09-16）

1. 仓库只保存源码、配置样例、小型诊断样例、工具、测试和经审阅的文档。
2. Dataset / Backend / Policy 三接口组合实验；运行器不导入具体模拟器或模型库。
3. 策略只接收 Task 和 Observation；答案留在评估侧。
4. 保留固定 StreamVLN 基线入口；新接口先标非基准诊断。
5. 本机路径由被忽略的配置提供；运行资产放仓库外。
6. 根目录默认排除 + 提交/推送钩子 + CI + 成员审阅共同维护公开边界。

### 8.2 报告口径（G1 之后的硬规定）

- `oracle` / `foreign` 永远标为诊断干预，不是方法。
- `none` 的 ΔSR 不能写成"记忆信息的价值"，只能作上界。
- 任何 SR 变化都必须附超时率、停止者内 SR、强制停止 SR；只改"何时停"的效应归为停止效应。
- oracle 的结论要附"与 uniform 重合 5.39/8 槽"的限制。
- 20 回合结果不进任何判读。
- 文献数字必须带 arXiv ID；作者报告值、本项目诊断、本项目正式基准分开表述。

### 8.3 实验协议

- 先固定清单、种子、配置，再运行；每次运行用新的输出目录（runner 拒绝覆盖）。
- 实验分三类：`diagnostic`、`baseline`、`comparison`；相对正式协议的改动标 `modified_config`。
- 技术错误、缺失、导航失败分开统计；指标缺失写"未测"，不填 0。
- 方法开发用 train split 或独立开发集；val_unseen 只评一次。
- 任何代码改动都改变运行指纹；只在两次运行之间拉取代码。
- 2026-10-25 起（ADR 0002）：允许改 StreamVLN 提示词文本的干预，但作为单独一族实验臂报告，不并入 `--memory-mode` 阶梯；每个文本臂声明注入文本与决策调用序号并入库版本化，确定性检查改为固定种子下重复运行同一 20 回合子集（只用于确定性），并与固定提示词臂报告同样的 G1 后终点（超时率、停止者内 SR、强制停止 SR、入圈后错停、首次分歧步、配对 ΔSR 区间与 exact McNemar）。固定提示词臂保留配对协议与前 32 动作一致性检查，继续承担论文主张。改为"文本注入作为主方法"需要新的 ADR。

### 8.4 公开边界

- 根目录默认忽略，只有白名单分区入库（`src/ scripts/ tests/ configs/ examples/ integrations/ doc/ .github/ .githooks/` 和几个根文件）。所以**根目录的 `CLAUDE.md` 进不了 Git**，记忆文件放在 `doc/` 下。
- 不得提交：权重、场景、outputs、原始日志、视频（白名单除外）、凭据、本机绝对路径、私人邮箱、服务器地址。
- 推送前跑 `python scripts/check_publication.py --staged`；新克隆后跑 `bash scripts/install_hooks.sh`。
- 新视频需要审阅后把精确路径、字节数、SHA-256 加进 `check_publication.py`。
- 文档中英双语同步，数值、证据引用、限制表述一致。
- 项目许可尚未选定；MP3D 衍生成果受其使用条款约束，仅限非商业学术研究。

### 8.5 分支策略

截至 2026-11-03 各分支的状态：

| 分支 | 最新提交 | 内容 | 状态 |
| --- | --- | --- | --- |
| `main` | `651f531`（11-03） | 框架、正式 R2R 基线、804 失败分析、双语看板；记忆优化文献综述 `doc/research/`（PR #2）；ADR 0002（PR #3）；LangMap 接入（PR #4）；本记忆文件（PR #1，PR #5 更新） | 稳定基线 |
| `hpc-madar` | `4b0f8bb`（11-03） | Madar H200 复现、G1 后续、停止模块、最终系统、DAgger-LoRA 结果、复现指南和课程演示 | 结果已完成，正在审阅，准备合并进 `main` |
| `online-debug` | `c312f83`（10-14） | 原始 G1 记忆探针代码和演示证据 | 已合入 `hpc-madar`，被其完成结果取代 |
| `LangMap-Integration` | `eddfd3d`（10-15） | LangMap 读取器、原生 Habitat 0.1.7 worker、H200 公开场景验收 LM-I1、CI 视频白名单修复 | 已于 10-25 经 PR #4 合并进 `main` |
| `claude/project-thread-xlgb2b` | `f9883a9`（10-25） | 本文件（项目记忆与交接手册）及移植的视频白名单修复 | 已经 PR #1（10-25）和 PR #5（11-03）合并进 `main`；后续更新走新 PR |

- `main` 只收完成并审阅的工作；`hpc-madar` 的双语记录和发布检查通过后再合并。
- `LangMap-Integration` 已合并；后续 LangMap 工作从 `main` 开新分支。CI 历史扫描的视频白名单已在 `main` 上，基于 `main` 的新分支不再需要移植。
- PR 使用 `.github/PULL_REQUEST_TEMPLATE.md` 的三段：改动与动机、验证、文档与公开范围。

## 9. 下一步（按顺序，可直接执行）

1. 在 `hpc-madar` 上运行发布检查并审阅双语记录；实验记录继续作为数值的唯一权威来源。
2. 固定未使用的评测协议：独立房屋划分、第二个检查点，或两者都做；不要在该划分上调模块。
3. 用多个种子重复最终控制系统和 DAgger-LoRA；加入动作 token 受限解码，并报告非法输出比例。
4. 测量镜像集成的成本/收益，并验证碰撞恢复能否迁移到未检查过的房屋。
5. 解决 LangMap 的计分差异和开发/比较划分后，把已验证的控制器与停止逻辑接入 LangMap。
6. 如果算力允许，再做 memory dropout 或 progress token 的因果后续实验；优先级低于独立验证。
7. 围绕机制、JEPA/停止核验零结果、控制模块消融和有条件的 DAgger-LoRA 收益组织论文。

服务器上的命令（来自 10-14 总览页第 7 节，先确认没有正在运行的评测）：

```bash
source scripts/activate.sh
O="$VLN_RUNTIME_ROOT/outputs"
python scripts/analyze_memory_probe.py \
  --baseline-run "$O/r2r_baseline_20260916_full" \
  --probe-run "$O/g1_full_none" --probe-run "$O/g1_full_oracle" --probe-run "$O/g1_full_foreign" \
  --probe-run "$O/g1_full_current" --probe-run "$O/g1_full_shuffle_s0" \
  --memory-critical-subset doc/analysis/failure_modes_2026-09-17.json \
  --output-dir "$O/g1_analysis_full_v2_shuffle_s0" \
  --public-output doc/analysis/g1_memory_probe_full_v2_shuffle_s0.json \
  --public-markdown doc/analysis/g1_memory_probe_full_v2_shuffle_s0.md
python scripts/render_memory_probe_html.py --report doc/analysis/g1_memory_probe_full_v2_shuffle_s0.json \
  --output doc/analysis/g1_memory_probe_full_v2_shuffle_s0.html

# 全量，在 tmux 里按顺序
bash scripts/run_legacy.sh --stage full --run-id g1_full_black      --gpus 0,1 --memory-mode black --foreground
bash scripts/run_legacy.sh --stage full --run-id g1_full_shuffle_s1 --gpus 0,1 --memory-mode shuffle --memory-seed 1 --foreground
bash scripts/run_legacy.sh --stage full --run-id g1_full_reverse    --gpus 0,1 --memory-mode reverse --foreground
```

## 10. 风险与未确认项

- **选择偏差。** 最终模块和探针是在查看同一批 `val_unseen` 回合后选择的，而主要结果也在这批回合上报告；必须做未使用评测。
- **单检查点、单 seed。** 控制模块结果来自一个冻结检查点和一个贪心解码 seed；LoRA 结果只有一个训练 seed。
- **微调模型的非法动作。** DL-N 有 10 个非法动作/会话错位失败。尚未测试受限解码；DL-F 的门控目前只是遮蔽了这个失败模式，不能证明问题已解决。
- **JEPA 的范围。** 零结果只适用于测试过的关键帧检索停止核验器，不适用于 JEPA 规划、表征学习或训练期使用。
- **模块重叠与成本。** 最终收益不能按模块线性相加；镜像集成会增加模型调用和墙钟时间。
- **基准范围。** 结果来自 11 个 MP3D 房屋和一个 R2R-CE 划分；第二个检查点、独立房屋和 LangMap 评测仍待完成。
- **LangMap 计分。** 标注中的预存距离与重算距离仍有差异，正式计分等价性尚未建立。
- **公开状态。** 实验记录仍是草稿，合入 `main` 前需要完成双语审阅和发布检查。

## 11. 怎么跑

**本地（无 GPU、无数据）：**

```bash
PYTHONPATH=src python -m vln_robot list-components
PYTHONPATH=src python -m vln_robot validate --config configs/examples/grid_routes.json
PYTHONPATH=src python -m vln_robot run --config configs/examples/grid_routes.json --output-dir .local/runs/grid_routes
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/check_publication.py --staged
```

**服务器（已有部署）：**

```bash
cp configs/paths.env.example .local/paths.env   # 首次；编辑后再激活
source scripts/activate.sh
python scripts/bootstrap_legacy.py --check-only
bash scripts/run_legacy.sh --stage one --run-id <id> --gpus 1 --save-video
bash scripts/run_legacy.sh --stage full --run-id <id> --gpus 0,1 [--memory-mode <mode>] [--memory-seed N] --foreground
# 后台模式去掉 --foreground；进度看 $VLN_RUNTIME_ROOT/outputs/<id>/summary.json 或 launcher.log；中断后同参数加 --resume
python integrations/streamvln/tests/memory_probe_harness.py --upstream "$VLN_STREAMVLN_ROOT"   # 不用 GPU 验证补丁
```

**HPC（LangMap）：** 见 [integrations/langmap/RUNTIME.zh-CN.md](../integrations/langmap/RUNTIME.zh-CN.md)；核心是 `PYTHONPATH=src python -m vln_robot validate --config configs/examples/langmap_public_scripted.json` 然后 `sbatch integrations/langmap/slurm/public_scripted.slurm`。

## 12. 术语表

| 术语 | 含义 |
| --- | --- |
| VLN-CE | Vision-and-Language Navigation in Continuous Environments，连续环境（不是离散节点图）里的视觉语言导航 |
| R2R-CE | Room-to-Room 指令数据集的连续环境版本；v1-3 是当前标注版本 |
| val_unseen | 验证集中训练时没见过的场景划分 |
| MP3D / HM3D | Matterport3D / Habitat-Matterport 3D，两套真实扫描的室内场景库；R2R-CE 用 MP3D，LangMap 用 HM3D |
| Habitat | Facebook 的具身仿真器；Habitat-Sim 负责渲染与物理，Habitat-Lab 负责任务与评估 |
| navmesh | 导航网格，定义哪些地方可走；测地距离沿它计算；本项目禁止自动重建它 |
| 测地距离 | 沿可行走区域的最短路径长度 |
| episode / 回合 | 一次导航任务 |
| KV cache | Transformer 推理时缓存的注意力键值；StreamVLN 每 32 步清空一次 |
| 会话 / session | 两次 KV cache 重置之间的 32 步 |
| 记忆槽 | 新会话第一次生成时送入的 8 帧历史画面的位置 |
| 记忆句 | "These are your historical observations"，评测时随记忆帧一起加进提示 |
| 动作块 | 模型一次生成输出的 1–4 个动作 |
| 反事实 / 干预 | 不训练，只在推理时改一个输入因素，看输出怎么变 |
| 删除式反事实 | 把某个输入整个去掉（如 `none`），容易造成分布外输入 |
| 分布内空对照 | 保留格式但去掉信息（如 `current`），输入形式在训练中见过 |
| 配对比较 | 同一回合在两种条件下的结果成对比较 |
| bootstrap CI | 重采样估计的置信区间；"逐回合"把回合当单位，"场景聚类"把 11 个场景当单位 |
| McNemar 检验 | 配对二元结果（成功/失败）的显著性检验，看翻转 +/− 是否对称 |
| 翻转 +/− | 基线失败→干预成功的回合数 / 基线成功→干预失败的回合数 |
| pp | percentage point，百分点 |
| 等价边界 | 预注册的 ±2 pp；CI 完全落在其中才能说"等价" |
| 运行指纹 | 配置 + 源码哈希 + 模式等的组合，用于判断两次运行是否可比、能否续跑 |
| legacy / 固定基线入口 | 复用上游评测器的正式评测路径 |
| 通用 runner | `src/vln_robot` 的可组合框架，结果永远 `benchmark: false` |
| DAgger | 用专家纠正策略自身轨迹的数据聚合训练法；StreamVLN 自带脚本，有"≥3 m 时专家接管"规则 |
| G1–G5 | 2026-10-10 综述提出的五个候选研究缺口 |
| B1 / B2 / P2 | RSI 分支的三个候选形态 |
| ADR | Architecture Decision Record，设计决策记录 |

## 13. 常见问题

**问：JEPA 有作用吗？**
当前测试的 JEPA 检索关键帧停止核验器没有带来收益：SR 56.33%，ΔSR −0.05 个点 [−0.22, +0.11]，略低于最近关键帧证据的 +0.05 个点。这是该核验器设计的零结果，不能据此断言 JEPA 不能用于规划、表征学习或训练期。

**Q：为什么 `none` 掉了 43.7 个百分点，却不能说"记忆值 43.7 个百分点"？**
因为 `none` 同时去掉了信息和格式，而训练里"没有记忆块的非起始会话"从未出现，模型把它当成"回合刚开始"，于是 74.8% 的回合不停。保留格式、只去信息的 `current` 把超时率压回 18.6%，说明大半损失是格式效应。

**Q：既然 oracle 都没提升，记忆是不是没用？**
不是。`foreign` 换掉内容就掉 11.85 个百分点，`shuffle` 打乱顺序掉 3.97，说明内容和顺序都被用到。oracle 没提升说明的是"在现有自身帧里换一种选法"没有余量，这是针对 G2 的结论。

**Q：为什么 20 回合的结果不能用？**
n = 20 时 SR 的区间宽约 ±20 个百分点。全量跑完后，oracle 和 foreign 两个"信号"方向都反了。

**Q：为什么 oracle 和 foreign 不能当方法？**
它们用了参考路径（标准答案）来选帧或渲染，部署时拿不到。

**问：为什么 `hpc-madar` 还没有合并到 `main`？**
结果记录已经完成，但合并前还要通过双语审阅和发布检查。

**Q：为什么通用 runner 的结果都是 `benchmark: false`？**
它的种子规则和正式评测不同，也没有目标计分；没有建立逐回合协议等价。正式数字只从 `run_legacy.sh` 来。

**Q：能不能在 val_unseen 上继续调方法？**
不能。它已经被逐回合分析过，再调就成了开发集。用 train split 或独立开发集。

**Q：服务器上拉了新代码为什么旧运行续不上？**
指纹变了。先检出旧提交再 `--resume`，或者等运行结束再拉代码。

**Q：CLAUDE.md 为什么不放仓库根目录？**
`.gitignore` 默认排除根目录所有未列入白名单的文件。

## 14. 文件索引

| 想看什么 | 在哪 |
| --- | --- |
| 团队文档总入口 | [doc/README.zh-CN.md](README.zh-CN.md) |
| 架构与接口 | [architecture.zh-CN.md](architecture.zh-CN.md)、`src/vln_robot/contracts.py` |
| 研究状态总表 | [research_status.zh-CN.md](research_status.zh-CN.md) |
| 正式基线记录 | [experiments/2026-09-16_r2r_baseline.zh-CN.md](experiments/2026-09-16_r2r_baseline.zh-CN.md) |
| 804 失败分析 / 案例复核 / 方法对照 | `experiments/2026-09-17_*.zh-CN.md`；数据 `analysis/*_2026-09-17.json` |
| 交互看板（下载后本地打开） | [dashboard/index.html](dashboard/index.html) |
| 8 段基线演示视频 | [demos/2026-09-16/](demos/2026-09-16/README.zh-CN.md) |
| G1 实验记录（协议、修订、结果表） | `experiments/2026-10-10_g1_memory_probe.zh-CN.md`（online-debug） |
| G1 已发布分析 | `analysis/g1_memory_probe_{20,full_none,full_v2,full_v2_current}.{json,md,html}`（online-debug） |
| G1 并排视频 | `demos/2026-10-11_g1_memory_probe_20/`（online-debug） |
| 已完成的 HPC/G1 记录 | [experiments/2026-10-27_hpc_madar_streamvln.zh-CN.md](experiments/2026-10-27_hpc_madar_streamvln.zh-CN.md) |
| 停止核验与最终系统记录 | `experiments/2026-10-28_stop_verifier.zh-CN.md`、`experiments/2026-10-29_lookback_stopping.zh-CN.md` |
| DAgger-LoRA 记录与训练包装 | `experiments/2026-10-31_dagger_lora.zh-CN.md`、`integrations/streamvln/training/` |
| HPC、探针、恢复和集成代码 | `integrations/streamvln/slurm/`、`integrations/streamvln/scripts/`、`scripts/analyze_*`、`scripts/*lookback*` |
| 文献综述、G1 复盘与 RSI 建议、原始笔记 | `papers/memory_retrieval/`（online-debug） |
| 记忆优化文献综述（PR #2，10-22） | [research/README.zh-CN.md](research/README.zh-CN.md)、`research/memory_survey.zh-CN.md`、笔记 `research/notes/` |
| 最新总览页（10-14） | 共享文件夹 `doc/overview/2026-10-14_project_overview.html`（未提交）；10-12 版在 online-debug |
| StreamVLN 接入说明 | [integrations/streamvln/README.zh-CN.md](../integrations/streamvln/README.zh-CN.md) |
| LangMap 全部 | [integrations/langmap/README.zh-CN.md](../integrations/langmap/README.zh-CN.md)、`doc/workstreams/langmap_integration/`、[LangMap 验收记录](experiments/2026-10-15_langmap_public_acceptance.zh-CN.md)（PR #4 合并后均在 `main`） |
| 协作与公开边界 | [collaboration.zh-CN.md](collaboration.zh-CN.md)、[CONTRIBUTING.md](../CONTRIBUTING.md)、[SECURITY.md](../SECURITY.md) |
| 设计决策 | [decisions/0001-components-and-publication.zh-CN.md](decisions/0001-components-and-publication.zh-CN.md)、[decisions/0002-prompt-template-relaxed.zh-CN.md](decisions/0002-prompt-template-relaxed.zh-CN.md)（ADR 0002，放开提示词约束，PR #3） |

## 15. 协作环境备注

- Claude 项目 "vlm" 绑定了本仓库与共享文件夹 `VLM_Robot`；Xin 用中文沟通，回复用中文。
- 截至 2026-10-22，项目里的数据连接器（BigQuery、Hex、Atlassian、Amplitude、Definite）均连接失败；本项目不依赖它们。
- 项目对话到目前为止只确定了：用户 Xin、绑定仓库 VLM-Navigation、共享文件夹 VLM_Robot、数据连接器失败。所有研究内容都来自仓库和共享文件夹。

## 交接日志

- 2026-11-01 · `hpc-madar` 到达 `70cdcc1` · Madar M0–M4、G1 复现、停止/JEPA 后续、最终控制系统和 DAgger-LoRA 已完成。H200 的 M1 与 4090 基线等价；JEPA 检索对当前核验器为零结果；最终系统 SR 59.87%，DL-F SR 62.26%。独立验证、多 seed 和受限解码仍待完成。

- 2026-10-22 · Claude（项目线程"项目背景与共享记忆"）· 分支 `claude/project-thread-xlgb2b` · 通读 `main` / `online-debug` / `LangMap-Integration` 三个分支与共享文件夹（含未提交的 10-14 总览和 shuffle s0 分析），写成本文件并开 PR #1。没有运行任何实验。下一步见第 9 节。
- 2026-10-22 · Claude（同一线程）· 应 Xin 提问，把 6.6 节扩写为按提交的说明、对研究的具体帮助和控制器不匹配的提醒。PR #1 的 CI 在移植 `22c1fe2` 的视频白名单后全绿。
- 2026-10-22 · Claude（项目线程"记忆优化方法深度调研"）· 分支 `claude/project-thread-e4qhkx` · 六条线并行核实 Xin 列出的十篇记忆论文并上下追引（6 篇被误述或半误述：DecoVLN 的"纠错"是训练期纠正微调、MemoryVLN 真名/机制/venue 都对不上、ESceme 无 CVPR 2023 记录等），发现 ReInsVLN（arXiv 2610.26545）是文献中唯一在冻结 StreamVLN 全量 val_unseen 上的训练无关包装（靠改提示词，自家对照 +2.34 pp 且 CI 含零）；写成 `doc/research/memory_survey.zh-CN.md`（含 17 条 gap、8 个双 4090 候选方案排序、HPC 三臂 LoRA 方案）与 `doc/research/notes/`，同步到共享文件夹并开 PR。没有运行任何实验。待 Xin 决断：是否放开"提示词模板不变"的约束（综述第 6.2 节）。 PR #2 已于 2026-10-22 合并到 `main`（合并提交 2050eab）。
- 2026-10-25 · Claude（项目线程"记忆优化方法深度调研"）· 分支 `claude/project-thread-e4qhkx` · Xin 决定放开"提示词模板不变"的约束（原话："放开该约束"）。写成 ADR 0002（中英）并更新综述第 1、6、6.2、7.1、7.2 节（文本臂 1 提前到第 1–2 周的策略 GPU 空闲时段），开 PR #3，共享文件夹同步。工作设计按综述的选项 B；若 Xin 指定选项 C，需新 ADR。没有运行任何实验。
- 2026-10-25 · Claude（项目线程"项目背景与共享记忆"）· 分支 `claude/project-thread-xlgb2b` · 按调研线程的请求把 ADR 0002 记入第 4 节时间线、第 8.3 节实验协议、第 14 节文件索引和本日志。ADR 0002 的链接暂指向 PR #3；PR #3 合并进 `main` 后可改为相对链接 `decisions/0002-prompt-template-relaxed.zh-CN.md`。没有运行任何实验。
- 2026-10-25 · Claude（项目线程"项目背景与共享记忆"）· PR #1 由 Xin 合并进 `main`（`5af700e`），同日 PR #3（ADR 0002）与 PR #4（LangMap-Integration）也已合并。本次把 ADR 0002 与 LangMap 的链接改为相对链接、更新第 1 节与第 8.5 节的分支状态、补时间线行；共享文件夹副本同步。没有运行任何实验。下一步仍见第 9 节。
- 2026-11-03 · Claude（Claude Code）· 分支 `hpc-madar` · 在提交把 `hpc-madar` 合并进 `main` 的 PR 之前，先把 `main`（含 PR #5）合入 `hpc-madar`。本文件的冲突两边都保留：`main` 的 ADR 0002 与 LangMap 相对链接及 10-25 的合并记录，`hpc-madar` 的 HPC、最终系统与 DAgger-LoRA 各行；分支表改为 11-03 的状态。没有跑实验；11-01 之后新增的记录见 [experiments/README.zh-CN.md](experiments/README.zh-CN.md)。
- 2026-11-07 · Claude（Claude Code）· 分支 `hpc-madar` · 记录 CVPR 记忆研究的运行结果，由合作者用自己的账号按 `doc/cvpr_memory_runbook.zh-CN.md` 运行：StreamVLN 上 `oracle_distinct` −1.41 [−2.99, +0.22]；删除记忆后，第 28 层探针判断“3 m 内”的 AUROC 从 0.90 降到 0.54（“已到达”的状态依赖记忆块）；他的标准运行与 HPC-M1 在全部 1,839 个回合上相同。LightNav-0 上删除记忆后 99.95% 的回合从不停止，而黑帧（95.5%）或当前画面的副本（43.8%）都不能让它重新停下，这一点和 StreamVLN 不同。他遇到的两个启动问题已修复：`run_eval.sh` 现在让每个 `procs` rank 都在设备 0 上渲染（`c48361f`），`submit_legacy_slurm.sh` 会读取 `VLN_SLURM_EXCLUDE`（`a449103`，并加了测试）。
- 2026-11-07 · Claude（Claude Code）· 分支 `hpc-madar` · 在我们自己的账号下跑完 StreamVLN 的补充分析（操作手册第 9b 步）：重新跑一次记录第 28 层隐藏状态的 `none`（27 个一小时以内的作业，17.0 GPU 小时），在全部 1,839 个回合上与 HPC-M3 相同。直接在 `none` 上拟合的探针判断“已到达”的 AUROC 为 0.627（各房子 0.57–0.76），`uniform` 下是 0.901：按事先定的规则，删除记忆去掉了线性探针能读到的大部分到达信息，而不只是换了方向。记录见 `doc/experiments/2026-11-03_streamvln_memory_additions.zh-CN.md` 最后一节。
- 2026-11-07 · Claude（Claude Code）· 分支 `hpc-madar` · 为方便队友，加入了第 9b 步运行用的脚本（`integrations/streamvln/cvpr/`，账号和路径改为变量）、11 月 7 日的进度页（`doc/overview/2026-11-07_project_progress.html`）和 Claude 会话工作记忆的脱敏快照（`doc/claude_memory/`），都从 `doc/README.zh-CN.md` 链接。没有新实验。
- 2026-11-18 · Claude（Claude Code）· 分支 `hpc-madar` · 按 Xin 的要求加入 11 月 17 日的进度页（`doc/overview/2026-11-17_project_progress.html`：13 步全流程、课程报告每个说法的来源、包含 DL5、CVPR 补充运行与 RxR-CE 的阶段五），把 `doc/README.zh-CN.md` 的入口指向它，并更新 `doc/research_status.zh-CN.md` 的最终系统与 DAgger 两行（最终系统为 DL5-N 64.98；新增 RxR-CE 一行）；随后把 `hpc-madar` 合并进 `main`。本文件第 6、9 节仍停在 11 月 1 日，以 [experiments/README.zh-CN.md](experiments/README.zh-CN.md) 列出的记录为准。没有新实验。
- 2026-12-07 · Claude（Claude 对话）· 分支 `claude/final-report-docs` · 按 Xin 的要求，为课程报告的最终提交做了文档更新：根 README 现在给出报告的最终结果（表 1：最终系统 SR 56.39 → 64.98，加模块 67.05；RxR-CE +1.34），并链接复现指南、最终系统与 RxR-CE 的视频、实验记录和幻灯片。复现指南改为以 `main` 为阅读分支（自 PR #8 起其文件与 `hpc-madar` 相同），按现状写明测试数量（共 312 个；装有 NumPy 和 scikit-learn 时 309 个通过、3 个跳过），并说明提交的源代码包的组成（代码、指南、`doc/README`、`doc/experiments`、`doc/analysis` 和最终系统的六个视频；311 个文件，约 31 MB）。提交的报告和补充材料日期为 2026 年 12 月，链接指向 `main`。没有运行实验，结果没有变化。
