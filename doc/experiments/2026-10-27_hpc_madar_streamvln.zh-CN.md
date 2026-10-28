# 实验：把冻结 StreamVLN 评测迁到 Madar HPC（H200），继续 G1 后续实验

[English](2026-10-27_hpc_madar_streamvln.md) | 简体中文

## 标识与状态

- 作者：fangming（执行与记录：Claude）
- 日期：2026-10-27 起（Asia/Dubai）
- 分支：`hpc-madar`，由 `main@5af700e` 合并 `online-debug@c312f83` 而来（G1 的评测补丁、`memory_probe.py` 与配对分析都在 `online-debug` 上）
- 实验 ID：`HPC-M0` 至 `HPC-M3`，见下文子实验表
- 分类：M0 `diagnostic`；M1 `baseline`（跨硬件复现）；M2、M3 `diagnostic`（G1 记忆干预，`modified_config`：只改记忆槽内容）
- 状态：**进行中**，当前在 M0（环境搭建）
- 背景：[项目记忆第 9 节](../PROJECT_MEMORY.zh-CN.md)、[G1 实验记录](2026-10-10_g1_memory_probe.zh-CN.md)、[记忆优化综述第 7.2 节](../research/memory_survey.zh-CN.md)
- 审阅状态：草稿
- 维护方式：本文件是这一系列 HPC 运行的总记录。每完成一步在"运行日志"追加一行；结果和结论只在对应运行结束、复核后再写。中英两版同步。

## 为什么迁移、迁移什么

双 4090 服务器上每个全量模式约 6.2–6.5 h，大面积超时的模式（`none`）约 30 h。G1 还剩 `black`、`shuffle` seed 1、`reverse` 三个模式，之后综述第 7.2 节还排着 logprob 捕获、文本臂 1（ReInsVLN reminder-only 复现）和 STOP 闸门，合计十次以上全量运行。

Madar 的 GPU 分区有 9 个节点，每节点 8 张 H200（141 GB），作业上限 3 天，用 Slurm 调度。迁移范围只限**固定基线入口**（`scripts/run_legacy.sh` → `integrations/streamvln/scripts/run_eval.sh` → 打过补丁的上游评测器）。通用 runner 不在此范围内，它的结果仍然一律 `benchmark: false`。

## 预先确定的协议（写于任何 H200 结果之前）

### 子实验

| ID | 内容 | 分类 | 清单 | 配对对象 | 状态 |
| --- | --- | --- | --- | --- | --- |
| M0 | 环境与流水线验收：环境自检、模型加载、渲染、1 回合、20 回合；启动布局不变性检查 | diagnostic | 1 / 20 | — | 进行中 |
| M1 | H200 上的 `uniform` 全量，并与 4090 正式基线做跨硬件对照 | baseline（复现） | full（1,839） | 4090 的 `r2r_baseline_20260916_full` | 待运行 |
| M2 | G1 剩余三个模式，顺序 `black` → `shuffle` seed 1 → `reverse` | diagnostic | full | M1（同硬件、同软件栈） | 待运行 |
| M3 | 在 H200 上复跑已完成的 5 个 G1 模式（`none` / `oracle` / `foreign` / `current` / `shuffle` seed 0），得到同一硬件上完整的 8 模式阶梯；4090 结果作为跨硬件复现 | diagnostic | full | M1 | 已排队（M1、M2 结束后开始） |
| M4 | 文本臂 1：ReInsVLN reminder-only 的同机近似复现（ADR 0002，选项 B） | comparison（文本臂，单独成表） | 20（确定性）+ full | M1 | 已排队（补丁 v5，独立运行目录） |

### 关键约束：跨硬件结果不能直接配对

G1 的逐回合配对和"前 32 个动作必须一致"的确定性检查，都假设干预与基线跑在同一硬件、同一软件栈上。H200（Hopper，sm_90）与 RTX 4090（Ada，sm_89）的 bf16 矩阵乘和 FlashAttention kernel 不同，贪心解码遇到接近平票的 token 时可能选出不同动作。所以：

1. H200 上的任何干预只与 H200 的 `uniform`（M1）配对，不与 4090 基线配对。
2. M1 本身单独作为"跨硬件复现"报告，不并入 G1 阶梯。
3. 4090 上已完成的 5 个 G1 模式仍按原记录与 4090 基线配对；不把两种硬件的 ΔSR 混在同一列里。

### M1 的终点与判据

- 4090 侧的逐回合结果取自仓库内 `doc/analysis/failure_modes_2026-09-17.json`：804 个失败回合逐条列出（含步数、终距、类别），其余 1,035 个为成功。因此成功与否可以逐回合配对；4090 的逐回合动作序列不在仓库里，动作级比较只有在拿到 4090 服务器的 `rank_*.jsonl` 后才做。
- 主终点：配对 ΔSR（H200 − 4090），逐回合 bootstrap 95% CI（2,000 次）、按 11 个场景聚类的 bootstrap CI、exact McNemar。等价边界沿用 G1 的 ±2 pp。
- 次终点：SPL、OSR、超时率、停止者内 SR、强制停止 SR、入圈后停错数；4090 失败回合上步数与终距逐回合完全一致的比例。
- 预期：不会逐位一致；SR 落在 56.28 ± 2 pp 以内。
- 停止条件：若 ΔSR 的 CI 越出 ±2 pp，先排查环境差异（依赖版本、tokenizer 修复、补丁、渲染器），不启动 M2。

### M2 的终点与判据

- 每个模式与 M1 逐回合配对，终点与 G1 相同：ΔSR 及两种 CI、exact McNemar、翻转 +/−、超时率、停止者内 SR、强制停止 SR、入圈后停错数、从未 STOP 数、首次分歧步分布、步数中位数。
- 确定性检查：每个模式所有回合的前 32 个动作必须与 M1 完全一致。
- 预注册预测：沿用[综述第 4.7 节](../research/memory_survey.zh-CN.md)的预测表（`black` SR 推算 30–40；`reverse` 比 `shuffle` 更负，推算 −5 至 −12 pp；`shuffle` seed 1 落在 seed 0 的 CI [−5.82, −2.17] 内）。结果出来后逐项并列"预测 vs 观测"。
- 注意：上述预测相对的是 4090 基线 56.28；M2 的 ΔSR 相对 M1。若 M1 与 4090 不等价，预测表只作方向参考。

### 修订 2026-10-27 21:40（写于任何 H200 结果之前）

GPU 分区整体占满，每个作业都要排队数小时。为节省排队时间，M1 与 M2 的三个模式在 M0 通过后**并行**运行（Slurm 依赖 `afterok:M0`）。M2 与 M1 同硬件、同软件栈，配对本身不依赖先后顺序；分析顺序不变：先做 M1 的跨硬件等价检查，通过后才分析 M2。若 M1 不通过，M2 的结果作废，排查原因后重跑。正式运行的布局为 1 张 H200、每卡 3 个进程（M0 的 `20_p3` 检查覆盖此布局）。

### M4（文本臂 1）的协议（写于实现与运行之前）

ReInsVLN（arXiv 2610.26545）只描述了提醒的内容（"让导航器对照原始指令回顾可用的历史，随后复述该指令"）和调度（每回合第 2、13 次决策调用），没有给出原文、插入位置和计数方式。本臂是按该描述的**近似复现**，以下措辞与位置是本项目的选择，经用户确认：

- 注入文本（逐字，`{instruction}` 为回合指令原文）：`Review your historical observations against the original instruction before choosing the next actions. The instruction is: {instruction}`
- 调用计数：每回合从 1 开始数 `model.generate` 调用，跨 32 步会话不重置；第 1 次是第 0 步的完整提示。只在第 2、13 次调用注入，其他调用与基线完全相同。
- 位置：会话中途的调用里，基线的 user 内容只有"连接词 + `<image>`"（如 `you can see <image>.`），本臂在其前插入注入文本；若第 2 或 13 次调用恰为会话首调用，注入文本接在记忆句之后、连接词与 `<image>` 之前。连接词仍按原随机规则抽取，随机数序列与基线一致。
- 不改记忆槽、动作解析、步数上限与计分；文本、调度与位置写入运行指纹并入库。
- 配对对象：M1。第 1 次调用的输入与 M1 相同，所以每回合第一段动作（≤4 个）必须与 M1 一致，作为本臂的确定性检查；另按 ADR 0002 在 20 回合清单上用相同种子重复运行两次，动作必须逐回合一致（只验确定性，不作解释）。
- 终点：与 G1 相同（ΔSR 及两种 CI、exact McNemar、翻转 +/−、超时率、停止者内 SR、强制停止 SR、入圈后停错、从未 STOP、首次分歧步）。另报告净增益的来源：首次分歧发生在第 2 次调用之后、第 13 次之前（早期登记）还是第 13 次之后，对应 ReInsVLN 自述"11 个净成功中 7 个在初始登记阶段"的问题。
- 判读（预先写定）：ΔSR 的逐回合 CI 下界 > 0 且 exact McNemar p < 0.05 记为"增益复现"；点估计 ≥ +3 pp 记为"量级接近"（ReInsVLN reminder-only 为 +5.17 pp）；否则记为"未复现"，并把差异写入机制章节。增益若复现，按综述第 6.2 节再加一组等长无关文本的内容匹配对照。

### M0 的判据

- 环境自检与模型加载通过；Habitat 的 EGL 渲染器报告为 NVIDIA；每个进程的模型与渲染上下文落在同一张卡上（`nvidia-smi` 核对）。
- 启动布局不变性：同一个 20 回合清单分别用 (a) 1 卡 1 进程、(b) 多卡每卡 1 进程、(c) 每卡多进程运行，动作序列必须逐回合完全一致。若 (b) 或 (c) 与 (a) 不一致，正式运行只用 (a) 的布局，并在此记录原因。
- 20 回合的结果只用于验收管线，不进入任何判读。

### 固定不变的部分

清单生成规则与种子 20260915（`full.json` 的 SHA256 与 4090 记录核对）、逐回合种子规则、提示词模板、动作解析、500 步上限、计分、上游提交 `e48f6ff`、权重 revision `f1f76c6`、tokenizer 修复（取自 `1a96b9d` 的 6 个文件）、依赖锁定（`integrations/streamvln/configs/constraints.txt`）。

### 允许改变的部分（属于工程，不属于实验因素）

- 启动方式：Slurm 作业代替 tmux；GPU 数与每卡进程数可变。前提是 M0 的布局不变性检查通过。
- 运行指纹：仍然记录全部源码哈希、依赖、模型与场景身份。另外记录硬件标识（GPU 型号、驱动、CUDA），使 H200 与 4090 的运行不会被误当作同一条件。

## 可复现设置（去敏）

- 运行目录：`$VLN_RUNTIME_ROOT`，位于 HPC 组项目盘，不入库；Slurm 账户在提交时用 `--account=<project>` 指定，具体值只写在被忽略的 `.local/paths.env` 里。
- 软件：与 4090 相同的锁定版本。HPC 实装：Python 3.9.23（conda-forge）、Torch 2.1.2+cu118、torchvision 0.16.2+cu118、Transformers 4.45.1、tokenizers 0.20.3、accelerate 0.28.0、numpy 1.26.1、Habitat-Sim 0.2.4（aihabitat `py3.9_headless_bullet`）、Habitat-Lab `1639e1a`；`pip check` 无冲突。H200 上的驱动版本待作业内记录。
- 包管理：登录节点没有 Conda 和 CUDA 工具链。安装 Miniforge（下载后执行安装脚本）被本机的安全审查拦截，改用用户本机已在用的 micromamba 2.9.0 可执行文件（SHA256 `366cd9cd…afb3e3`，原样拷贝）。
- FlashAttention：官方预编译 wheel `flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp39-cp39-linux_x86_64.whl`，SHA256 `b9e51701…ba7a2e`。这是有 CUDA 的机器上 `pip install flash-attn==2.6.3` 会下载的同一构建；4090 服务器当时是否从源码编译未记录。
- 数据：标注 `val_unseen.json.gz` 的 SHA256（`d173d802…`）与 `full.json` 清单的 SHA256（`cfdb8642…`）都与 4090 基线记录一致；11 个场景的原配 navmesh SHA256 与 `failure_modes_2026-09-17.json` 中记录的逐一一致。GLB 文件的哈希仓库里没有记录，来自同一官方归档并通过 ZIP CRC 校验。
- 代码：`hpc-madar` 分支；每次运行的 `run_metadata.json` 记录完整指纹。
- 两套运行目录：M0–M3 用补丁 v4 的主运行目录，代码冻结；M4 用补丁 v5，放在第二个运行目录，配一个独立的代码检出。第二个运行目录有自己的 StreamVLN 检出，环境、权重、数据、清单、Habitat 配置和模型完整性记录都用符号链接指向主运行目录，所以两边指纹中的标注、配置、模型与硬件身份相同，可以配对；源码哈希不同，如实区分 v4 与 v5。
- 存储：本项目在个人文件夹内共约 31 GB（2026-10-27 22:55）：主运行目录 30 GB（缓存 22 GB，主要是约 20 GB 的模型权重；环境 6.7 GB；场景与标注 0.7 GB；上游源码 0.3 GB），第二个运行目录 30 MB（其余为符号链接），两个代码检出各约 216 MB。组配额 2 TB。
- 操作注意：登录节点的 shell 对每条命令装了记录到 syslog 的 DEBUG trap。ssh 单行命令若以 `set -e` 开头，会在执行任何命令前退出；作业脚本是新进程，不受影响。
- C++ 运行库：HPC 上的作业通过 `.local/paths.env` 里的 `LD_PRELOAD` 预加载环境自带的 libstdc++（conda-forge `libstdcxx 16.2.0`），因为系统那份（GCC 11.4.1）缺少环境中 `libLLVM-14` 所需的 `GLIBCXX_3.4.30`（见运行日志 2026-10-28 02:41）。4090 服务器是 Ubuntu 24.04，系统 libstdc++（GCC 14）足够新，同样的加载顺序在那里会用系统那份而不报错；那些运行实际加载的是哪一份没有记录。因此 C++ 运行库是两套软件栈之间又一处差异，与 GPU、驱动和重建的环境一起，由 M1 的跨硬件对照覆盖。

## 阻塞与待决事项

| # | 事项 | 状态 |
| --- | --- | --- |
| B1 | HPC 上没有 MP3D 场景。需要 11 个 val_unseen 场景的 `.glb` 和原配 `.navmesh`：要么提供官方 `download_mp.py`（`scripts/prepare_mp3d.py` 只解析其中的资源地址，按需下载 22 个文件），要么从 4090 服务器拷贝 | **已解决**（2026-10-27）：用户提供了官方脚本的获取方式（地址受许可约束，不入库）；按需下载 11 个场景共 663 MB，navmesh 哈希与 4090 一致 |
| B2 | 4090 基线的逐回合动作序列不在仓库中；M1 的动作级比较需要 4090 服务器上该运行的 `rank_*.jsonl` | 可选 |
| B3 | M3（在 H200 上复跑已完成的 5 个 G1 模式）是否要做 | **已决定**（2026-10-27，用户）：补跑全部 5 个，排在 M1、M2 之后 |
| B4 | 文本臂 1 的提醒语：ReInsVLN 未公开原文与插入位置 | **已决定**（2026-10-27，用户）：采用下文 M4 的草案措辞 |
| B5 | `hpc-madar` 是否推送到 GitHub | 用户决定暂不推送，留在本地 |
| B6 | 计算节点上无法导入 Habitat：系统 libstdc++ 比环境中 `libLLVM-14` 所需的旧 | **已解决**（2026-10-28）：预加载环境自带的 libstdc++（见运行日志） |
| B7 | H200 上 M0 的每次 20 回合运行都以 SIGABRT 中止（无错误信息），且每步约 5 秒而不是约 0.3 秒 | **基本解决**（2026-10-28）：同一代码在另一节点上以每步 0.20 秒干净地跑完 20 个 GPU 渲染回合，动作完全一致，所以所有作业都排除节点 `gpu-0912-04`；待节点探测 1510006 与 M0 1509994 确认。M0 通过前 M1–M4 不会开始 |
| B8 | H200 上的正式运行是否改用 Mesa llvmpipe 而不是 GPU 渲染。这会使渲染器与 4090 的运行不同（M1 届时同时度量硬件与渲染器的差异），并需要修订 M0 判据"Habitat 的 EGL 渲染器报告为 NVIDIA" | **健康节点上 GPU 渲染正常时不需要**（见 B7）。在计算节点上用 llvmpipe 还得显式选中 Mesa 的软件 EGL 设备；是否切换仍由用户决定 |
| B9 | 课程报告的主结果 | **已决定**（2026-10-28，用户）：proposal 中的停止核验器，截止时间两周以上；在单独的[记录](2026-10-28_stop_verifier.zh-CN.md)中预注册，与 M1 配对。Overleaf 上的报告已按"主结果 + 消融"重排，结果待填 |

## 运行日志

| 时间（Asia/Dubai） | 事项 | 结果 / 证据 |
| --- | --- | --- |
| 2026-10-27 20:50 | 读综述、项目记忆、G1 记录与 `online-debug` 代码；登录 Madar（Rocky Linux 9.4）；GPU 分区 9 节点 × 8 H200，作业上限 3 天 | — |
| 约 21:00 | 建分支 `hpc-madar`：`main` 合并 `online-debug`，3 处冲突均为索引行或注释，双方保留；本地单元测试 147 项通过（5 项跳过），看板检查与暂存区公开检查通过 | 合并提交 `6e9043e` |
| 约 21:05 | 用户提供 MP3D 官方下载脚本的获取方式，B1 解除 | — |
| 21:06–21:10 | 代码同步到 HPC；`bootstrap_legacy.py` 取得 StreamVLN `e48f6ff`（打补丁 v3）与 habitat-lab `1639e1a`；`prepare_data.py` 下载标注、生成清单，哈希与 4090 一致 | 见"可复现设置" |
| 21:10–21:30 | 用 micromamba 建环境（见"可复现设置"）；MP3D 按需下载 11 个场景；StreamVLN 权重开始下载 | `pip check` 无冲突 |
| 21:20 | 提交 1 GPU 的节点探测作业（Slurm env、驱动、EGL 设备）。GPU 分区 9 个节点全部占满，预计开始时间在数小时后 | 作业 1509185 |
| 21:30 | 启动器改造完成（`--launcher procs`、`--procs-per-gpu`、补丁 v4、GPU 型号入指纹、Slurm 脚本、`compare_runs.py`）。HPC 上 CPU 回放 harness（v3 对 v4）9/9 通过，`uniform` 的模型输入与动作与 v3 逐项相同；150 项单元测试在锁定的 Python 3.9 环境通过 | 提交 `003825a` |
| 21:40 | 权重下载完成（20 个文件、19.6 GB，逐个哈希校验）；全量预检通过；动作串各为单个 token（STOP 50669、↑ 76286、← 71858、→ 51018）。取消独立探测作业，提交 M0 验收作业，并以 `afterok:M0` 排队 M1 与 M2 三个模式（1 张 H200、每卡 3 进程、12 CPU、192 GB）。**运行相关代码在 HPC 上冻结于提交 `ebd2e13`（运行时补丁 v4），直到 M1、M2 全部完成**：排队作业在开始时才读取脚本，续跑也要求指纹不变 | M0 1509213；M1 1509214；M2 black 1509215、shuffle s1 1509216、reverse 1509217 |
| 21:55 | 用户决定：M3 补跑全部 5 个模式；文本臂 1 采用草案措辞；分支暂不推送。M3 五个作业以 `afterany`（M1、M2）排队；M4 协议写定 | M3 none 1509243、current 1509244、oracle 1509245、foreign 1509246、shuffle s0 1509247 |
| 22:20 | 文本臂代码（补丁 v5、`prompt_arms.py`、`analyze_text_arm.py`、`text_arm_check.sbatch`）完成并提交；HPC 上 harness 11/11。建立第二个运行目录与代码检出，引导出补丁 v5 的 StreamVLN，主运行目录复核仍为 v4。M4 的 20 回合确定性检查以 `afterok:M0` 排队（臂运行两次须一致；`none` 须复现 M0 的 `20_p1`），全量文本臂以 `afterok:检查` 排队。另修复 `test_benchmark_pipeline` 中两处在 NFS 上出现的读写竞争（只改测试的等待条件） | 提交 `20627b8`；M4 检查 1509296，全量 1509297 |
| 22:35 | 补齐分析工具：`analyze_cross_hardware.py`（M1）、`analyze_text_arm.py`（M4）、`analyze_decision_logprobs.py`（综述候选 3：按会话的 STOP 概率曲线、执行 STOP 时置信度对圈内/圈外的 AUROC、解码一致性检查），均有单元测试。全部 12 个作业在队列中，M0 预计开始时间约 2026-10-28 07:50（GPU 分区满载）；M1、M2 在 M0 通过后开始，M3 在 M1、M2 之后，M4 在其确定性检查通过后 | 提交 `d870a3e` |
| 22:50 | 用户明确：`/dpc/kuin0164` 是课题组目录，只能在其中的个人文件夹内工作。核查：组目录下我们只拥有这个个人文件夹，其余位置没有写入。唯一的外溢是 micromamba 建环境时在个人家目录写下的环境登记文件 `~/.conda/environments.txt`（只含本项目环境路径），已删除；`setup_env.sh` 改为给 micromamba 一个运行目录内的私有 HOME，实测不再写家目录 | — |
| 2026-10-28 02:41–02:42 | M0（作业 1509213）比预计早约 5 小时开始，63 秒后失败。环境自检的 GPU 部分通过（bf16 矩阵乘、因果 FlashAttention），并在 CUDA 设备 0 上找到一个 EGL 设备；但 `habitat_sim`、`habitat`、`habitat_baselines` 导入失败，每个评测进程都在第一回合之前退出于 `import quaternion`（五次运行均为 0 回合）；`compare_runs.py` 随后在空运行上中止。原因：pip 版 Torch 的 `libtorch_cpu.so` 只带 `RUNPATH $ORIGIN`，`import torch` 会先于任何 conda 库加载系统的 libstdc++（GCC 11.4.1，最高 `GLIBCXX_3.4.29`）；之后 `quaternion` → `numba` → `llvmlite` 加载环境里的 `libLLVM-14.so` 时缺 `GLIBCXX_3.4.30`（环境自带的是 conda-forge `libstdcxx 16.2.0`，最高 `3.4.36`）。此前 HPC 上的检查（文件预检、CPU harness、单元测试）都没有在 Torch 之后导入 Habitat，所以只有 M0 能发现。M1、M2 与 M4 检查保持排队（`DependencyNeverSatisfied`），没有任何运行用到这套坏环境 | `hpc_m0_environment_check.json`、`ranks/rank_0.log`；输出已移到 `outputs/attempts/m0_1509213/` |
| 02:50 | 修复：两个 HPC 检出中被 git 忽略的 `.local/paths.env` 预加载环境自带的 `libstdc++.so.6`（`LD_PRELOAD`；激活脚本被重复 source 时只加一次，已有条目保留）。登录节点上两个检出的 `torch` → `quaternion` → `habitat_sim` → `habitat` → `habitat_baselines` 与评测器 `--help` 均可导入，libstdc++ 与 libgcc_s 都来自环境。没有改动任何入库文件：冻结检出仍是干净的 `ebd2e13`，`paths.env` 和激活脚本都不在运行指纹里。用相同命令、相同运行 ID 重新提交 M0；M1、M2 与 M4 检查用 `scontrol update` 改为依赖新的 M0（保留原提交时间），M3 与 M4 全量不变 | M0 1509657（预计 03:28 开始） |
| 02:52–03:58 | M0 第 2 次（作业 1509657，同一节点）。通过：环境自检（全部导入、bf16 与 FlashAttention、CUDA 0 上的 EGL 设备）、模型加载、GPU 渲染（`Renderer: NVIDIA H200/PCIe/SSE2`，OpenGL 4.6.0，驱动 580.95.05；`nvidia-smi` 显示每个进程的计算与图形上下文 `C+G` 都在 GPU 0）、带视频的 1 回合运行。失败：四次 20 回合运行全部以 SIGABRT 结束（退出码 134，有 core dump），日志里没有任何错误信息：`20_p1` 与 `20_nolp` 都在完成 3 个回合后、第 4 回合开始时中止；`20_p2` 每个 rank 完成 1 个回合后中止；`20_p3` 一个回合都没完成；同一次运行的各 rank 在 30–90 秒内相继中止。因此布局比较无法进行。此外每步约 5.2 秒，很慢（4090 含模型约 0.29 秒/步），而模型每次调用只要约 0.2 秒；整个作业平均只用了 12 个 CPU 中的 1.4 个（65 分钟内 CPU 时间 1 小时 34 分），RSS 峰值 27.7 GB（上限 192 GB），每进程显存稳定在 16–24 GB。已在登录节点排除：trace 写入（在 `/dpc` 上追加加 fsync 约 1 毫秒）、深度滤波与图像预处理（12 个 CPU 上分别 13 毫秒和 3.5 毫秒）。尚未解释：每种布局下 torch 都报告 24 个 intra-op 线程，而启动器把 `OMP_NUM_THREADS` 设为 12、6、4。在多次运行中都完成的回合：1460 在 `one`、`p1`、`p2`、`nolp` 中完全一致；730 在 `p1` 与 `nolp` 中一致；495 在 `p1` 与 `nolp` 中一致，但在 `p2` 中从第 41 步（共 45 步）起不同（它在那里是 rank 1 的第一个回合，在 `p1` 中是第二个）。这些回合都不作解释（M0 规则） | `outputs/hpc_m0_*`，Slurm 日志 `streamvln-m0-1509657.out` |
| 04:20 | 从开发检出（补丁 v5、臂 `none`、同一环境）提交诊断作业：只渲染不加载模型的基准（每个传感器的绘制与回读，分别在无 CUDA 上下文、有 CUDA 上下文、CUDA 内核运行时测），一次带采样的评测（线程、内存、打开文件数、GPU 状态，以及每分钟一次的 Python 与原生调用栈），最后取节点上的 core dump 记录与内核消息。M1、M2 与 M4 检查又在等一个失败的 M0（`DependencyNeverSatisfied`） | 作业 1509818（预计 09:59 开始）；提交 `2ccb093` |
| 04:20–04:40 | 在登录节点（固定 12 个 CPU，无 GPU）上：当 `gpu_device_id` 为 −1 时，这一 habitat-sim 构建可以经 Mesa llvmpipe 渲染（`Renderer: llvmpipe (LLVM 17.0.6)`，OpenGL 4.5，Mesa 23.3.3）。一次观测（RGB 加深度）在 12 个光栅线程下 20–34 毫秒，4 个线程 44–79 毫秒，1 个线程 145–281 毫秒，且 12、4、1 线程下的画面逐位相同。在 Mesa 下 habitat-sim 默认把 Basis 纹理转成 ASTC；隐藏 ASTC 扩展后转成 BC7，与 NVIDIA 驱动下相同。找到 24 个 torch 线程的来源：创建 Habitat 模拟器时会以进程 CPU 数的两倍调用 `omp_set_num_threads`，而 torch 以全局方式加载其 OpenMP 运行库，于是 torch 的线程数也随之改变（12 → 24）；4090 服务器上同样如此，且这里不影响数值（评测器中 torch 的 CPU 运算都是逐元素的）。新增可选的 `--renderer llvmpipe`（Mesa 的 EGL vendor、BC7、每进程 `LP_NUM_THREADS`、模拟器设备 −1）；渲染器写入指纹，G1 配对拒绝混用渲染器（没有该字段的运行视为 `gpu`）。默认的 GPU 路径不变。一项源码协议测试自补丁 v4 起一直失败，因为它要求 `generate` 调用与上游逐字相同；现在只放行 `output_logits` 这一个参数。测试：本地 162 项、HPC 上 11 项集成测试与 11 项 CPU harness 均通过。诊断作业已替换（取消 1509818），新作业还会保存两种渲染器的画面，并用 llvmpipe 以每卡 1 进程和 3 进程各跑 20 回合 | 作业 1509860；提交 `b8389e0`、`86f4667` |
| 04:39–04:48 | 诊断作业在节点 `gpu-0911-03` 上运行（两次 M0 都在 `gpu-0912-04` 上）。那里的 GPU 渲染很快：一次完整观测（RGB 加深度）1.2–3.5 毫秒，`env.step` 1.8–3.4 毫秒，持有 18 GB CUDA 上下文时以及 CUDA 矩阵乘运行时都不变，所以步子慢并不是 H200 本身造成的。带采样的 GPU 渲染 20 回合评测（补丁 v5、臂 `none`）含模型加载共 410 秒、以退出码 0 结束，没有任何中止。期间进程占满一个 CPU 核，GPU 利用率 0–9%；调用栈采样落在上游 `preprocess_qwen` 的分词器 deepcopy（单独计时约每次决策调用 0.3 秒）、加载场景时的纹理转码和深度处理上。llvmpipe 基准与两次 llvmpipe 评测都在 30 秒内失败（原因尚未查看）。尚未核对：这 20 个回合与 M0 已完成回合的动作是否逐个一致。当前假设：故障在节点 `gpu-0912-04`，而不是 H200 这种卡。随后与 Madar 的连接中断（其登录主机名只能经 KU 内部 DNS 解析） | 第二个运行目录下 `outputs/diag_1509860` |
| 05:40–05:50 | 连接恢复（VPN）。`gpu-0911-03` 上 GPU 渲染的诊断运行跑完全部 20 个回合：1,827 步共 365 秒，每步 0.20 秒（4090 约 0.29 秒），每次模型调用 0.159 秒。回合 1460、495、730 的动作与 M0 第 2 次（`p1` 与 `nolp`，冻结的补丁 v4，在 `gpu-0912-04` 上）完全相同：补丁 v5 加臂 `none` 在这些回合上复现了 v4，那个慢节点也没有改变任何决策，只是慢了约 18 倍（回合 1460：289 秒对 16 秒）。`p2` 下回合 495 仍从第 41 步起不同；是节点还是布局造成的，由下一次 M0 判断。llvmpipe 在计算节点上失败，是因为 Mesa 的 EGL 先列出 GPU 的 DRM 设备而又无法初始化（NVIDIA 的 DRM 节点没有对应的 Mesa 驱动；其他 GPU 的设备文件被作业的 cgroup 拒绝访问）。既然健康节点上 GPU 渲染正常，llvmpipe 选项不再推进。以相同命令提交 M0 第 3 次，排除 `gpu-0912-04`；M1、M2 与 M4 检查改为依赖它，所有排队作业都排除该节点（`scontrol update … ExcNodeList`）。第 2 次的输出在 `outputs/attempts/m0_1509657/`。另提交一个固定在 `gpu-0912-04` 上、限时 30 分钟的诊断，直接检验该节点 | M0 1509994；节点探测 1510006 |

## 结果

尚无。

## 证据、结论与限制

尚无。
