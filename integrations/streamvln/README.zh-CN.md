# StreamVLN 固定基线接入

[English](README.md) | 简体中文

此目录保存可移植的安装、数据准备、模型检查、评估工程脚本和上游补丁。
源码版本见 [upstream.lock.json](upstream.lock.json)，依赖见 [configs](configs/)。
上游完整仓库、数据、权重和运行证据保存在外部运行目录；不会随本代码库发布。

## 已有部署

在仓库根目录配置 `.local/paths.env`，然后：

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py --check-only
bash scripts/run_legacy.sh --stage one --run-id r2r_one --gpus 1 --preflight-only
```

桥接入口执行本仓库中的脚本，并复用运行目录的模型、数据和受控配置。
代码移动会改变运行指纹，请使用新的 run ID；历史运行应继续使用对应历史代码恢复。

## 新成员首次建立完整环境

核心接口和 Grid 测试不需要以下环境。这套固定安装方案用于 Linux/CUDA 11.8 的 StreamVLN 适配。
在有足够空间的外部磁盘配置运行目录，并在 `.local/paths.env` 中设置已有 Conda 的
`VLN_CONDA_SH` 后执行。首次安装需要 Conda 初始化脚本；仅复用已有环境时可以省略。

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
python scripts/prepare_public_scene.py
```

`bootstrap_legacy.py` 获取锁定提交、应用评估补丁，并保留已经存在的不同配置或冲突源码。
安装脚本运行在子 shell，安装后再次激活才能让父 shell 的 `python` 使用刚建立的项目环境。
安装脚本在独立 prefix 中安装；模型下载按官方仓库 revision 和哈希校验。
`prepare_data.py` 生成固定 R2R 清单与运行目录内的绝对路径配置，**不会下载 MP3D 场景**。
MP3D 场景需团队取得官方访问材料后准备。访问脚本和来源记录只放在外部运行目录的
`private/mp3d_access/`，不要提交到 Git。已获授权的成员可执行：

```bash
python scripts/prepare_mp3d.py \
  --official-script "$VLN_RUNTIME_ROOT/private/mp3d_access/download_mp.py" \
  --scans-index "$VLN_RUNTIME_ROOT/private/mp3d_access/scans.txt" --workers 2
```

包装器读取官方脚本中的资源定义，通过条件 HTTP Range 获取固定验证清单所需的
GLB 与原始 navmesh，支持中断续传。它不执行官方脚本的主函数，也不重新生成导航网格。
进度保存在运行目录的 `docs/mp3d_download.json`；逐文件检查 ZIP CRC，并记录本地 SHA256。
本地 SHA256 是后续复核依据，不是官方发布的哈希。

## 正式基线顺序

```bash
bash scripts/run_legacy.sh --stage one --run-id r2r_one --gpus 1 --save-video
bash scripts/run_legacy.sh --stage 20 --run-id r2r_smoke20 --gpus 1 --save-video
```

逐阶段验收，完成后再启动下一条。缺失场景时预检查以非零退出码停止。
`--foreground` 可在已有持久会话中前台运行。单回合与 20 回合通过实际轨迹和视频验收后，
用持久监督进程执行双卡 200 → 全量；监督器核对退出码和完整有效记录，导航成功率为零也属于有效测试结果：

```bash
python scripts/run_benchmark_pipeline.py start --pipeline-id baseline_v1 \
  --stages 200 full --completed-stage one=r2r_one \
  --completed-stage 20=r2r_smoke20 --video-stages one,20
python scripts/run_benchmark_pipeline.py status --pipeline-id baseline_v1
python scripts/run_benchmark_pipeline.py stop --pipeline-id baseline_v1
python scripts/run_benchmark_pipeline.py resume --pipeline-id baseline_v1
```

只在需要暂停时执行 `stop`，不要把以上四行当作连续启动步骤。
200 回合完成后会保存全量资源估计，随后继续评估。
每个阶段使用独立目录；监督状态与历史尝试保存在 `outputs/pipelines/baseline_v1/`。
单独运行也可使用 `--stage 200 --gpus 0,1` 或 `--stage full --gpus 0,1`。
恢复使用原配置、代码和设备分工，加 `--resume`；汇总要求完整覆盖：

```bash
python integrations/streamvln/scripts/summarize_results.py \
  --run-dir "$VLN_RUNTIME_ROOT/outputs/baseline_v1_full" --require-complete
python -m unittest discover -s integrations/streamvln/tests -p 'test_*.py' -v
```

## 记忆干预诊断（G1）

`run_eval.sh --memory-mode uniform|none|recent|oracle|foreign|current|shuffle|reverse|black [--memory-seed N]` 只改变每段 32 步会话开始时 8 个记忆槽的内容；
默认值 `uniform` 即上游规则。该模式计入运行指纹，汇总文件会把其他模式标记为诊断干预。补丁 v2 引入此选项；
已打过 v1 补丁的运行目录用 `python scripts/bootstrap_legacy.py --upgrade-patch` 升级，它只会反向撤销已记录的 v1 补丁，
不会重置其他修改。无需 GPU 或模拟器即可验证补丁后的评测器：
`python integrations/streamvln/tests/memory_probe_harness.py --upstream "$VLN_STREAMVLN_ROOT"`。
协议、命令与判读规则见 [G1 实验记录](../../doc/experiments/2026-10-10_g1_memory_probe.zh-CN.md)。

## HPC（Slurm）运行

集群登录节点只有 micromamba、没有 CUDA 工具链时（例如 Madar），在 `.local/paths.env` 中设
`VLN_MAMBA_EXE`（micromamba 可执行文件）和 `VLN_FLASH_ATTN_WHEEL`（官方预编译的
`flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp39` wheel，即有 CUDA 的机器上
`pip install flash-attn==2.6.3` 会下载的同一文件），`setup_env.sh` 的其余步骤不变。
Slurm 账户写在同一文件的 `VLN_SLURM_ACCOUNT` 中。

集群的系统 libstdc++ 比环境里的旧时（Madar 的 EL9 节点是 GCC 11），Torch 会先加载系统那份，
随后 Habitat 的 `quaternion` → `numba` → `libLLVM-14` 因找不到 `GLIBCXX_3.4.30` 而导入失败。
在 `.local/paths.env` 中预加载环境自带的那份：

```bash
case ":${LD_PRELOAD:-}:" in
  *":$VLN_ENV_PREFIX/lib/libstdc++.so.6:"*) ;;
  *) export LD_PRELOAD="$VLN_ENV_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" ;;
esac
```

作业内用 `--launcher procs` 启动：每个 rank 一个独立进程，不建进程组，所以多个 rank 可以共用一张 GPU
（`--procs-per-gpu`）。逐回合种子只由回合键决定，rank 划分本不应改变结果；每种新布局仍要先用
`scripts/compare_runs.py` 在 20 回合清单上核对动作逐回合一致。

```bash
# 一次分配内：环境与 EGL 检查、1 回合带视频、20 回合多种布局及关闭 logprob 的一致性核对
sbatch --account="$VLN_SLURM_ACCOUNT" --output="$VLN_RUNTIME_ROOT/logs/slurm/%x-%j.out" \
  integrations/streamvln/slurm/acceptance.sbatch hpc_m0
# 正式运行；超时或中断后用相同参数加 --resume 重新提交
bash scripts/submit_legacy_slurm.sh --gpus-per-job 1 --time 12:00:00 -- \
  --stage full --run-id NAME --procs-per-gpu 3 [--memory-mode MODE] [--resume]
```

Hopper GPU（H100/H200）只有极少的单元能做光栅化，在 Madar 上用 GPU 渲染每步约 5 秒。
`--renderer llvmpipe` 改用 Mesa 的软件光栅器在作业的 CPU 上渲染（策略模型仍在 GPU 上；Basis 纹理与
NVIDIA 驱动下一样转为 BC7；画面与线程数无关）。它的画面与 GPU 渲染不同，所以渲染器写入指纹，
llvmpipe 的运行只与 llvmpipe 的运行配对。`integrations/streamvln/slurm/diagnose.sbatch` 可在新机器上测量两种渲染器。

运行指纹记录 GPU 型号与算力版本，`analyze_memory_probe.py` 默认拒绝把不同硬件的运行配对。
补丁 v4 还在每次生成的 trace 中记录决策对数概率（`decision_logprobs`）：只读取 logits，不改变解码，
`VLN_DECISION_LOGPROBS=0` 可关闭。补丁 v8 还可以为探针分析保存每次决策调用中生成第一个动作 token 的那次前向计算的隐藏状态：`VLN_HIDDEN_STATE_LAYERS=12,18,24,28` 指定解码层（1 为第一层）；前向钩子为每个回合写一个 `hidden_rank_<r>/<episode>.npz`，包含决策步和每层一个 float16 向量。解码不变，该变量不进入指纹。补丁 v9 为停止门控加入模式 `probe`（用作用于该隐藏状态的线性探针评判每次提议的停止；探针文件来自 `VLN_PROBE_GATE`，其哈希进入指纹）。补丁 v10 加入 `--recovery escape`（`collision_recovery.py`）：当连续 `--recovery-blocked` 次前进动作都没有让智能体移动时，下一个又包含前进的动作块被替换为向导航模型偏好一侧的两次转向加两次前进；该设置进入指纹，可与停止门控同时使用。补丁 v11 加入 `--warmup spin`（`warmup.py`）：在导航模型第一次决策前，智能体原地转一整圈（32 次转向，结束于初始朝向），使其第一个会话的记忆从六个朝向展示起始房间。补丁 v12 加入 `--ensemble mirror`（`mirror_ensemble.py`）：每次决策调用都再询问一次，这次图像左右翻转、指令中 left 与 right 互换，执行第一个动作在两次调用上平均概率更高的回复；两个世界各自保留对话，并都从被执行的回复继续。补丁 v13 修正了 v12 从会话第一次调用的缓存中剪掉回复的方式：这个缓存含有空层（StreamVLN 的 `config.json` 在遗留的 `text_config` 里写了 32 个解码层，而模型只有 28 层），v12 会在这里因 `TypeError` 中止。补丁 v14 让常规世界的提示与不带集成的评测完全一致：上游代码为每次调用的图像从每回合重新设种的随机数流中抽取一个引导短语，而 v12 和 v13 中镜像调用会另外抽取一次，因此从第二次调用起常规世界拿到的短语就不同了。现在镜像调用沿用常规调用的短语，并让随机数流保持原状。

## 文本臂（ADR 0002）

`run_eval.sh --prompt-arm NAME` 在每回合预定的决策调用中加入固定文本，其他调用与上游完全相同（补丁 v5）。
确切文本与调用序号定义在 [`scripts/prompt_arms.py`](scripts/prompt_arms.py)，该文件的哈希和臂名都计入运行指纹；
默认 `none` 即上游提示词。文本臂单独成表，不并入 `--memory-mode` 阶梯；用
`scripts/analyze_text_arm.py --baseline-run <同硬件 uniform> --arm-run <文本臂>` 配对分析，
它以基线 trace 中第 2 次决策调用之前的动作作为确定性前缀。

## 场景、轨迹与演示复核

场景验收直接读取原始回合起点，不做吸附修正；检查传感器、导航网格和真实 GPU 映射：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/check_mp3d_scene.py --help
python scripts/audit_r2r_trace.py --help
python scripts/analyze_benchmark.py \
  --run-dir "$VLN_RUNTIME_ROOT/outputs/baseline_v1_full" \
  --demo-run-dir "$VLN_RUNTIME_ROOT/outputs/r2r_smoke20" --demo-count 8 \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/baseline_v1_analysis"
```

分析工具从已完成记录统计可观察的失败现象，并按结果类型与场景多样性挑选现有视频。
视频与原记录直接对应，不重新生成轨迹。`audit_r2r_trace.py` 用原 navmesh 独立重算
SR/SPL/Oracle Success，并可对视频执行 FFprobe 与完整 FFmpeg 解码检查。
原始指令、日志、轨迹和视频留在外部运行区；团队在 `doc/experiments/` 写去敏摘要。

当前通用运行器均标为诊断实验。正式 R2R 成绩仍来自此固定入口，新适配器尚未完成真实 R2R 逐回合等价验证。
公共场景闭环、核心单元测试或多 GPU 合成记录测试都不能充当 SR/SPL 复现结果。

wrapper 的 `--model_max_length 4096` 是官方 tokenizer 参数，不是已验证的整个上下文硬上限。
checkpoint 在单次多模态拼接阶段使用 32768 的切片值，跨调用缓存仍按上游逻辑管理。
具体输入使用范围及可比性限制见[基线实测记录](../../doc/experiments/2026-09-16_r2r_baseline.zh-CN.md)。
