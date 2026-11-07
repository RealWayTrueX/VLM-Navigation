# CVPR 记忆研究：集群操作手册

[English](cvpr_memory_runbook.md) | 简体中文

这份手册写给用自己的账号在集群上运行 CVPR 2027 记忆研究（“What Does a Video-LLM Navigator Read from Its Memory?”）作业的组员。A 部分（第 3–6 步）运行第二个导航器 LightNav-0；B 部分（第 7–9b 步）运行 StreamVLN。所有东西都在你自己的文件夹里下载和搭建，不读取其他组员文件夹里的任何东西。在 `hpc-madar` 分支上工作，每一步之前先 `git pull`；新步骤的代码写好后会补进这里。结果发回给 Fangming，由他记录。论文截稿是 11 月 16 日（AoE），所以第 5 步和第 8 步的全量运行最好在 11 月 8 日左右完成。

论文还缺什么，以及各部分的状态：

| 部分 | 运行 | 状态 |
| --- | --- | --- |
| StreamVLN 记忆阶梯，H200 上全部 9 个条件 | 已完成（HPC 记录，M1–M3） | 汇总在 `doc/analysis/g1_h200_ladder.json` |
| 第二个导航器：LightNav-0 在 7 个记忆条件下 | 下面第 1–6 步 | 11 月 7 日完成（[记录](experiments/2026-11-03_lightnav_memory.zh-CN.md)） |
| StreamVLN：必须选不同帧的真实路线挑帧 | 第 7–9 步（B 部分） | 11 月 7 日完成（[记录](experiments/2026-11-03_streamvln_memory_additions.zh-CN.md)） |
| StreamVLN：删除记忆下的隐藏状态探针 | 第 7–9 步（B 部分），同一批运行 | 11 月 7 日完成 |
| StreamVLN：直接在删除记忆的运行上拟合探针 | 第 9b 步 | 11 月 7 日已由 Fangming 在自己的账号下做完（AUROC 0.627；见[记录](experiments/2026-11-03_streamvln_memory_additions.zh-CN.md)最后一节）；**你不用做** |
| StreamVLN：训练时随机去掉记忆块 | 两次 LoRA 训练及其测试 | 截稿前不做（列为后续工作） |

## 1. 需要什么

- 你自己的、能向 `gpu` 分区提交作业的集群账号，以及 `--account` 用的项目账号名。
- 这个 GitHub 私有仓库的访问权限（组员都有；其他人请仓库所有者邀请），以及在集群登录节点上克隆它的方式：在你的 GitHub 账号里添加 SSH 密钥，或者用 `gh auth login` 或个人访问令牌走 HTTPS。
- 用你自己的许可下载的 Habitat 版 Matterport3D 场景：签署 Matterport3D 使用条款后会拿到 `download_mp.py`，运行 `python download_mp.py --task habitat -o SCENES` 并解压，使 `SCENES/mp3d/<house>/<house>.glb` 存在。只用到 val-unseen 的 11 栋房子：2azQ1b91cZZ、8194nk5LbLH、EU6Fwq7SyZv、QUCTc6BB5sX、TbHJrupSAjP、X7HyMhZNoso、Z6MFQCViBuw、oLBMNvg9in8、pLe4wQe7qrG、x8F5xyUWy9e、zsNo4HB9uLZ。
- 一个 micromamba 可执行文件（单个文件；见 micromamba 文档），以及约 40 GB 磁盘，放环境、9 GB 的检查点和输出（B 部分另需 StreamVLN 的环境和权重）。

## 2. 代码和变量

```bash
cd /path/to/a/folder/of/yours      # 在集群登录节点上
git clone -b hpc-madar git@github.com:RealWayTrueX/VLM-Navigation.git   # 私有仓库；也可用 https://github.com/RealWayTrueX/VLM-Navigation.git
cd VLM-Navigation && git pull     # 手册的每一步之前都再 pull 一次
python3 -m unittest tests.test_lightnav_memory_conditions tests.test_analyze_lightnav_memory   # 11 个测试，OK
```

把这些值写进仓库外的一个文件，例如 `~/cvpr.env`，每个 shell 里先 source 它：

```bash
export ACCOUNT=...                         # 你的项目账号
export WORK=/path/to/a/folder/of/yours     # 下面所有东西都放在这里
export VLN_SCENES_DIR=/path/to/SCENES      # 里面有 mp3d/<house>/<house>.glb
export MICROMAMBA=/path/to/micromamba
export LIGHTNAV_ROOT=$WORK/lightnav
export LIGHTNAV_OUTPUTS=$WORK/lightnav_memory
export LOGS=$WORK/logs
export EXCLUDE=gpu-0912-03,gpu-0912-04,gpu-0913-01   # 10 月出过 GPU 故障的节点；恢复正常的可以去掉
mkdir -p "$LIGHTNAV_OUTPUTS" "$LOGS"
# 一个条件的一片：MODE SHARD SHARDS RUN EPISODES TIME
sub() { sbatch --account=$ACCOUNT --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=96G --time=$6 --exclude=$EXCLUDE \
  --job-name=lnm-$4-$2 --output=$LOGS/lnm-$4-$2-%j.out --export=ALL integrations/lightnav/slurm/memory_part.sbatch $1 $2 $3 $4 $5; }
```

每个作业都在这份克隆的根目录提交：作业脚本从那里找记忆条件的代码。除非和 Fangming 商量好，不要在集群上提交（commit）或推送（push）。

## 3. A 部分：搭建 LightNav-0 运行环境（只需一次，约一小时）

```bash
bash integrations/lightnav/setup_runtime.sh 2>&1 | tee $LOGS/setup_runtime.log
```

在能上网的登录节点上运行。它会检查 `VLN_SCENES_DIR` 里有这 11 栋房子，克隆固定版本的 LightNav-0 并生成打过补丁的副本 `repo-mem`，搭好两个环境，下载固定版本的检查点，并下载官方 R2R-CE v1-3 回合数据——它必须和本项目用的数据 SHA-256 一致。日志以 `1839 episodes` 和 `done` 结尾就是成功。如果 Google Drive 拒绝自动下载，就从 VLN-CE 的数据页面手动下载 `R2R_VLNCE_v1-3.zip`，放进 `$LIGHTNAV_ROOT/data/archives/`，再运行一次脚本。

## 4. A 部分：冒烟测试（约 30 分钟）

每个条件跑分片 0 的前 10 个回合：

```bash
for m in standard nocache removed current black shuffle reverse; do sub $m 0 9 smoke_$m 10 00:30:00; done
```

通过的标准：七个作业的日志（`$LOGS/lnm-smoke_*.out`）都以 `client exit 0` 和 `10 .../results.jsonl` 结尾。如果某个作业打印 `the client would not import the patched samples.py`，说明它在运行任何东西之前就停了：把日志发回来。然后：

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/smoke_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/smoke_nocache "${runs[@]}" \
  --reference standard=$LIGHTNAV_OUTPUTS/smoke_standard --expected-episodes 10 --output $LIGHTNAV_OUTPUTS/smoke_report.json
```

把打印的表格和每个作业的运行时间（`sacct -j JOBID -o JobID,Elapsed,NodeList`）发回来。10 个回合说明不了条件之间的差别；冒烟测试只是确认每条路径都能跑通，以及不用缓存时一个回合要多久。

## 5. A 部分：全量运行

七个条件，每个 9 片（共 63 个作业）。`standard` 是原样的 LightNav-0（带缓存）：它说明你的运行环境复现了 LN-R 记录，也说明去掉缓存会带来什么变化。

```bash
for m in standard nocache removed current black shuffle reverse; do
  case $m in standard) t=01:00:00 ;; removed|current|black) t=03:00:00 ;; *) t=01:30:00 ;; esac   # 冒烟测试后再调整
  for s in 0 1 2 3 4 5 6 7 8; do sub $m $s 9 full_$m -1 $t; done
done
```

某一片失败时（节点故障、超时），只删除它的文件夹并重新提交这一片，同时记下作业号和原因：

```bash
rm -r $LIGHTNAV_OUTPUTS/full_removed/shard_3 && sub removed 3 9 full_removed -1 04:00:00
```

不要因为结果而重跑任何一片。一个条件的 9 片合起来有 1,839 个回合时才算完整：

```bash
for m in standard nocache removed current black shuffle reverse; do printf '%-8s ' $m; cat $LIGHTNAV_OUTPUTS/full_$m/shard_*/results.jsonl | wc -l; done
```

## 6. A 部分：分析，以及要发回什么

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/full_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/full_nocache "${runs[@]}" \
  --reference standard=$LIGHTNAV_OUTPUTS/full_standard --expected-episodes 1839 \
  --output $LIGHTNAV_OUTPUTS/lightnav_memory_report.json | tee $LIGHTNAV_OUTPUTS/lightnav_memory_table.md
```

发回 `lightnav_memory_report.json`、`lightnav_memory_table.md` 和作业清单（`sacct -u $USER -S 2026-11-03 -o JobID,JobName%30,State,Elapsed,NodeList`）。这两个文件只含汇总数字。输出本身留在集群上，不要提交到仓库。

## 7. B 部分：搭建 StreamVLN 运行环境（只需一次，几个小时）

B 部分运行论文的主导航器 StreamVLN（[方案](experiments/2026-11-03_streamvln_memory_additions.zh-CN.md)），可以和 A 部分同时进行。在你的克隆里新建 `.local/paths.env`（git 会忽略它），把占位符换成你自己的值：

```bash
export VLN_RUNTIME_ROOT=/your/folder/vln-runtime
export VLN_ENV_PREFIX="$VLN_RUNTIME_ROOT/envs/streamvln"
export VLN_STREAMVLN_ROOT="$VLN_RUNTIME_ROOT/src/StreamVLN"
export VLN_MAMBA_EXE=/path/to/micromamba
export MAMBA_ROOT_PREFIX=/your/folder/micromamba
export VLN_SLURM_ACCOUNT=your-project-account
export VLN_SLURM_EXCLUDE=gpu-0912-03,gpu-0912-04,gpu-0913-01
# 系统的 libstdc++ 比环境里的旧；不加这几行，Habitat 会报 "GLIBCXX_3.4.30 not found"。
case ":${LD_PRELOAD:-}:" in
  *":$VLN_ENV_PREFIX/lib/libstdc++.so.6:"*) ;;
  *) export LD_PRELOAD="$VLN_ENV_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" ;;
esac
```

然后在登录节点上，按[复现指南](reproduce_final_system.zh-CN.md)第 1 步和 `integrations/streamvln/README.md` 的说明：

```bash
source scripts/activate.sh
mkdir -p "$VLN_RUNTIME_ROOT/data" && ln -s "$VLN_SCENES_DIR" "$VLN_RUNTIME_ROOT/data/scene_datasets"   # 你自己的 Matterport3D 场景
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 01:00:00 -- --stage 20 --run-id check20 --procs-per-gpu 3
```

最后一行是检查：20 个回合都要完成，且没有技术错误（`cat $VLN_RUNTIME_ROOT/outputs/check20/rank_*.jsonl | grep -c '"completed"'` 输出 20）。这次的分数没有意义。

## 8. B 部分：全量运行

```bash
export VLN_HIDDEN_STATE_LAYERS=28   # 记录探针读取的隐藏状态；解码不变
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- --stage full --run-id cvpr_uniform --procs-per-gpu 3
bash scripts/submit_legacy_slurm.sh --gpus-per-job 2 --cpus-per-gpu 12 --time 12:00:00 -- --stage full --run-id cvpr_none --procs-per-gpu 3 --memory-mode none
unset VLN_HIDDEN_STATE_LAYERS
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- --stage full --run-id cvpr_oracle_distinct --procs-per-gpu 3 --memory-mode oracle_distinct
```

`cvpr_none` 需要 11 月 6 日对启动脚本的修复：每个 rank 都在设备 0 上渲染，也就是它唯一看得到的那块卡。用更早的代码时，第二块卡上的三个 rank 会在第一个回合就失败（`unable to find CUDA device 1`），运行停在 920 个回合。用 `--sim-gpu-ids 0,0` 启动的运行，续跑时加不加这个参数都可以。

`cvpr_uniform` 和 `cvpr_oracle_distinct` 在一块 H200 上各约 4 小时，`cvpr_none` 在两块上约 8 小时（它的回合大多走到步数上限）。作业在跑完所有回合之前结束时，用同一条命令、在 `--` 后面加上 `--resume` 重新提交（`cvpr_uniform` 和 `cvpr_none` 要先再 export 一次 `VLN_HIDDEN_STATE_LAYERS=28`）。不要因为结果而重跑任何运行。每个运行有 1,839 个完成的回合时才算完整：

```bash
for r in cvpr_uniform cvpr_none cvpr_oracle_distinct; do printf '%-22s ' $r; cat $VLN_RUNTIME_ROOT/outputs/$r/rank_*.jsonl | grep -c '"completed"'; done
```

## 9. B 部分：分析，以及要发回什么

在登录节点上、激活的环境里运行；`export_probe_gate.py` 需要 scikit-learn（环境里没有的话，`pip install scikit-learn` 装进这个环境）。

```bash
source scripts/activate.sh
O=$VLN_RUNTIME_ROOT/outputs; A=$WORK/cvpr_analysis; mkdir -p $A
python scripts/analyze_memory_probe.py --baseline-run $O/cvpr_uniform --probe-run $O/cvpr_oracle_distinct --output-dir $A/oracle_distinct
python scripts/analyze_memory_probe.py --baseline-run $O/cvpr_uniform --probe-run $O/cvpr_none --output-dir $A/none
python scripts/summarize_memory_ladder.py $A/oracle_distinct/report.json $A/none/report.json --output $A/streamvln_additions.json | tee $A/streamvln_additions.md
python scripts/probe_geometry.py --own-outcomes --probe-run $O/cvpr_uniform --data-root $VLN_RUNTIME_ROOT/data --output $A/geometry_uniform.json
python scripts/probe_geometry.py --own-outcomes --probe-run $O/cvpr_none --data-root $VLN_RUNTIME_ROOT/data --output $A/geometry_none.json
python scripts/export_probe_gate.py --geometry $A/geometry_uniform.json --output $A/probe_uniform_l28.npz
python scripts/probe_memory_transfer.py --probe $A/probe_uniform_l28.npz --condition standard=$A/geometry_uniform.json \
  --condition removed=$A/geometry_none.json --output $A/probe_memory_transfer.json
```

发回 `streamvln_additions.json`、`streamvln_additions.md`、`probe_memory_transfer.json`、`probe_uniform_l28.json`（各房子的探针报告）、作业清单，以及 `cvpr_uniform` 的逐回合结果（`$O/cvpr_uniform/rank_*.jsonl`），用来和之前的 H200 基线逐回合核对。其他东西都留在集群上。

## 9b. B 部分：再做一项分析（11 月 7 日加）

**11 月 7 日更新：** 这一步已由 Fangming 在自己的账号下做完（重新跑一次记录隐藏状态的删除记忆运行，再做下面的分析），你不用跑。命令留在这里备查。

第 9 步的探针是在 `cvpr_uniform` 上拟合的，在 `cvpr_none` 下几乎读不到“已到达”的信号（AUROC 0.54）。这一步要回答：`cvpr_none` 下的隐藏状态是不是换了一个方向仍在编码“已到达”。做法是在 `cvpr_none` 自己的调用上拟合同样的探针，每个房子的探针用其余十个房子拟合（[方案](experiments/2026-11-03_streamvln_memory_additions.zh-CN.md)，最后一节）。不需要 GPU，也不需要新的运行，只用第 9 步已经写出的文件。`export_probe_gate.py` 会把 `cvpr_none` 的全部隐藏状态读进内存，大约是 `cvpr_uniform` 的五倍，所以作为 CPU 作业提交，不在登录节点上跑：

```bash
cd VLM-Navigation && git pull
source scripts/activate.sh
A=$WORK/cvpr_analysis
sbatch --account=$VLN_SLURM_ACCOUNT --partition=prod --cpus-per-task=32 --mem=128G --time=02:00:00 \
  --job-name=probe-none --output=$A/probe_none_%j.log --wrap "
python scripts/export_probe_gate.py --geometry $A/geometry_none.json --output $A/probe_none_l28.npz &&
python scripts/probe_memory_transfer.py --probe $A/probe_none_l28.npz --condition removed=$A/geometry_none.json \
  --condition standard=$A/geometry_uniform.json --output $A/probe_none_transfer.json"
```

作业应该远不到一小时，日志在 `$A/probe_none_<作业号>.log`。发回 `probe_none_transfer.json` 和 `probe_none_l28.json`（各房子的探针报告）；两个文件都只含汇总数字。

## 10. 规则

- 不在集群上改代码；改动都通过这个仓库。
- 方案已在实验记录里定好：不因结果增加、删去或重跑任何条件。
- 排除故障节点；不需要向 HPC 支持报告。
- 只往你自己的文件夹里写。
