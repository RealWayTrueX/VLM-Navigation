# CVPR 记忆研究：集群操作手册

[English](cvpr_memory_runbook.md) | 简体中文

这份手册写给用自己的账号在集群上运行 CVPR 2027 记忆研究（“What Does a Video-LLM Navigator Read from Its Memory?”）作业的组员。所有东西都在你自己的文件夹里下载和搭建，不读取其他组员文件夹里的任何东西。在 `hpc-madar` 分支上工作，每一步之前先 `git pull`；新步骤的代码写好后会补进这里。结果发回给 Fangming，由他记录。论文截稿是 11 月 16 日（AoE），所以第 5 步的全量运行最好在 11 月 8 日左右完成。

论文还缺什么，以及各部分的状态：

| 部分 | 运行 | 状态 |
| --- | --- | --- |
| StreamVLN 记忆阶梯，H200 上全部 9 个条件 | 已完成（HPC 记录，M1–M3） | 汇总在 `doc/analysis/g1_h200_ladder.json` |
| 第二个导航器：LightNav-0 在 7 个记忆条件下 | 下面第 1–6 步 | **可以开始**（[方案](experiments/2026-11-03_lightnav_memory.zh-CN.md)） |
| StreamVLN：必须选不同帧的真实路线挑帧 | 一次全量 | 代码待补 |
| StreamVLN：删除记忆下的隐藏状态探针 | 一次带状态导出的运行 | 代码待补 |
| StreamVLN：训练时随机去掉记忆块 | 两次 LoRA 训练，在三分之一回合上测试 | 代码待补 |

## 1. 需要什么

- 你自己的、能向 `gpu` 分区提交作业的集群账号，以及 `--account` 用的项目账号名。
- 这个 GitHub 私有仓库的访问权限（组员都有；其他人请仓库所有者邀请），以及在集群登录节点上克隆它的方式：在你的 GitHub 账号里添加 SSH 密钥，或者用 `gh auth login` 或个人访问令牌走 HTTPS。
- 用你自己的许可下载的 Habitat 版 Matterport3D 场景：签署 Matterport3D 使用条款后会拿到 `download_mp.py`，运行 `python download_mp.py --task habitat -o SCENES` 并解压，使 `SCENES/mp3d/<house>/<house>.glb` 存在。只用到 val-unseen 的 11 栋房子：2azQ1b91cZZ、8194nk5LbLH、EU6Fwq7SyZv、QUCTc6BB5sX、TbHJrupSAjP、X7HyMhZNoso、Z6MFQCViBuw、oLBMNvg9in8、pLe4wQe7qrG、x8F5xyUWy9e、zsNo4HB9uLZ。
- 一个 micromamba 可执行文件（单个文件；见 micromamba 文档），以及约 40 GB 磁盘，放环境、9 GB 的检查点和输出。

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

## 3. 搭建运行环境（只需一次，约一小时）

```bash
bash integrations/lightnav/setup_runtime.sh 2>&1 | tee $LOGS/setup_runtime.log
```

在能上网的登录节点上运行。它会检查 `VLN_SCENES_DIR` 里有这 11 栋房子，克隆固定版本的 LightNav-0 并生成打过补丁的副本 `repo-mem`，搭好两个环境，下载固定版本的检查点，并下载官方 R2R-CE v1-3 回合数据——它必须和本项目用的数据 SHA-256 一致。日志以 `1839 episodes` 和 `done` 结尾就是成功。如果 Google Drive 拒绝自动下载，就从 VLN-CE 的数据页面手动下载 `R2R_VLNCE_v1-3.zip`，放进 `$LIGHTNAV_ROOT/data/archives/`，再运行一次脚本。

## 4. 冒烟测试（约 30 分钟）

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

## 5. 全量运行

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

## 6. 分析，以及要发回什么

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/full_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/full_nocache "${runs[@]}" \
  --reference standard=$LIGHTNAV_OUTPUTS/full_standard --expected-episodes 1839 \
  --output $LIGHTNAV_OUTPUTS/lightnav_memory_report.json | tee $LIGHTNAV_OUTPUTS/lightnav_memory_table.md
```

发回 `lightnav_memory_report.json`、`lightnav_memory_table.md` 和作业清单（`sacct -u $USER -S 2026-11-03 -o JobID,JobName%30,State,Elapsed,NodeList`）。这两个文件只含汇总数字。输出本身留在集群上，不要提交到仓库。

## 7. 规则

- 不在集群上改代码；改动都通过这个仓库。
- 方案已在实验记录里定好：不因结果增加、删去或重跑任何条件。
- 排除故障节点；不需要向 HPC 支持报告。
- 只往你自己的文件夹里写。
