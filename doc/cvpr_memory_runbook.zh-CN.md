# CVPR 记忆研究：集群操作手册

[English](cvpr_memory_runbook.md) | 简体中文

这份手册写给在集群上提交 CVPR 2027 记忆研究（“What Does a Video-LLM Navigator Read from Its Memory?”）作业的组员。在 `hpc-madar` 分支上工作，每一步之前先 `git pull`；新步骤的代码写好后会补进这里。结果发回给 Fangming，由他记录。论文截稿是 11 月 16 日（AoE），所以第 4 步的全量运行最好在 11 月 8 日左右完成。

论文还缺什么，以及各部分的状态：

| 部分 | 运行 | 状态 |
| --- | --- | --- |
| StreamVLN 记忆阶梯，H200 上全部 9 个条件 | 已完成（HPC 记录，M1–M3） | 汇总在 `doc/analysis/g1_h200_ladder.json` |
| 第二个导航器：LightNav-0 在 6 个记忆条件下 | 下面第 1–5 步 | **可以开始**（[方案](experiments/2026-11-03_lightnav_memory.zh-CN.md)） |
| StreamVLN：必须选不同帧的真实路线挑帧 | 一次全量 | 代码待补 |
| StreamVLN：删除记忆下的隐藏状态探针 | 一次带状态导出的运行 | 代码待补 |
| StreamVLN：训练时随机去掉记忆块 | 两次 LoRA 训练，在三分之一回合上测试 | 代码待补 |

## 1. 需要什么

全程使用你自己的集群账号和 GitHub 账号：`--account` 用你自己的项目账号，克隆、输出和日志都放在你自己的文件夹里。
共享的运行环境只读，从不写入。

- 能向 `gpu` 分区提交作业的集群账号，以及 `--account` 用的项目账号名。
- 这个 GitHub 私有仓库的访问权限（组员都有；其他人请仓库所有者邀请），以及在集群登录节点上克隆它的方式：
  在你的 GitHub 账号里添加 SSH 密钥，或者用 `gh auth login` 或个人访问令牌走 HTTPS。
- Fangming 单独发给你的四个值（不写进仓库）：`LIGHTNAV_ROOT`，LN-R 记录的 LightNav-0 运行环境（固定版本的仓库、打过补丁的副本 `repo-mem`、两个环境、检查点、数据文件夹）；`VLN_SCENES_DIR`，场景数据集；`LNR_OUTPUTS`，LN-R 运行的输出；以及要排除的故障 GPU 节点。
- 对前三个有读权限。用下面的命令检查：

```bash
ls "$LIGHTNAV_ROOT"/repo-mem/src/lightnav/inference/samples.py "$LIGHTNAV_ROOT"/env_client/bin/python \
   "$LIGHTNAV_ROOT"/checkpoints/LightNav-0/eval_config.json "$VLN_SCENES_DIR"/mp3d "$LNR_OUTPUTS"/shard_0/results.jsonl
```

如果其中任何一个读不了，请 Fangming 给你的集群用户开这些文件夹的读权限；这是最快的办法，而且没有 Matterport3D
许可就无法重建场景数据。只有做不到时，才自己搭运行环境（第 7 节）。

## 2. 代码和变量

```bash
cd /path/to/a/folder/of/yours      # 在集群登录节点上；不要放在 LIGHTNAV_ROOT 里面
git clone -b hpc-madar git@github.com:RealWayTrueX/VLM-Navigation.git   # 私有仓库；也可用 https://github.com/RealWayTrueX/VLM-Navigation.git
cd VLM-Navigation && git pull     # 手册的每一步之前都再 pull 一次
python3 -m unittest tests.test_lightnav_memory_conditions tests.test_analyze_lightnav_memory   # 11 个测试，OK
```

把这些值写进仓库外的一个文件，例如 `~/cvpr.env`，每个 shell 里先 source 它：

```bash
export ACCOUNT=...                 # 你的项目账号
export LIGHTNAV_ROOT=...           # Fangming 提供
export VLN_SCENES_DIR=...          # Fangming 提供
export LNR_OUTPUTS=...             # Fangming 提供
export EXCLUDE=...                 # 故障节点，Fangming 提供，逗号分隔
export LIGHTNAV_OUTPUTS=$HOME/cvpr/lightnav_memory   # 你自己任意可写的文件夹
export LOGS=$HOME/cvpr/logs
mkdir -p "$LIGHTNAV_OUTPUTS" "$LOGS"
# 一个条件的一片：MODE SHARD SHARDS RUN EPISODES TIME
sub() { sbatch --account=$ACCOUNT --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=96G --time=$6 --exclude=$EXCLUDE \
  --job-name=lnm-$4-$2 --output=$LOGS/lnm-$4-$2-%j.out --export=ALL integrations/lightnav/slurm/memory_part.sbatch $1 $2 $3 $4 $5; }
```

每个作业都在这份克隆的根目录提交：作业脚本从那里找记忆条件的代码。它从不往 `LIGHTNAV_ROOT` 里写东西。
除非和 Fangming 商量好，不要在集群上提交（commit）或推送（push）。

## 3. 冒烟测试（约 30 分钟）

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

## 4. 全量运行

六个条件，每个 9 片（共 54 个作业）。`standard` 不再重跑：LN-R 的运行就是它的参照。

```bash
for m in nocache removed current black shuffle reverse; do
  case $m in removed|current|black) t=03:00:00 ;; *) t=01:30:00 ;; esac   # 冒烟测试后再调整
  for s in 0 1 2 3 4 5 6 7 8; do sub $m $s 9 full_$m -1 $t; done
done
```

某一片失败时（节点故障、超时），只删除它的文件夹并重新提交这一片，同时记下作业号和原因：

```bash
rm -r $LIGHTNAV_OUTPUTS/full_removed/shard_3 && sub removed 3 9 full_removed -1 04:00:00
```

不要因为结果而重跑任何一片。一个条件的 9 片合起来有 1,839 个回合时才算完整：

```bash
for m in nocache removed current black shuffle reverse; do printf '%-8s ' $m; cat $LIGHTNAV_OUTPUTS/full_$m/shard_*/results.jsonl | wc -l; done
```

## 5. 分析，以及要发回什么

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/full_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/full_nocache "${runs[@]}" \
  --reference standard=$LNR_OUTPUTS --expected-episodes 1839 --output $LIGHTNAV_OUTPUTS/lightnav_memory_report.json \
  | tee $LIGHTNAV_OUTPUTS/lightnav_memory_table.md
```

发回 `lightnav_memory_report.json`、`lightnav_memory_table.md` 和作业清单（`sacct -u $USER -S 2026-11-03 -o JobID,JobName%30,State,Elapsed,NodeList`）。这两个文件只含汇总数字。输出本身留在集群上，不要提交到仓库。

## 6. 规则

- 不在集群上改代码；改动都通过这个仓库。
- 方案已在实验记录里定好：不因结果增加、删去或重跑任何条件。
- 排除故障节点；不需要向 HPC 支持报告。
- 只往你自己的文件夹里写。

## 7. 自己搭运行环境（只在第 1 节的检查失败时）

```bash
LIGHTNAV_ROOT=$HOME/cvpr/lightnav MICROMAMBA=/path/to/micromamba R2R_VAL_UNSEEN=/path/to/val_unseen.json.gz \
  bash integrations/lightnav/setup_runtime.sh
```

它会克隆固定版本的 LightNav-0、生成打过补丁的副本、搭好两个环境（约一小时，要在能上网的登录节点上）、下载固定版本的检查点并准备数据文件夹。R2R-CE 回合和场景仍然需要读权限。然后把 `LIGHTNAV_ROOT` 设成新文件夹，从第 3 节开始。
