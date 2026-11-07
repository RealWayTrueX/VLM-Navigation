# CVPR 记忆研究：在我们自己账号下运行的补充分析

[English](README.md) | 简体中文

CVPR 记忆研究的补充分析（操作手册第 9b 步；[记录](../../../doc/experiments/2026-11-03_streamvln_memory_additions.zh-CN.md)最后一节）于 2026-11-07 在我们自己的集群账号下用本文件夹的脚本运行。脚本与当时运行的版本相同，只是集群账号、工作文件夹和探针环境的 Python 改成了变量，辅助脚本改为从代码导出目录读取。这项研究的其他运行由一位合作者用他自己的账号、按[操作手册](../../../doc/cvpr_memory_runbook.zh-CN.md)里的命令完成；它们的代码在 `scripts/` 和 `integrations/` 里。

| 文件 | 作用 |
| --- | --- |
| `step9b_chain.sh` | 整个运行，在登录节点上用 `nohup` 跑：27 个各约 68 个回合的清单，恰好覆盖 1,839 个 val-unseen 回合各一次；预检；27 个一小时以内的删除记忆作业（`--memory-mode none`），记录第 28 层隐藏状态（原版检查点，补丁 v14 的检出）；最多两轮 `--resume`；与 HPC-M3 的逐回合核对；探针几何标签；一个 CPU 作业，在两个条件上分别拟合按房子留出的探针，再让每组探针给两个条件打分。任何一步结果不符合预期，就写一行日志并停下。 |
| `check_part.py` | 对照清单统计一个分片已完成的回合；分片完整时退出码为 0。 |
| `compare_episodes.py` | 统计成功、SPL、终点距离、步数和动作序列都与参照运行相同的回合数。 |

设置：`VLN_WORK_ROOT`（你自己的工作文件夹，脚本里提到的检出和运行环境都在它下面）、`VLN_SLURM_ACCOUNT`、`VLN_SLURM_EXCLUDE`（可选：故障节点，逗号分隔）、`VLN_PROBE_PYTHON`（装有 NumPy 和 scikit-learn 的 Python）；`VLN_STEP9B_ROOT`、`VLN_EVAL_CHECKOUT`、`VLN_CODE_EXPORT` 和 `VLN_STANDARD_GEOMETRY` 可以替换我们这边的文件夹名。从要运行的提交的 `git archive` 导出目录启动，导出目录的 `COMMIT` 文件里写该提交的 sha：

```bash
nohup bash "$VLN_CODE_EXPORT/integrations/streamvln/cvpr/step9b_chain.sh" > step9b_chain.log 2>&1 &
```

2026-11-07 那次运行的结果（27 个作业，17.0 GPU 小时；所有分片第一轮就跑完）：重跑在全部 1,839 个回合上与 HPC-M3 相同；在删除记忆的运行上拟合的探针判断“3 m 内”的 AUROC 为 0.627，标准记忆下为 0.901。文件：`doc/analysis/cvpr_none_rerun_vs_m3.json`、`cvpr_probe_none_l28.json`、`cvpr_probe_none_transfer.json`、`cvpr_probe_uniform_refit_transfer.json`。
