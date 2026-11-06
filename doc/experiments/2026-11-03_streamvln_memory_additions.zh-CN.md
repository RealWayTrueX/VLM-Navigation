# 实验：StreamVLN 记忆阶梯的两项补充（CVPR 记忆研究）

[English](2026-11-03_streamvln_memory_additions.md) | 简体中文

## 身份与状态

- 作者：fangming（方案与代码：Claude；集群运行：一位合作者，用他自己的账号，在他自己搭建的运行环境里，按[操作手册](../cvpr_memory_runbook.zh-CN.md) B 部分执行）
- 日期：自 2026-11-03 起（Asia/Dubai）
- 实验编号：`MA-U`（`uniform`，记录隐藏状态：配对基线，也是探针的训练数据）、`MA-OD`（`oracle_distinct`）、`MA-R`（`none`，记录隐藏状态），都用发布的 StreamVLN 检查点，在 R2R-CE val-unseen 全部 1,839 个回合上运行；[HPC 记录](2026-10-27_hpc_madar_streamvln.zh-CN.md)的 `HPC-M1` 和 `HPC-M3` 分别是 `MA-U` 和 `MA-R` 的参照
- 类别：`diagnostic`
- 审阅状态：草稿
- 背景：CVPR 2027 草稿在正文里留了两个问题。(1) 真实路线挑帧（`oracle`）在 H200 上让 SR 变化 −0.98，但它选的帧平均有 5.4/8 个槽与标准帧相同，草稿预告了“必须选不同帧的变体”。(2) 标题声称存在“隐藏的停车信号”：删除记忆后，有 1,003 个回合进过目标 3 m 内，却一直走到步数上限。SV2 记录的探针从第 28 层读取智能体是否在 3 m 内（标准运行上留出房屋的 AUROC 为 0.83–0.95）；没有记忆块时这个状态是否还在，目前不知道
- 维护：下面的方案写于本记录任何运行之前。每完成一步，运行日志加一行。中英文版本保持同步。
- 状态：方案已定；代码就绪（补丁 v15）；尚未运行

## 事先确定的问题与方案

**问题。** (1) 选与路线吻合、但与标准帧不同的帧，会不会改变 SR？(2) 删除记忆时，导航器的隐藏状态是否仍然编码“已在目标 3 m 内”，也就是说失败出在把这个状态转成 STOP 这一步？

**设计。** 补丁 v15（`integrations/streamvln/patches/streamvln.patch`）给评测器加上记忆模式 `oracle_distinct`：和 `oracle` 一样，路线锚点是每个参考节点 2 m 内、朝向最符合路线方向的更早的帧，但任何槽都不能放均匀采样的帧；没有锚点的槽先取两个均匀帧正中间的帧，再取最近的其他帧（`memory_probe.distinct_oracle_indices`）。其他模式与 v14 完全相同。在同一个运行环境里做三次全量运行：`uniform` 和 `none` 记录每次决策调用的第 28 层隐藏状态（`VLN_HIDDEN_STATE_LAYERS=28`；解码不变），`oracle_distinct` 不记录。

**分析。** (1) `analyze_memory_probe.py` 把 `oracle_distinct` 和 `none` 分别与 `uniform` 配对（SR、SPL、按回合和按房屋的 bootstrap 区间、McNemar 检验、停车终点，以及前 32 个动作的确定性检查）；`summarize_memory_ladder.py` 生成表格行。(2) `probe_geometry.py --own-outcomes` 给 `uniform` 和 `none` 的每次决策调用标上到目标的测地距离；`export_probe_gate.py` 在 `uniform` 上为每栋房子用其余十栋拟合一个探针（标准化、PCA 256、逻辑回归，C 0.01）；`probe_memory_transfer.py` 在两个条件下都用各房子自己的探针给它的调用打分。

**终点。** (1) `oracle_distinct` 相对 `uniform` 的 ΔSR 及两种区间；与均匀帧的平均重合数（必须为 0）。(2) `none` 和 `uniform` 下，所有调用上“在 3 m 内”的 AUROC；`none` 下，走到步数上限的回合中、处在 3 m 内的调用被探针打分高于 0.5 的比例。

**事先写下的预测。** (1) 如果重新挑选自己的帧没有提升空间，`oracle_distinct` 的 ΔSR（按回合区间）低于 +1 个点。(2) 如果删除记忆只是压制了 STOP，而没有抹掉“已经到达”的状态：`none` 下的 AUROC 与 `uniform` 相差不超过 0.05，且走到上限的回合里处在 3 m 内的调用有一半以上被打分高于 0.5。如果 `none` 下的 AUROC 下降超过 0.05，说明“到达”这个状态本身依赖记忆块。两种结果都会报告。

**检查。** `uniform` 必须复现 HPC-M1（SR 56.39；补丁系列、硬件和设置相同），`none` 必须落在 HPC-M3 的区间内；每个探针运行相对 `uniform` 的前缀不一致数为零；每个条件都包含全部 1,839 个回合。提前结束的作业用 `--resume` 续跑；不因结果重跑任何运行。

**事先写下的成本。** `uniform` 和 `oracle_distinct` 各约 4 GPU 小时，`none` 约 15 GPU 小时（它的回合大多走到步数上限），共约 23 GPU 小时；分析在 CPU 上运行。

## 可复现的设置

StreamVLN 运行环境按[复现指南](../reproduce_final_system.zh-CN.md)第 1 步搭建，使用补丁 v15；命令见[操作手册](../cvpr_memory_runbook.zh-CN.md) B 部分。代码：`integrations/streamvln/scripts/memory_probe.py`、`scripts/probe_memory_transfer.py`，测试在 `tests/test_memory_probe.py` 和 `tests/test_probe_memory_transfer.py`。

## 运行日志

| 时间（2026-11-03） | 步骤 | 记录 |
| --- | --- | --- |
| 21:20 | 写好补丁 v15：在评测器的记忆选择里加一个分支，从上游 `e48f6ff` 加 v14 重新生成（重新生成的 v14 与仓库里存的逐字节相同）；297 个单元测试通过 | `integrations/streamvln/patches/streamvln.patch`、`patches/previous/streamvln.v14.patch` |
| 2026-11-06 | 合作者第一次跑 `cvpr_none`（两块卡、六个 rank）出现技术故障：启动脚本给第二块卡上的三个 rank 指定了 EGL 设备 1，但每个 rank 只看得到自己那块卡，编号为 0，所以它们在第一个回合就失败了，运行停在另外三个 rank 的 920 个回合。渲染设备号算在运行指纹里，换成正确的设备号就不能续跑，所以用同一个 run id、加 `--sim-gpu-ids 0,0` 从头重跑，残缺的输出改名保留。启动脚本现在给每个 procs rank 都用设备 0，并拒绝其他值；304 个单元测试通过 | 合作者的报告；`integrations/streamvln/scripts/run_eval.sh`、`tests/test_benchmark_pipeline.py` |

## 结果

暂无。

## 证据、结论与局限

暂无。
