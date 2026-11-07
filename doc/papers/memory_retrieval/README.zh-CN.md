# 记忆检索与目标验证：文献综述与候选 gap

[English](README.md) | 简体中文

课程 proposal《Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification》（2026-09-18）的后续工作目录。这里记录 proposal 背后的文献脉络，以及在确定实现方向之前考虑过的候选 gap。

| 文件 | 内容 | 状态 |
| --- | --- | --- |
| [2026-10-10_survey_and_gaps.zh-CN.md](2026-10-10_survey_and_gaps.zh-CN.md) | 四条技术脉络（video-LLM 历史记忆、显式检索记忆、查询感知关键帧选择、停止与验证、JEPA/世界模型），原假设与文献及 804 个失败分析的对照，以及五个候选 gap 的最小实验、算力估计和投稿风险 | 综述；尚未运行任何新实验 |
| [2026-10-12_g1_review_and_rsi.zh-CN.md](2026-10-12_g1_review_and_rsi.zh-CN.md) | 对照文献与开源代码复盘 G1 结果（训练中从不出现无记忆的非起始窗口；格式 vs 内容探针；STOP 坍塌；OSR 膨胀），可执行的修订清单（M1–M12、R1–R6），逐条重评 gap 并给出 HPC 版本与文献报告的训练成本，以及 RSI（Recursive/Reflective Self-Improvement）分支建议（Frame-Voyager 式、由冻结策略自评的记忆槽选择器，train split，P1 协议） | 综述；仅为建议 |
| [notes/](notes/) | 每条脉络的原始调研笔记，所有引用数字均附 arXiv ID 或 URL；`project_context.md` 总结了综述所对照的仓库事实 | 综述的证据；仅英文 |

## 如何理解其中的数字

- 论文中引用的数字是作者在各自协议下报告的值，不能与本项目的正式基线直接比较（全部 1,839 个 `R2R_VLNCE_v1-3 / val_unseen` episode 上 SR 56.28%、SPL 0.5005；见[基线记录](../../experiments/2026-09-16_r2r_baseline.zh-CN.md)）。
- 综述中的全集时长由已测得的双 GPU 6.54 小时基线推算，并标注为估计值。
- 笔记中无法确认的内容（例如两份笔记中不一致的 HAMT arXiv ID、第三方显存估计、未公开的补充材料）在文中标注为未确认，引用前必须核实。
- 综述只提出实验，不声称任何导航增益。增益只能通过与基线相同协议下的[实验记录](../../experiments/TEMPLATE.zh-CN.md)报告。

## 候选 gap（摘要）

1. 在冻结的 StreamVLN 检查点上做记忆利用度反事实诊断（记忆置空、替换为其他路线的视图、或借助参考路径选帧）。
2. 训练无关的、指令/进度感知的 8 帧记忆重选，替换均匀 stride 采样。
3. 冻结策略上的比较式 STOP 验证，并在完整验证集上核算 false-STOP 与误拒率。
4. 以未解决的指令条件为查询的检索加验证（proposal 的核心）。
5. 离线室内视图重识别基准：V-JEPA 2.1、DINOv2、SigLIP 对比。

G1 已实现为[记忆利用度诊断](../../experiments/2026-10-10_g1_memory_probe.zh-CN.md)（全量 `none` 已完成；`oracle`/`foreign` 运行中；2026-10-12 修订协议并新增格式保持对照）。

从中选择哪一个由团队决定，决定后将记录为一条[设计决策](../../decisions/TEMPLATE.zh-CN.md)。
