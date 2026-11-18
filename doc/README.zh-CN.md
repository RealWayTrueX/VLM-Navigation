# 团队文档导航

[English](README.md) | 简体中文

这里保存可进入公开仓库的设计、实验摘要和协作记录。机器配置、访问凭据、原始数据与运行日志放在受控位置；公开文档只保留审阅后的必要摘要。

## 语言约定

原文件名对应英文主版本；每份团队文档或汇报另有 `<stem>.zh-CN.md` 简体中文版本，标题下提供双向切换链接。两种语言版本应同步更新，数值结果、证据引用、命令以及不确定性表述保持一致。仓库根 README 和其他对外展示入口文档保留英文。

| 要做的事 | 从这里开始 |
| --- | --- |
| 复现课程报告的最终系统，或查找报告任一部分的代码 | [复现指南](reproduce_final_system.zh-CN.md) |
| 做 10 分钟的课程汇报 | [幻灯片](presentation/From_Goal_Verification_to_Learning_from_Mistakes.pptx)（PowerPoint，21 页，含英文讲稿：正文 12 页，一步步讲清按提案搭建的验证器为什么不行、我们怎么走到最终系统（沿用 11 月 9 日进度汇报的讲解页，已按最终报告更正和补充），配报告的图和一段演示视频；另有八页备用和参考文献） |
| 在集群上运行 CVPR 记忆研究的作业 | [CVPR 操作手册](cvpr_memory_runbook.zh-CN.md) |
| 了解整个项目的进展（课程报告、HPC 结果、CVPR 研究） | [11 月 17 日的进度页](overview/2026-11-17_project_progress.html)（中英双语 HTML；下载后用浏览器打开）：从提案到最终系统的 13 步全流程、报告里每个说法的来源、两篇论文的现状。[11 月 7 日的版本](overview/2026-11-07_project_progress.html)原样保留 |
| 在自己的账号下重复 CVPR 研究的补充运行（第 9b 步） | [CVPR 脚本](../integrations/streamvln/cvpr/README.zh-CN.md) |
| 查看 Claude 会话遵循的决定和约定 | [Claude 的工作记忆，11 月 7 日的快照](claude_memory/README.zh-CN.md) |
| 系统展示项目并交互查看失败案例 | [双语 HTML 全景](dashboard/README.zh-CN.md) |
| 理解全部 804 个失败及后续实验 | [全量失败分析](experiments/2026-09-17_failure_analysis.zh-CN.md) |
| 比较主流基线方法及版本 | [基线背景](experiments/2026-09-17_baseline_context.zh-CN.md) |
| 理解组件与执行流程 | [架构](architecture.zh-CN.md) |
| 确认哪些内容可以提交 | [公开与内部协作边界](collaboration.zh-CN.md) |
| 接手工作或切换 agent 前先读 | [项目记忆与交接日志](PROJECT_MEMORY.zh-CN.md) |
| 查看已有证据与未完成项目 | [研究状态](research_status.zh-CN.md) |
| 查看真实 R2R 基线进展 | [基线实测](experiments/2026-09-16_r2r_baseline.zh-CN.md) |
| 对齐 LangMap 接入与 HPC 验收进度 | [LangMap 实验记录](experiments/2026-10-15_langmap_public_acceptance.zh-CN.md) |
| 查看已验收的导航录像与逐条结果 | [8 段研究演示](demos/2026-09-16/README.zh-CN.md)；[R2R-CE 上最终系统的 6 段并排视频](demos/2026-11-10_r2r_final_system/README.zh-CN.md)；[RxR-CE 上的 6 段](demos/2026-11-12_rxr_transfer/README.zh-CN.md) |
| 复查本次接口拆分和测试 | [模块化迁移验收](experiments/modular_migration.zh-CN.md) |
| 认领或交接任务 | [工作流](workstreams/README.zh-CN.md) |
| 设计实验、记录结果 | [实验目录与模板](experiments/README.zh-CN.md) |
| 记录重要设计选择 | [设计决策 ADR](decisions/README.zh-CN.md) |
| 记录会议与行动项 | [会议](meetings/README.zh-CN.md) |
| 组织论文与报告 | [写作](papers/README.zh-CN.md) |
| 调研冻结策略上的记忆优化方法 | [研究综述](research/README.zh-CN.md) |
| 引用实际使用的工作 | [基线引用与版本范围](papers/references.zh-CN.md) |
| 更新个人工作进展 | [成员工作日志](worklogs/README.zh-CN.md) |
| 提交代码或文档 | [贡献指南](../CONTRIBUTING.md) |
| 处理敏感资料或漏洞 | [安全说明](../SECURITY.md) |
| 核对第三方来源与许可 | [第三方说明](../THIRD_PARTY.md) |

## 新成员的第一条记录

1. 阅读架构与研究状态，确认自己的任务属于诊断、工程维护还是正式基准。
2. 在对应 `workstreams/<topic>/README.md` 中写清任务、负责人显示名和验收条件。
3. 从工作日志模板建立记录；涉及比较实验时，再建立实验记录。
4. 提交前检查证据、结论边界和公开范围，请另一位成员审阅。

新增文档应有明确标题、当前状态和相关入口链接。模板中的占位符需要填写；尚未验证的内容写“待验证”，不要把示例命令或预期结果写成实测结果。
