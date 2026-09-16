# 工作日志：导航组件拆分与协作目录

[English](2026-09-16-modularization.md) | 简体中文

> 历史工作日志：下文下一步保留本记录的交接语境。当前进展见[研究状态](../research_status.zh-CN.md)。

- 作者：工程协作代理
- 日期：2026-09-16，Australia/Brisbane
- 状态：已完成本地实现与验收，待成员审阅
- 工作主题：[导航基线](../workstreams/navigation_baseline/README.zh-CN.md)
- 设计：[ADR 0001](../decisions/0001-components-and-publication.zh-CN.md)
- 证据：[迁移验收](../experiments/modular_migration.zh-CN.md)
- 审阅者：待填写

## 变更

建立 `src/vln_robot` 核心契约与配置驱动运行器，拆分数据读取、环境和策略。
保留 StreamVLN 固定基线脚本和版本锁；本机路径通过私有配置输入，数据和运行资产留在外部目录。
建立文档导航、工作主题、实验、决策、会议、论文与工作日志模板，并提供本机内部区。
加入提交/推送检查和 CI；修正 JSON 凭据识别、本机配置后缀规则及首次安装后的父 shell 激活步骤。

## 验证与限制

核心、保密检查、固定基线工程测试及真实公共场景接口对照已完成，具体结果见验收记录。
不把二维诊断或公共场景闭环标为 R2R 成绩。当前未接入真实机器人及其他三维模拟器。
完整 GPU 环境复用现有独立部署；没有在另一台全新机器上重新安装全部 GPU 依赖。

## 下一步

- 成员审阅接口与文档，按工作主题认领其他环境/数据适配任务。
- MP3D 访问阻塞已解除，单回合、20、200 与完整 1,839 回合均完成并独立复核；真实 GPU 与 R2R 通用接入通过，见[接口补充验收](../experiments/2026-09-16_generic_runtime_hardening.zh-CN.md)。
- 确定 GitHub 目标仓库、成员权限和项目许可后再执行相应发布工作。
