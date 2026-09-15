# 贡献指南

本项目通过代码、实验记录和文档共同协作。开始前阅读[文档导航](doc/README.md)、[架构](doc/architecture.md)与[研究状态](doc/research_status.md)。

## 首次克隆

在仓库根目录主动启用本仓库的提交检查：

```bash
bash scripts/install_hooks.sh
```

该脚本只设置当前仓库的 `core.hooksPath`，不修改全局 Git 配置。Git clone 不会替新成员安装这些本地设置，每次新克隆后都需要执行。

`pre-commit` 检查完整暂存区；`pre-push` 检查完整暂存区和所有本地可达历史。检查脚本见 [check_publication.py](scripts/check_publication.py)，hooks 见 [.githooks](.githooks/)。

## 一次贡献的流程

1. 在 `doc/workstreams/<topic>/README.md` 明确任务范围、负责人显示名和验收条件。
2. 为任务建立独立分支；已有未提交修改先识别归属，避免覆盖其他成员工作。
3. 实现改动并运行与其相关的检查。只改文档时检查链接、内容与公开范围；改执行逻辑时验证实际行为和失败路径。
4. 用[工作日志模板](doc/worklogs/TEMPLATE.md)记录变更、证据、限制和下一步。新接口的通过状态必须来自新接口实测。
5. 提交 PR，写清问题、变化、验证命令与结果、尚未验证项。由另一位成员审阅证据和结论。

## 代码与配置

核心代码位于 `src/vln_robot`。保持任务读取、环境和策略职责清晰；可复用设置进入配置，不把机器路径、凭据或下载链接写死在源码中。

新增组件应说明支持的组合、依赖和错误行为。修改协议或兼容性时更新架构说明；重要选择用 [ADR](doc/decisions/README.md)保留原因。legacy 评估桥接的改动应核对其对原始策略、观测与计分的影响。

## 实验与结果

- 运行前固定配置、清单和随机性，使用独立输出目录。
- 明确 `diagnostic`、`baseline` 或 `comparison`；保留技术错误、缺失与重试信息。
- 正式 R2R 未运行完成时，不能用 grid、公共场景或作者报告值填写本项目 SR/SPL。
- 公开文档只提交去敏摘要；不要提交模型权重、真实数据、原始日志和机器专属记录。

## 提交检查

```bash
git status --short
git diff --check
git diff --cached --stat
git ls-files doc/internal baseline
python scripts/check_publication.py
python scripts/check_publication.py --staged
python scripts/check_publication.py --history
```

`doc/internal/` 与本机既有部署区不应出现在受跟踪文件中。忽略规则不等于保密或自动同步，具体说明见[协作边界](doc/collaboration.md)。

检查脚本默认检查工作区待发布候选文件；`--staged` 检查整个 Git index，包括此前已提交且仍被跟踪的文件；`--history` 检查所有本地可达引用中的历史文件内容。扫描范围不包含尚未获取的远程历史或不可达对象。

[CI 工作流](.github/workflows/checks.yml)在 push / PR 后运行核心测试与发布检查。服务端 CI 在内容上传后才开始，不能阻止敏感内容首次上传；提交前仍需本地检查和人工审阅。配置了这些检查不代表本次改动已通过，PR 应附本次实际结果。

贡献时只加入有权分享的内容，并保留适用的第三方说明。本项目自身的公开许可选择尚待团队决定；提交指南不代替许可声明，详见 [THIRD_PARTY.md](THIRD_PARTY.md)。
