# 通用运行接口补充验收

[English](2026-09-16_generic_runtime_hardening.md) | 简体中文

- 日期：2026-09-16，Australia/Brisbane。
- 类型：diagnostic；不提供正式 R2R 成绩。
- 状态：CPU 检查、真实 Habitat GPU 复测与通用入口真实 R2R 单回合诊断均通过。
- 设计契约：[架构说明](../architecture.zh-CN.md)。
- 证据路径说明：本文 `outputs/` 路径均相对于外部受控运行目录，不是公开仓库内的产物。

## 修复内容

1. R2R 相对场景路径必须提供根目录，固定解析基准并拒绝越界；保留原始起点、朝向和参考字段。
2. 观测编号从 reset 的 0 开始，每次动作含 STOP 递增 1；不符合约定时明确报错。
3. 中断记录与技术错误分开，保留已完成 JSONL 和覆盖率汇总，CLI 返回 130。
   可选 `end_episode(reason)` 让后端获知运行器步数上限与中断，失败 reset 不再暴露上一回合状态。
4. 记录场景、navmesh、模型及 tokenizer 的磁盘内容身份，包括权重索引引用的子目录分片。
   未提供资产报告的插件明确标为 `not_reported`；配置指纹仍只覆盖配置。
5. 通用 Habitat 通过实例子类阻止自动重建 navmesh，保护实际使用网格与记录的一致性。

这些改动位于通用接口中，未修改正在执行的正式 evaluator、启动包装器、模型、场景或运行指纹。

## 已有证据

| 检查 | 结果 | 外部运行区证据 |
| --- | --- | --- |
| 仓库测试 | 84 项中 81 通过、3 项真实 GPU 测试跳过 | `outputs/r2r_deployment_20260916/repository_tests_generic_final.log` |
| 追加索引分片支持后的资产与后端测试 | 8 项全部通过 | `outputs/r2r_deployment_20260916/asset_tests_final.log` |
| 真实 SIGINT 中断 | 保留完成记录，生成汇总，退出码 130；包含在仓库测试中 | `tests/test_runner_lifecycle.py` |
| 修改后 Grid CLI | 2/2 完成，技术错误和中断均为 0；`benchmark=false` | `outputs/generic_grid_hardened_20260916/` |
| 实际模型文件 CPU 哈希 | checkpoint 13 文件、SigLIP 3 文件均匹配既有正式运行身份；无网络连接、无模型加载 | `outputs/r2r_deployment_20260916/generic_asset_provenance.json` |
| 安装版 Habitat 0.2.4 的重建保护 | 未加载网格、网格尺寸不兼容两分支均触发保护；未创建 Simulator 或使用 GPU | `outputs/r2r_deployment_20260916/generic_navmesh_guard_verification.json` |

模型哈希验证时使用的目录为平铺布局；后续新增的索引分片处理另由针对性测试验证。
磁盘文件哈希不证明内存张量身份，也不是目录整体的原子快照；运行期间应保持资产不变。
当前策略仍需要完整 StreamVLN/Habitat 运行环境，并有进程级导入路径和离线设置，建议使用独立工作进程。

## 本轮真实 GPU 验收

- Habitat 适配测试 4 项通过（1 项导入边界、3 项真实 GPU），耗时 4.886 s。
- 13 个观测与锁定 Habitat-Lab 对照：RGB、归一化 depth、GPS、compass 最大绝对误差均为 0。
- `R2RDataset → HabitatBackend → StreamVLNPolicy` 在回合 1460 完成 65 步并 STOP；
  17 次模型调用，无技术错误或无效输出。回合耗时 13.211 s，总运行 32.852 s 包含加载和资产哈希。
- 实测物理 GPU 1 / NVIDIA EGL，原 navmesh 身份已记录，内存重建保护启用；16 个模型和视觉资产哈希均匹配正式运行完整性记录。

证据为 `outputs/r2r_deployment_20260916/generic_habitat_final_acceptance.log`、
`outputs/generic_habitat_final_acceptance_20260916/comparison.json`、
`outputs/generic_r2r_one_final_20260916/` 与 `outputs/r2r_deployment_20260916/final_checks_summary.json`。

该入口仍为 `benchmark=false`、无正式任务计分。其种子规则使用通用运行器的稳定回合 ID，
本回合 seed 为 438145894，与固定基线的规范回合键种子不同；65 步与正式单回合的 56 步
不能作为相同协议的迁移等价检验，也不能直接解释为性能回归。当前已验证真实 R2R 组件接通，
正式计分、多卡恢复和完整协议等价仍待未来迁入；正式成绩来自[固定基线](2026-09-16_r2r_baseline.zh-CN.md)。
