# 通用运行接口补充验收

- 日期：2026-09-16，Australia/Brisbane。
- 类型：diagnostic；不提供正式 R2R 成绩。
- 状态：CPU 验证通过；本轮真实 GPU 复测等待完整基线释放设备。
- 设计契约：[架构说明](../architecture.md)。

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

## 待完成验收

完整 R2R 基线结束后，重新运行真实 Habitat 适配测试，并从通用入口执行真实 R2R 单回合诊断。
后者仍为无正式计分的接口验收；正式成绩继续来自[固定基线](2026-09-16_r2r_baseline.md)。
