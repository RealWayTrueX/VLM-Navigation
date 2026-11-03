# 实验记录

[English](README.md) | 简体中文

先复制 [TEMPLATE.md](TEMPLATE.zh-CN.md)，再运行。建议命名为 `YYYY-MM-DD_<topic>.md`；每次有独立配置或清单的运行使用独立记录与输出目录。

## 实验分类

| 分类 | 用途 | 报告边界 |
| --- | --- | --- |
| `diagnostic` | 检查接口、动作、渲染、推理或系统闭环 | 只说明测试条件下的行为与工程可运行性 |
| `baseline` | 在明确的基准协议上测量原始方法 | 必须有真实任务、完整清单与有效计分 |
| `comparison` | 在共同协议上比较方法或消融项 | 记录唯一变量与不一致之处，基线必须可核验 |

使用 `modified_config` 标记相对正式协议的修改，例如诊断场景、人工指令、传感器变化或步数限制；它不能替代实验分类。

公开记录只放去敏后的设置与结果。原始日志、场景、权重和运行产物存放在受控位置，用证据编号关联。技术错误、未执行和导航失败分别统计；不能将未完成基准的指标填为 0。

## 已有记录

- [Madar HPC（H200）上的 StreamVLN 评测迁移与 G1 后续](2026-10-27_hpc_madar_streamvln.zh-CN.md)：M0–M4、H200 跨硬件复现、全部 G1 模式和提醒臂均已完成。
- [带 JEPA 检索证据的免训练停止核验器](2026-10-28_stop_verifier.zh-CN.md)：预注册的核验器对照已完成；JEPA 证据在全量划分上为零结果。
- [回看停止与最终系统](2026-10-29_lookback_stopping.zh-CN.md)：停止核验器的后续；回看变体在 val-unseen 上为零效应，扩展 2–7 和预注册的最终系统（探针门控、碰撞恢复、镜像集成）SR 59.87，M1 为 56.39；已完成。
- [用 LoRA 做 DAgger 微调](2026-10-31_dagger_lora.zh-CN.md)：一轮 DAgger 和只训练语言模型的 LoRA 已完成；DL-N 在 val-unseen 上 SR 59.43%，DL-F 为 62.26%，均与 M1 配对。
- [第二轮 DAgger](2026-11-01_dagger_round2.zh-CN.md)：用第一轮导航模型收集轨迹，在两轮数据上训练新的 LoRA；被第三份 a 规则停止（在第三份 a 上比 DL-N 低 1.31 个点），DL-F 仍是最终系统。
- [在第一轮导航模型基础上继续训练](2026-11-02_dagger_continue.zh-CN.md)：在第一轮模型之上训练 LoRA，数据是其自身轨迹的纠正；已完成：只用导航模型比第一轮高 1.52 个点（不显著），加上模块后没有超过最终系统。
- [在继续训练后的导航模型上再做一轮](2026-11-02_dagger_further.zh-CN.md)：把同样的循环再转一次，使用 DL3 得到的导航模型的轨迹；已在训练前停止，因为它到不了有用的结果。
- [让模型探索、用专家标注的轨迹](2026-11-02_dagger_relabel.zh-CN.md)：导航模型持续探索，每个到过的状态由专家标注，保留几乎所有轨迹；方案已确定。
- [在我们的集群上复现 LightNav-0](2026-11-02_lightnav_reproduction.zh-CN.md)：发布的权重加它自己的评测，作为可能的底座；SR 67.70，报告值 68.5；不启动后续工作，报告也不使用。
- [第二个导航器上的记忆阶梯](2026-11-03_lightnav_memory.zh-CN.md)：LightNav-0 在 CVPR 研究的记忆条件下（删除、当前帧、黑帧、打乱、倒序），与它记忆不变时配对；方案已定，由合作者按[操作手册](../cvpr_memory_runbook.zh-CN.md)运行。
- [StreamVLN 记忆阶梯的两项补充](2026-11-03_streamvln_memory_additions.zh-CN.md)：必须选与标准帧不同的帧的真实路线挑帧（补丁 v15），以及删除记忆时隐藏状态是否仍编码“已到达”；方案已定，由合作者按[操作手册](../cvpr_memory_runbook.zh-CN.md) B 部分运行。
- [LangMap 项目接入与公开场景 GPU 验收](2026-10-15_langmap_public_acceptance.zh-CN.md)：四任务动作诊断、六任务距离核对、复现步骤与评分边界。
- [G1 记忆利用度诊断](2026-10-10_g1_memory_probe.zh-CN.md)：冻结 StreamVLN 的记忆反事实配对对比；剩余对照和 H200 复现已记录在完成的 HPC 总记录中。
- [全量失败分析](2026-09-17_failure_analysis.zh-CN.md)：804 个失败、成功对照、精确规则、敏感性及后续实验。
- [失败案例复核](2026-09-17_failure_case_review.zh-CN.md)：7 个选定失败与 1 个成功对照中的实际卡点。
- [基线背景](2026-09-17_baseline_context.zh-CN.md)：7 个代表方法，附明确版本与来源核对。
- [历史公共模型闭环诊断](diagnostic_public_loop.zh-CN.md)：实测摘要，不是 R2R 基准。
- [真实 R2R 基线](2026-09-16_r2r_baseline.zh-CN.md)：固定数据、模型和分阶段实测。
- [场景与计分验收](2026-09-16_r2r_scene_protocol_acceptance.zh-CN.md)：原始起点、传感器、独立计分和视频核查。
- [通用接口补充验收](2026-09-16_generic_runtime_hardening.zh-CN.md)：中断、路径、资产身份与导航网格保护。

新 API 的测试需要新记录；历史运行通过不能自动证明重构后的接口通过。
