# 论文与报告写作

[English](README.md) | 简体中文

每份报告建立一个目录，至少保存大纲、章节草稿和图表来源记录。先从[导航基线示例大纲](navigation_baseline/outline.zh-CN.md)整理论证结构。[记忆检索综述](memory_retrieval/README.zh-CN.md)记录了 JEPA 视觉记忆与目标验证 proposal 背后的文献脉络和候选 gap。

建议结构：

```text
doc/papers/<paper_topic>/
  outline.md
  draft.md
  references.md
  figures/README.md
```

示例结构不是已生成的全部文件。公开目录只放可分享稿件；包含未公开讨论或受限资料的版本使用团队受控存储。

## 写作约定

- 每个结果表关联实验记录、配置标识和证据编号；缺少的实验写“待完成”。
- 将背景文献、作者报告值、本项目诊断和本项目正式基准分开表述。
- 方法章节说明真实模型输入、任务协议和修改；不省略 depth、位姿或诊断步数变化。
- 图表记录生成脚本、输入摘要、单位与筛选规则。示意图标为示意，不伪装成实验结果。
- 正式基准未完成时，不写性能提升结论，不根据公共诊断构造 SR/SPL。
- 引用论文和代码的官方来源；第三方材料的分享范围参照[第三方说明](../../THIRD_PARTY.md)。
