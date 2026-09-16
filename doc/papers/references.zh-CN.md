# 基线引用与版本范围

[English](references.md) | 简体中文

核对日期：2026-09-16。以下文献分别对应本项目的模型、任务、平台和场景。
引用论文不表示本机已经复现论文中的全部实验；本机结果以[实测记录](../experiments/2026-09-16_r2r_baseline.zh-CN.md)为准。

1. Meng Wei et al. **StreamVLN: Streaming Vision-and-Language Navigation via SlowFast Context Modeling**.
   ICRA 2026。[论文与版本记录](https://arxiv.org/abs/2507.05240)、[官方代码](https://github.com/InternRobotics/StreamVLN)。
2. Jacob Krantz et al. **Beyond the Nav-Graph: Vision-and-Language Navigation in Continuous Environments**.
   2020。[论文](https://arxiv.org/abs/2004.02857)、[任务与数据说明](https://jacobkrantz.github.io/vlnce/data)。
3. Manolis Savva et al. **Habitat: A Platform for Embodied AI Research**.
   2019。[论文](https://arxiv.org/abs/1904.01201)、[Habitat-Lab](https://github.com/facebookresearch/habitat-lab)。
4. Angel Chang et al. **Matterport3D: Learning from RGB-D Data in Indoor Environments**.
   2017。[论文、数据及访问说明](https://niessner.github.io/Matterport/)。

StreamVLN 的 arXiv 页面已有 2026-07-09 的 v2 修订。本次运行使用明确锁定的源码、
v1_3 checkpoint 和本地评估补丁，不能把最新论文中的模块描述直接当作该 checkpoint
或当前代码路径的已验证实现。具体差异、tokenizer 配套修复和观测使用范围见实测记录。

论文写作时应保留任务版本、checkpoint revision、完整覆盖率、工程协议差异和技术异常数。
作者公开成绩仅作参考，不得写成本机实验结果。
