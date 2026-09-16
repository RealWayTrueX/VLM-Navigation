# Baseline References and Version Scope

English | [简体中文](references.zh-CN.md)

Review date: 2026-09-16. The following references correspond to the project's model, task, platform, and scenes.
Citing a paper does not mean that all of its experiments have been reproduced locally; refer to the [measured results](../experiments/2026-09-16_r2r_baseline.md) for this deployment's results.

1. Meng Wei et al. **StreamVLN: Streaming Vision-and-Language Navigation via SlowFast Context Modeling**.
   ICRA 2026. [Paper and version history](https://arxiv.org/abs/2507.05240), [official code](https://github.com/InternRobotics/StreamVLN).
2. Jacob Krantz et al. **Beyond the Nav-Graph: Vision-and-Language Navigation in Continuous Environments**.
   2020. [Paper](https://arxiv.org/abs/2004.02857), [task and data documentation](https://jacobkrantz.github.io/vlnce/data).
3. Manolis Savva et al. **Habitat: A Platform for Embodied AI Research**.
   2019. [Paper](https://arxiv.org/abs/1904.01201), [Habitat-Lab](https://github.com/facebookresearch/habitat-lab).
4. Angel Chang et al. **Matterport3D: Learning from RGB-D Data in Indoor Environments**.
   2017. [Paper, data, and access information](https://niessner.github.io/Matterport/).

The StreamVLN arXiv page already includes a v2 revision dated 2026-07-09. This run uses explicitly pinned source code,
a v1_3 checkpoint, and local evaluation patches. Descriptions of modules in the latest paper cannot be treated as verified implementations in that checkpoint
or the current code path. See the measured-results record for specific differences, the tokenizer compatibility repair, and the scope of observation use.

Paper drafts should retain the task version, checkpoint revision, complete coverage, engineering protocol differences, and technical-error count.
The authors' published scores are references only and must not be presented as locally measured results.
