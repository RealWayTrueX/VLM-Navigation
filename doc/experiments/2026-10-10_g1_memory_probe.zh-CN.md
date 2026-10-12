# 实验：G1 冻结 StreamVLN 的记忆利用度反事实诊断

[English](2026-10-10_g1_memory_probe.md) | 简体中文

## 标识与状态

- 日期：2026-10-10（Asia/Dubai）
- 实验 ID：G1 / `memory-probe-v1`（`streamvln-memory-probe-v1`）
- 分类：`diagnostic`（相对正式协议有 `modified_config`：仅改变记忆槽内容）
- 状态：**部分完成**。代码、离线验证、单回合冒烟、20 回合三种干预和全量 `none` 已完成；全量 `oracle` 与 `foreign` 待运行。G1 尚未完成，不合并 `main`。
- 背景：[记忆检索综述与候选 gap](../papers/memory_retrieval/2026-10-10_survey_and_gaps.zh-CN.md) 中的 Gap 1。
- 审阅状态：草稿

## 问题与预先确定的协议

**问题。** 冻结的 StreamVLN 检查点在决策时到底有没有用上记忆帧的*内容*？如果用上了，换一种选帧方式还有没有提升空间？

**上游机制（已在固定提交 `e48f6ff` 的源码中核实）。** 评测器每 32 个动作重置一次 KV cache。每段新会话的第一次生成会拿到 8 帧记忆，这 8 帧从此前全部观测中按步长 `session_start // 8` 均匀抽取，每帧池化为 196 token。`encode_rgbd` 把前 `num_history` 个视图当作记忆，**只用 RGB**，depth、pose、intrinsics 都不参与计算。因此记忆只在第 32、64、96…… 步进入模型，第 0–31 个动作在所有模式下都与记忆无关。

**干预（`--memory-mode`，只改变 8 个记忆槽放什么）：**

| 模式 | 记忆槽内容 | 回答的问题 |
| --- | --- | --- |
| `uniform` | 上游规则，逐字节复现（用于复跑噪声估计） | 基线 |
| `none` | 不给记忆帧，并删除 “These are your historical observations” 这句 | 记忆整体的贡献 |
| `foreign` | 同场景另一条路线的 8 张渲染视图（不同路线，终点相距至少 3 m）；token 数与位置不变 | 模型用的是记忆*内容*，还是只要有这些 token 就行 |
| `oracle` | 仍是自己走过的帧，但借助参考路径挑选：每个路径节点 2 m 内取朝向最贴合路线方向的一帧，空位用均匀帧补齐 | 改进选帧（G2）的上限。用到了 GT，只能当诊断 |
| `recent` | 会话开始前最近的 8 帧 | 可选：近因对照 |

**不变的部分：** 清单、逐回合种子、prompt 模板、动作解析、`generate` 调用、动作尺度、500 步上限、计分全部不变。`SourceProtocol` 检查以及 CPU 回放 harness 都验证过，`uniform` 模式下送进模型的输入与旧补丁逐帧一致。

**主要终点（在看结果前固定）：** 在“记忆暴露”回合上比较 `none` 与 `uniform` 的配对 ΔSR。记忆暴露回合指基线执行了超过 32 个动作的回合，只有这些回合的记忆进入过模型。报告逐回合 bootstrap 95% CI、按 11 个场景聚类的 bootstrap CI，以及 exact McNemar 检验。

**次要终点：** `foreign`、`oracle` 的同口径 ΔSR 与 ΔSPL；与 2026-09-17 相同口径的失败分类转移矩阵；暴露回合中动作序列完全不变的比例，以及首次分歧出现在记忆进入后第几个动作；资源占用。

**内置的确定性对照：** 所有模式的前 32 个动作必须与基线一致。这里出现的不一致说明存在 GPU 复跑噪声（`foreign` 模式下也可能是渲染副作用），必须如实报告，不能算作记忆效应。

**判读规则（预先写定，等价边界 ±2 pp）：**

| 观测 | 结论 | 对后续的含义 |
| --- | --- | --- |
| `none` 与 `foreign` 的暴露 ΔSR 的 95% CI 都落在 ±2 pp 内 | 冻结策略基本不用记忆内容，原假设的强形式成立 | 在 StreamVLN 内部改选帧（G2）意义不大，转向外部核验或检索（G3/G4） |
| `none` 明显下降、`foreign` 也明显下降、`oracle` 与基线相当 | 用到了记忆内容，但在现有帧里换个选法没有提升空间 | G2 优先级降低，G3/G4 优先 |
| `oracle` 明显高于基线（CI 不含 0） | 选帧有提升空间 | G2 值得做，oracle 增益就是它的上限 |
| `none` 下降，但 `foreign` 与基线相当 | 模型依赖记忆 token 的存在或格式，而不是具体内容 | 需要分析注意力；选帧方法收益有限 |

## 可复现设置

- 代码：`online-debug` 分支。上游评测补丁 `integrations/streamvln/patches/streamvln.patch`（v2）；旧补丁保存在 `patches/previous/streamvln.v1.patch`，用于升级。
- 选帧逻辑：`integrations/streamvln/scripts/memory_probe.py`（仅用标准库，带单元测试）。其 SHA256 与 `memory_mode` 都计入运行指纹，不同模式之间不能互相续跑。
- 模型、数据、配置、设备与基线相同：见[基线记录](2026-09-16_r2r_baseline.zh-CN.md)。
- 配对用的基线：`r2r_baseline_20260916_full`（1,839 回合）；带视频的 20 回合基线：`r2r_smoke20_20260916`。

### 服务器步骤

```bash
# 0) 更新代码并升级运行目录里的上游补丁（只替换已记录的旧补丁，不重置未知修改）
git fetch origin && git checkout online-debug && git pull
source scripts/activate.sh
python scripts/bootstrap_legacy.py --upgrade-patch
python scripts/bootstrap_legacy.py --check-only
python integrations/streamvln/tests/memory_probe_harness.py --upstream "$VLN_STREAMVLN_ROOT"
PYTHONPATH=src python -m unittest discover -s tests

# 1) 单回合冒烟（GPU 1）：最容易出问题的是 foreign 渲染和 oracle
bash scripts/run_legacy.sh --stage one --run-id g1_one_foreign --gpus 1 --memory-mode foreign --save-video
bash scripts/run_legacy.sh --stage one --run-id g1_one_oracle  --gpus 1 --memory-mode oracle  --save-video

# 2) 20 回合带视频，用来看效果
for mode in uniform none oracle foreign; do
  bash scripts/run_legacy.sh --stage 20 --run-id g1_20_$mode --gpus 1 --memory-mode $mode --save-video --foreground
done

# 3) 全量（双卡，每个模式约 6.5 h）；建议在 tmux 中运行
for mode in none oracle foreign; do
  bash scripts/run_legacy.sh --stage full --run-id g1_full_$mode --gpus 0,1 --memory-mode $mode --foreground
done
```

后台模式（不加 `--foreground`）会立即返回，并由守护进程继续运行。查看进度：`cat "$VLN_RUNTIME_ROOT/outputs/<run-id>/summary.json"`，或查看 `launcher.log`。中断后保持参数不变，加 `--resume` 续跑。

### 分析与发布

```bash
O="$VLN_RUNTIME_ROOT/outputs"
python scripts/analyze_memory_probe.py --baseline-run "$O/r2r_baseline_20260916_full" \
  --probe-run "$O/g1_full_none" --probe-run "$O/g1_full_oracle" --probe-run "$O/g1_full_foreign" \
  --output-dir "$O/g1_analysis_full" \
  --public-output doc/analysis/g1_memory_probe_full.json \
  --public-markdown doc/analysis/g1_memory_probe_full.md

# 20 回合并排视频（左为基线，其余列依次为各干预）；按翻转与最早分歧排序
python scripts/analyze_memory_probe.py --baseline-run "$O/r2r_smoke20_20260916" \
  --probe-run "$O/g1_20_none" --probe-run "$O/g1_20_oracle" --probe-run "$O/g1_20_foreign" \
  --output-dir "$O/g1_analysis_20"
python scripts/compose_probe_videos.py --baseline-run "$O/g1_20_uniform" \
  --probe-run "$O/g1_20_none" --probe-run "$O/g1_20_foreign" \
  --report "$O/g1_analysis_20/report.json" --top 6 --output-dir "$O/g1_videos_20"
```

新视频的每一帧下方都有一条记忆缩略图带，显示该会话实际送进模型的 8 帧，标签为来源步数，或注明 donor/removed。这条带只用于显示，不进入模型。公开视频仍按 [doc/demos](../demos/2026-09-16/README.zh-CN.md) 的流程执行：先复核，再把文件复制到 `doc/demos/<日期>/`，并将 SHA256 加入 `scripts/check_publication.py`，之后才能推送。公开 JSON 和 Markdown 只含聚合结果与简表行，不含指令、轨迹或路径。

## 结果与覆盖率

### 20 回合带视频

| 运行 | 计划回合 | 有效完成 | 技术错误 | SR | 状态 |
| --- | --- | --- | --- | --- | --- |
| `g1_20_uniform` | 20 | 20 | 0 | 35% | 完成 |
| `g1_20_none` | 20 | 20 | 0 | 15% | 完成 |
| `g1_20_oracle` | 20 | 20 | 0 | 50% | 完成 |
| `g1_20_foreign` | 20 | 20 | 0 | 35% | 完成 |

三种干预均有完整 20 回合结果。逐回合配对分析见[中英双语 HTML 报告](../analysis/g1_memory_probe_20.html)；六个已人工复核的并排视频及公开清单见[演示目录](../demos/2026-10-11_g1_memory_probe_20/README.zh-CN.md)。

### 全量 1,839 回合

| 运行 | 计划回合 | 有效完成 | 技术错误 | 状态 |
| --- | --- | --- | --- | --- |
| `g1_full_none` | 1,839 | 1,839 | 0 | 完成 |
| `g1_full_oracle` | 1,839 | 0 | 0 | 待运行 |
| `g1_full_foreign` | 1,839 | 0 | 0 | 待运行 |

全量 `none` 的 SR 从基线 56.28% 降至 12.56%，配对 ΔSR = −43.72 个百分点，回合 bootstrap 95% CI [−46.22, −41.11]；SPL 从 50.05 降至 6.93。1,804 个记忆暴露回合的 ΔSR = −44.57 个百分点，95% CI [−47.23, −41.91]，成功翻转 +66/−870，exact McNemar p ≈ 8.32e−180。前 32 个动作的确定性对照不一致数为 0。详见[中英双语 HTML 报告](../analysis/g1_memory_probe_full_none.html)。

当前只能得出：移除记忆后性能显著下降。`foreign` 判断模型是否使用记忆*内容*，`oracle` 给出改进选帧（G2）的诊断上限；两者都必须完成全量后才能作 G1 判读。

## 证据、结论与限制

- 已完成的验证（离线，非导航结果）：CPU 回放 harness 用合成环境和脚本化假模型执行真实的补丁后 `_eval_episode`，确认 `uniform` 与旧补丁逐帧输入一致；`none` 去掉了帧和记忆句；`recent`/`oracle` 送进模型的确实是所选帧；`foreign` 渲染后位姿完全复原；会话错位时报出明确错误；视频帧尺寸恒定。另有补丁升级测试，以及选帧、配对统计和视频合成的单元测试。
- 限制：`oracle` 用了参考路径，`foreign` 用了其他回合的参考路径，它们只能用于诊断，绝不能作为方法结果报告。`val_unseen` 已被详细查看过，适合做诊断；后续任何方法开发（如 G2）都必须使用独立的开发数据。只有 11 个场景，场景聚类 CI 会很宽。
- 不能据此得出的结论：G1 不提出任何新方法，也不声称任何导航增益。`oracle` 的提升只说明“理论上换帧可能有用”的上限。
- 下一步：恢复运行全量 `oracle` 与 `foreign`，完成后用分析脚本生成三模式合并报告和视频，再依据预先写定的判读规则决定 G2/G3/G4；仅在 G1 全部完成后才可合并 `main`。
