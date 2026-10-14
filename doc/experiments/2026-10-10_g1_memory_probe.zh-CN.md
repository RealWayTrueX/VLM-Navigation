# 实验：G1 冻结 StreamVLN 的记忆利用度反事实诊断

[English](2026-10-10_g1_memory_probe.md) | 简体中文

## 标识与状态

- 日期：2026-10-10（Asia/Dubai）
- 实验 ID：G1 / `memory-probe-v1`（`streamvln-memory-probe-v1`）
- 分类：`diagnostic`（相对正式协议有 `modified_config`：仅改变记忆槽内容）
- 状态：**部分完成，协议于 2026-10-12 修订**。代码、离线验证、单回合冒烟、20 回合三种干预，以及全量 `none` / `oracle` / `foreign` / `current` 已完成；`black`、两个 `shuffle` 种子和 `reverse` 待运行。G1 尚未完成，不合并 `main`。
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

| 运行 | 有效完成 | 技术错误 | SR | SPL | OSR | 超时率 | 停止者内 SR | 强制停止 SR | 记忆关键子集 SR | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uniform` 基线 | 1,839 | 0 | 56.28% | 50.05% | 63.89% | 4.46% | 58.91% | 56.39% | 0.00% | 完成 |
| `g1_full_none` | 1,839 | 0 | 12.56% | 6.93% | 76.73% | 74.77% | 49.78% | 26.10% | 8.81% | 完成 |
| `g1_full_oracle` | 1,839 | 0 | 55.36% | 49.15% | 64.38% | 5.22% | 58.41% | 55.57% | 16.32% | 完成；诊断干预 |
| `g1_full_foreign` | 1,839 | 0 | 44.43% | 40.01% | 52.53% | 3.70% | 46.13% | 44.48% | 16.84% | 完成；诊断干预 |
| `g1_full_current` | 1,839 | 0 | 39.53% | 30.19% | 72.16% | 18.60% | 48.56% | 41.38% | 17.36% | 完成（修订新增） |
| `g1_full_black` | 0 | 0 | — | — | — | — | — | — | — | 待运行（修订新增） |
| `g1_full_shuffle_s0` / `_s1` | 0 | 0 | — | — | — | — | — | — | — | 待运行（修订新增） |
| `g1_full_reverse` | 0 | 0 | — | — | — | — | — | — | — | 待运行（修订新增） |

`none` 的删除式干预使 SR 从 56.28% 降至 12.56%，配对 ΔSR = −43.72 个百分点，回合 bootstrap 95% CI [−46.22, −41.11]；这不是“记忆信息的价值”，因为该干预同时删除了训练分布中的记忆格式，并造成 74.77% 的回合跑满 500 步。它的强制停止 SR 也从 56.39% 降至 26.10%，说明损失不只是停止时机。完整 STOP 指标和逐回合分析见[中英双语 HTML 报告](../analysis/g1_memory_probe_full_v2.html)。

`oracle` 相对基线 ΔSR = −0.92 个百分点，95% CI [−2.39, +0.65]，没有显示训练自由重选帧的提升空间。`foreign` 保留格式但替换内容，ΔSR = −11.85 个百分点，95% CI [−13.92, −9.84]；其超时率接近基线，表明内容替换没有复现 `none` 的 STOP 坍塌。`oracle` 与 `foreign` 使用参考路径信息，只能作为诊断干预，不能当作导航方法。记忆关键子集上的变化与全集并不一致，因此内容效应仍需结合新增格式保持对照判读。

`current` 保留记忆格式但将 8 个槽都替换为会话起始视图。其 SR 相对基线 Δ = −16.75 个百分点，95% CI [−19.20, −14.30]，超时率为 18.60%、强制停止 SR 为 41.38%。它显著缓解了 `none` 的 STOP 坍塌，但仍低于 30% 的继续运行门槛；按协议继续 `black` / `shuffle` / `reverse`。当前四模式结果见[中英双语 HTML 报告](../analysis/g1_memory_probe_full_v2_current.html)。

## 修订 2026-10-12：STOP 坍塌、格式保持的空对照、判读规则修订

本修订写于全量 `none` 完成之后、全量 `oracle` / `foreign` 完成之前。它改变了上文预注册表可以得出的结论；原表保留作为记录。

### 全量 `none` 显示了什么

- 1,839 个回合里有 1,375 个（74.8%）跑满 500 步上限而从未发出 STOP，基线只有 82 个。步数中位数 60 → 500。基线的 1,035 个成功回合中，638 个变成 `limit_after_entering`、112 个变成 `limit_never_entered`，只有 165 个仍然成功。
- 在 464 个仍然发出 STOP 的 `none` 回合中，231 个成功（49.8%），接近基线中停止者的成功率（1,035 / 1,757 = 58.9%）。损失集中在"是否停"，而不是"停下时在哪"。
- Oracle success 从 63.89% 升到 76.73%。这主要是机械效应：游荡 500 步的智能体比第 60 步就停下的有更多机会经过 3 m 范围（Anderson 等，arXiv 1807.06757，明确反对给"碰巧靠近目标"记分）。不能读成路线跟随变好。
- 1,795 个暴露回合中有 1,200 个恰好在第 32 个动作分歧，即第一段记忆会话的第一个动作。分母 1,795 = 1,804 个记忆暴露回合减去 9 个动作序列完全相同的回合。

### 为什么 `none` 不能度量记忆内容

固定提交 e48f6ff 的训练代码（`streamvln/dataset/vln_action_dataset.py`）按 32 个动作一个窗口构造样本；窗口当且仅当不从第 0 步开始时才带 8 帧记忆和那句 "These are your historical observations: <memory>."，并且每条轨迹末尾都补一个 STOP。没有任何记忆 dropout。因此"非起始会话却没有记忆"在训练中从未出现：在 `none` 里，检查点在每个会话边界看到的都是一个像"回合刚开始"的输入。`none` 属于删除式反事实（Hase 等，arXiv 2106.00786：这类输入是分布外的，解释结果不可靠）；它给出记忆总效应的上界，但把 (a) 信息丢失与 (b) 标记"回合已进行了一段时间"的提示格式丢失混在一起。另外注意：评测句（上游与本仓库）没有冒号而训练句有冒号；这是官方评测协议，基线就是在此协议下测得的。

`foreign` 保留格式、替换内容；在 20 集子集上 SR 不变（35% → 35%），回合正常停止，17/20 在第一个动作块内分歧。若这在全量上复现，则记忆内容被弱利用、而记忆的*存在*门控 STOP。最接近的已发表类比是 StreamingLLM（ICLR 2024，arXiv 2309.17453）：4 个 "\n" 占位符几乎恢复了 4 个真实起始 token 的全部效果；以及 JanusVLN（ICLR 2026，arXiv 2509.22548）：去掉其 8 个 "attention sink" 起始帧的 KV 只损失 1.8 SR。

### 新增对照（`--memory-mode`，全部保持格式）

| 模式 | 记忆槽 | 分离的因素 |
| --- | --- | --- |
| `current` | 8 份会话起始观测；记忆句照旧 | 格式保持、历史信息为零（分布内图像） |
| `black` | 8 张黑帧；记忆句照旧（NaVILA 用黑帧补齐缺失历史） | 格式保持、像素分布外 |
| `shuffle` | 8 张 uniform 帧按种子打乱（`--memory-seed`，跑两个种子） | 时间顺序 |
| `reverse` | 8 张 uniform 帧倒序 | 时间顺序（方向） |

几何张量始终来自自身的 uniform 帧；固定的 `encode_rgbd` 不使用它们。`--memory-seed` 计入运行指纹。`oracle_distinct`（强制 oracle 帧与 uniform 集合不同，因为 20 集 oracle 与 uniform 平均重合 6.22/8 槽）已列入计划但尚未实现。

### 新增终点（`scripts/analyze_memory_probe.py`）

- STOP 指标，与 SR 并列为共同主终点：超时率、停止者内 SR、停止步数中位数、停止者终距中位数、到过目标却从未停止的回合数。
- 强制停止记分：跑满上限的回合按终点位置记分，如同在那里被强制 STOP（JanusVLN 评测协议在 400 步上限处强制 STOP）。与 Habitat 记分并列报告，绝不替代；两者之差就是"会走但不会停"的份额。
- 预注册子集 `memory_critical_failures`：2026-09-17 分析中带 `spatial_revisit`、`goal_entered_then_left` 或 `late_distance_regression` 标志的基线失败（`--memory-critical-subset doc/analysis/failure_modes_2026-09-17.json`）。"内容不敏感"的结论必须在该子集上同样成立。

### 判读规则修订（替换上文四行表）

- R1 格式效应：先比超时率、再比 SR，把 `current` / `black` 与 `none` 对照。若格式保持的空对照让停止恢复正常（超时率接近基线的 4.5%），则 `none` 的损失归因于格式缺失，`none` 只作为记忆总效应的上界报告。
- R2 内容效应：全量 1,839 集上的 SR(`uniform`) − SR(`foreign`) 与 SR(`oracle`) − SR(`uniform`)，带逐回合 bootstrap CI、场景聚类 CI 与 exact McNemar。"不显著"不等于"等价"：内容不敏感要求 95% CI 落在 ±2 pp 之内。
- R3 任何 SR 变化都必须附 STOP 指标；只改变"何时停"而不改变"去哪"（强制停止 SR 与停止者终距不变）的效应归为停止效应，而非记忆内容效应。
- R4 内容结论必须在 `memory_critical_failures` 子集上复现。
- R5 G2 的 go/no-go：SR(`oracle`) − SR(`uniform`) 低于等价边界（跑了 `oracle_distinct` 时同样适用）意味着训练无关的重选在该检查点上余量太小；G3/G4 按"外部核验器"故事推进。
- R6 每个模式同时报告两种记分（Habitat 与强制停止）。

### 运行顺序与成本

先跑完排队中的全量 `oracle` 与 `foreign`。之后按 `current`、`shuffle`（seed 0）、`black`、`shuffle`（seed 1）、`reverse` 顺序。正常停止的模式约需基线的双卡 6.54 h；触发大面积超时的模式约 30 h（`none` 为 119.8 s/集）。先看 `current`：如果它恢复了停止，后面的空对照都很便宜。

操作提示：任何代码改动都会改变运行指纹（`eval_support_sha256`、`memory_probe_sha256`、补丁后源码哈希），因此拉取本次提交后无法续跑正在进行的运行。只在两次运行之间拉取与升级；若必须续跑在旧提交下启动的运行，先检出那个提交。

## 证据、结论与限制

- 已完成的验证（离线，非导航结果）：CPU 回放 harness 用合成环境和脚本化假模型执行真实的补丁后 `_eval_episode`，确认 `uniform` 与旧补丁逐帧输入一致；`none` 去掉了帧和记忆句；`recent`/`oracle` 送进模型的确实是所选帧；`foreign` 渲染后位姿完全复原；会话错位时报出明确错误；视频帧尺寸恒定。另有补丁升级测试，以及选帧、配对统计和视频合成的单元测试。
- 限制：`oracle` 用了参考路径，`foreign` 用了其他回合的参考路径，它们只能用于诊断，绝不能作为方法结果报告。`val_unseen` 已被详细查看过，适合做诊断；后续任何方法开发（如 G2）都必须使用独立的开发数据。只有 11 个场景，场景聚类 CI 会很宽。
- 不能据此得出的结论：G1 不提出任何新方法，也不声称任何导航增益。`oracle` 的提升只说明“理论上换帧可能有用”的上限。
- 下一步：恢复运行全量 `oracle` 与 `foreign`，完成后用分析脚本生成三模式合并报告和视频，再依据预先写定的判读规则决定 G2/G3/G4；仅在 G1 全部完成后才可合并 `main`。
