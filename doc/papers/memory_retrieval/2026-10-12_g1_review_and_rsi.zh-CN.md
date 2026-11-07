# `none` 测的是格式而非记忆：G1 复盘、计划修订与 RSI 分支

**BLUF。** 全量 1,839 集 `none` 的结果（SR 56.28→12.56、74.8% 回合跑满 500 步未发 STOP、oracle success 63.89→76.73；项目记录）不能按原预注册规则读成"记忆信息的价值"，因为代码审计证明在 StreamVLN 的训练数据里"没有记忆块"与"窗口从第 0 步开始"是**完全混淆**的：窗口只在 32 的倍数处开始，`time_ids[0] != 0` 才挂 8 帧记忆和那句"These are your historical observations: <memory>."，而每条轨迹末尾都补一个 STOP 标签，所以对中位数 60 步的 R2R-CE 轨迹，STOP 几乎总在带记忆的窗口里被监督 ([vln_action_dataset.py @ e48f6ff](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py))。按 Hase 等人的分类，`none` 是最 OOD 的"delete"替换函数，`foreign` 才是"从数据分布采样"的分布内反事实 ([Hase et al., arXiv 2106.00786](https://ar5iv.labs.arxiv.org/html/2106.00786))；StreamingLLM 用 4 个换行符顶替前 4 个 token 就把 PPL 从 5158 拉回 5.60（真 token 为 5.40），说明"占位与位置"可以比"语义内容"重要得多 ([StreamingLLM, arXiv 2309.17453](https://arxiv.org/html/2309.17453))。因此三个问题的答案是：(1) 计划必须修订——把判读主变量从 ΔSR(`none`) 改为 ΔSR(`uniform`−`foreign`) 与 ΔSR(`oracle`−`uniform`)，补 `current`/`shuffle`/`black`/`reverse` 四个格式保持的空对照（NaVILA 代码里本来就用黑帧补位，Wijmans 等人用"全零记忆 / 未训练 agent 的记忆 / 训练后记忆"三元对照），把 limit-hit 率、stoppers 内 SR、匹配步数预算的 OSR 和 JanusVLN 式"到上限强制 STOP"的第二种记分升为共同主指标；(2) G3（冻结策略上的 STOP 核验）因 G1 变强、G2（训练无关记忆重选）因 G1 变弱、G4 需要改写故事、G5 不变；单靠"记忆优化机制"冲 CVPR 主会风险高，因为 DecoVLN 已在 CVPR 2026 占了"指令感知选帧"的名分、SOTA 已到 65–66 SR（Dual-Anchoring 65.6、NavForesee 66.2），而文献里**没有任何一篇**在冻结 video-LLM 导航器上做过推理时记忆反事实并报告超时率——这才是我们独有的证据；(3) 在不改原方案的前提下，最合规、最便宜的 RSI 分支是 Frame-Voyager（ICLR 2025）式的"由冻结策略自身的动作似然打分、在 train split 上训练、冻结后一次性评估"的记忆槽选择器（P1 协议），其 go/no-go 由排队中的全量 `oracle`−`uniform` 决定；备选是用 DAgger 脚本自带的 ≥3 m 特权规则在 train split 上自标注、再冻结的比较式 STOP 闸门。任何在 val_unseen 上跨回合累积经验的 RSI（EvoMemNav、VTM-Nav、CMMR-VLN 一类）都不能并入标准表，因为 1,839 集只分布在 11 个场景里，平均每场景约 167 集，跑几集后"unseen"就不再 unseen（项目记录；[IVLN, arXiv 2210.03087](https://arxiv.org/html/2210.03087v3)）。

本报告区分三类陈述：**项目实测**（标"项目记录"）、**文献报告值**（带 arXiv ID/URL）、**推算/建议**（标"推算"或"建议"）。笔记里标为 [secondary]、[abstract only]、[recalled]、未确认的内容原样标注。

---

## `none` 测到的是删除式反事实的总效应，内容效应要靠 `foreign` 与 `oracle` 来分离

G1 五个模式与文献术语的对应关系决定了每个数字该怎么读。`none` 同时去掉 8 帧和那句记忆提示，相当于 Hase 等人五种替换函数里最极端的"删除 token"，他们的核心论点是"these counterfactual inputs are out-of-distribution (OOD) to models"，解释结果会被"model prior and random weight initialization"污染，主要补救是让模型在训练时见过反事实格式 ([Hase et al., NeurIPS 2021, arXiv 2106.00786](https://ar5iv.labs.arxiv.org/html/2106.00786); [NeurIPS 2021 poster](https://neurips.cc/virtual/2021/poster/27019))。`foreign`（同场景另一条路线的 8 帧、格式完全一致）对应"从数据分布采样"的替换；拟补的 `current`（8 份会话起始帧）对应"分布内常数"替换；`shuffle` 对应 permutation 检验。Wijmans 等人的 blind-agent 论文是最接近的已发表模板：用训练后记忆初始化的探针 agent 达到 85.0% SPL，而**全零记忆与未训练 agent 的记忆都不起作用**（训练后记忆高出约 +13 SPL / +4 success），并且用占据栅格解码探针（IoU 32.5% vs 12.5%）说明记忆里编码了什么 ([Wijmans et al., arXiv 2301.13261](https://arxiv.org/pdf/2301.13261)，ICLR 2023 按检索列表，未经会议页确认)。对到 G1：全零 ≈ `none`，未训练 agent 的记忆 ≈ `foreign`，训练后记忆 ≈ `uniform`/`oracle`。G1 目前有配对与盲对照，缺的是 Wijmans 的第四件事——对记忆块编码内容的探针。

代码审计把"为什么 `none` 这么 OOD"钉死了。训练样本只在 `n*32` 处开窗（`vln_action_dataset.py` 657–661 行）；`time_ids[0] != 0` 时以 `start//8` 为步长取 8 帧并追加记忆句（753–757、772–773 行）；没有任何 dropout、打乱或遮蔽记忆的代码路径（数据集与模型文件 grep 只命中连接词的 `random.choice`）；`position_ids` 每个窗口从 0 重排（`stream_video_vln.py` 253–274 行），所以模型**读不到绝对时间**，唯一的"过了多久"线索就是记忆块是否存在以及 8 帧的时间跨度 ([vln_action_dataset.py @ e48f6ff](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py); [stream_video_vln.py @ e48f6ff](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/model/stream_video_vln.py))。论文自己的消融也没有 "w/o memory" 行：Table 4 只扫 2/4/8/all 帧（SR 37.3/38.9/45.5/40.0，阶段一模型），而且"all"这个**内容超集**反而比 8 帧低 5.5 点，说明 SR 对记忆内容并不单调 ([StreamVLN, arXiv 2507.05240v1](https://arxiv.org/html/2507.05240v1))。同行里 Uni-NaVid 的 "Curr. only" 9.61 vs 48.7 与 JanusVLN 的 "w/o Dual Implicit Memory" 24.8 vs 52.8 都是**重训**变体，把 `none` 的 −43.72 pp 夹在中间，但它们不分离格式效应 ([Uni-NaVid, arXiv 2412.06224](https://arxiv.org/pdf/2412.06224); [JanusVLN, arXiv 2509.22548v2](https://arxiv.org/html/2509.22548v2))。JanusVLN 去掉 8 个"attention sink"初始帧的 KV（格式基本保持、内容去掉）只掉 1.8 SR（52.8→51.0），和 `none` 的 −43.72 形成鲜明对比，支持"`none` 的主效应来自格式/阶段断裂"的读法 ([JanusVLN, arXiv 2509.22548v2](https://arxiv.org/html/2509.22548v2))。

LLM 与视频 LLM 文献给出了"格式 vs 内容"的两个量化锚点。StreamingLLM 在 Llama-2-13B 上：纯滑窗 PPL 5158.07，保留 4 个初始 token 5.40，**把 4 个初始 token 换成 4 个 "\n"** 5.60——作者原话是"the absolute position of the starting tokens, rather than their semantic value, holds greater significance"（[StreamingLLM, arXiv 2309.17453](https://arxiv.org/html/2309.17453)，ICLR 2024 按 arXiv 评论）。"The Power of Noise" 在 RAG 里发现随机文档无害甚至有益（MPT 0.2148→0.3039），而语义相关但无答案的干扰文档有害（一篇就让 Llama2 从 0.5642 掉到 0.4283，约 −24%）([Cuconasu et al., arXiv 2401.14887](https://arxiv.org/html/2401.14887v4)，SIGIR 2024 按论文页眉)。`foreign` 取的是同场景他路线的视图，更像 Cuconasu 的"干扰文档"而非"随机文档"，所以 **`foreign` ≈ 基线（20 集 SR 35% vs 35%，+3/−3 翻转，17/20 在第一个动作块内即分歧但回合照常停止、步数与基线相近，位姿恢复误差 0.0、渲染 0.088 s/集；项目记录）如果在全量上复现，是比黑帧/噪声更强的"内容不敏感"证据**——它说明换掉内容改变了动作却没有改变"何时停"，而 `none` 恰恰相反。视频 LLM 的标准电池（TVBench 的 full / shuffled / reversed / single-frame / text-only 五列，每列报对随机基线的 Δ）给出第二个教训：不变性是基准依赖的——Tarsier-34B 在 MVBench 上打乱只掉 6.4 点，在 TVBench 上却从 55.5 掉到 38.0（≈随机）([TVBench, arXiv 2410.07752v3](https://arxiv.org/pdf/2410.07752v3)，venue 未在 arXiv 页标注)。翻译到 G1：`foreign` 在**全部**回合上的零结果证据弱，在"记忆必须起作用"的子集（重访、入圈后离开、长路径、多楼层）上的零结果才强。VBenchComp 的做法是打乱跑两次、两次都一致才贴"semantic"标签 ([VBenchComp, arXiv 2505.14321](https://arxiv.org/pdf/2505.14321))；2026 年的 2607.12304 进一步指出 shuffle/single-frame 只回答"任务是否需要顺序"，不回答"模型从像素还是从位置编码读顺序"，建议加 reversal 对照 ([arXiv 2607.12304](https://arxiv.org/abs/2607.12304))。这些都直接转化为下文的修订项。

机器人策略文献提供了"去掉输入就崩、换错内容不动"这一不对称模式的多个先例，可以用来说明 G1 的现象不是我们实现上的异常：LIBERO-Plus（CVPR 2026）里全黑相机输入让成功率"collapses to nearly zero"，而空指令让 OpenVLA-OFT 在 Object 套件上"largely unchanged"，平均语言扰动只降 25.3 ([LIBERO-Plus, arXiv 2510.13626](https://arxiv.org/html/2510.13626v1); [CVPR 2026 listing](https://openaccess.thecvf.com/content/CVPR2026/html/Fei_LIBERO-Plus_A_Progressive_Robustness_Benchmark_for_Visual-Language-Action_Models_CVPR_2026_paper.html))；LIBERO-PRO 报告"outputs stay unchanged when given corrupted instructions or even messy tokens" ([arXiv 2510.03827](https://arxiv.org/abs/2510.03827v1))；VLA-Trace 的注意力 knockout 同样提醒这类测试"show necessity under specific interventions, not general robustness" ([arXiv 2605.30117](https://arxiv.org/pdf/2605.30117))。

| G1 模式 | 文献术语 | 含义 | 状态（项目记录） |
|---|---|---|---|
| `none` | delete 替换（最 OOD）；Wijmans "all-zero memory" | 内容丢失 + 格式 OOD + 阶段重置三者叠加的**上界** | 全量完成 |
| `foreign` | 分布内交换 / "mismatched video"；Wijmans "untrained-agent memory"；Cuconasu "distracting docs" | 内容错、格式对；内容效应的干净检验 | 20 集完成，全量排队 |
| `oracle` | 内容上界 | 真内容、格式对；但 20 集里平均只换了 ≈1.8/8 槽 | 20 集完成，全量排队 |
| `current`（拟补） | 分布内常数替换；video-LLM "single-frame" 对照 | 格式对、内容为零信息 | 未实现 |
| `shuffle`/`reverse`（拟补） | permutation / reversal 对照 | 内容对、顺序错 | 未实现 |
| `black`（拟补） | NaVILA 式黑帧补位；Cuconasu "random docs" | 格式对、像素 OOD | 未实现 |

---

## STOP 坍塌有明确的训练数据根源：记忆块是"回合阶段"的伴随线索

全量 `none` 的核心事实是 STOP 失效而非路线失效：1,375/1,839（74.8%）跑满 500 步（基线 82），中位步数 60→500；从基线 1,035 个成功回合出发，638 个变成 limit_after_entering、112 个变成 limit_never_entered，只有 165 个仍成功；但在 464 个仍然发出 STOP 的 `none` 回合里，231 个成功（49.8%），与基线 stoppers 的 58.9% 相去不远；首次分歧的中位数是记忆进入后 0 个动作，1,200/1,795 个回合恰在第 32 个动作分歧（项目记录；分母 1,795 与 1,839 的差异笔记未解释，列入待确认）。文献里**没有**任何一篇在冻结 video-LLM 导航器上去掉记忆并报告超时率；这个 82→1,375 的测量是新的（笔记 stop_progress_cues KQ1 的结论）。

机制上最贴切的先例是模仿学习里的"copycat / causal confusion"：Wen 等人证明在部分可观测、专家动作时间相关的设定下，带历史的 BC 会把"前一个动作"当成 nuisance correlate 来作弊，分布偏移时更糟 ([Fighting Copycat Agents, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html))；de Haan 等人把它概括为"access to more information can lead to worse performance" ([Causal Confusion, arXiv 1905.11979](https://arxiv.org/abs/1905.11979))。把这个框架套到 StreamVLN：训练中"记忆块存在"⇔"窗口不是从第 0 步开始"⇔"回合已进行 ≥32 步"，而 STOP 标签被补在每条轨迹末尾（`actions = data['actions'][1+valid_idx:] + [0]`，743 行），所以只有短于 32 步的轨迹才在无记忆窗口里监督 STOP ([vln_action_dataset.py @ e48f6ff](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/dataset/vln_action_dataset.py))。数据先验也强烈支持一个可学的"步数时钟"：VLN-CE 训练集平均每轨迹 55.88 个低层动作、动作分布里 STOP 只占 2%，一个"走 37 步前进再 STOP"的手工基线能拿到约 3% 成功 ([VLN-CE, arXiv 2004.02857](https://arxiv.org/pdf/2004.02857))；NaVid 的训练回合约 74.3% 落在 35–75 步，单步 STOP 准确率只有 52.1%（总体 69.4%）([NaVid, arXiv 2402.15852](https://arxiv.org/pdf/2402.15852))；Thomason 等人的 action-only agent（无视觉无语言）在 teacher forcing 下 val-unseen 17.1、no-vision 22.1 甚至超过全模型 19.6，作者解释它学会了"moving forward a typical number of steps" ([Thomason et al., NAACL 2019, arXiv 1811.00613](https://www.arxiv.org/pdf/1811.00613))。把 STOP 和时间显式耦合的唯一先例是 L2Stop：Stop Indicator 的输入是 LSTM 上下文加一个"learned time embedding t"，论文自己承认 STOP 被严重低估、oracle stop 能把 Touchdown dev 的 TC 从 19.48 拉到 61.04 ([L2Stop, Findings of EMNLP 2020, arXiv 2009.13112](https://arxiv.org/pdf/2009.13112))。综合起来，团队的工作假设——"无记忆的会话看起来像回合起点，进度感被重置"——在文献里**未被测试但也未被反驳**，而且有训练数据层面的直接支撑。

值得警惕的反向证据有两条。NaVid 把历史退化成文本后 TL 掉到 1.45 m、SR 为 0——是"立刻停"而不是"不停"；JanusVLN 自述"overly aggressive stopping policy, sometimes halting prematurely"([NaVid](https://arxiv.org/html/2402.15852v7); [JanusVLN](https://arxiv.org/html/2509.22548v2))。这说明"历史长什么样"决定"什么时候停"是跨论文的共同轴，`none` 位于"永不停"这一端；但这些都是重训变体与冻结推理的跨论文比较，只能作为旁证。"How Fast Do Agents Rot?" 发现文本 agent 的退化由步数而非上下文长度驱动（padded 历史的斜率 −0.40 与自然 −0.44 无显著差异），略微不利于纯"token 数即时钟"的读法，但它不测终止行为 ([arXiv 2609.01660](https://arxiv.org/pdf/2609.01660))。

协议差异会改变 `none` 的分数，这是可直接借鉴的做法。JanusVLN 的评测脚本在 `--max_steps` 默认 400 时强制 `action = 0`，到上限的回合按最终位置记分；StreamVLN 的协议让它跑到 500 后判失败（Habitat `Success` 要求调用过 STOP；`config/vln_r2r.yaml` 的 `max_episode_steps: 500`、`success_distance: 3.0`）([JanusVLN evaluation.py](https://github.com/MIV-XJTU/JanusVLN/blob/main/src/evaluation.py); [StreamVLN config](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/config/vln_r2r.yaml))。对同一批 `none` 轨迹按"到上限强制 STOP"重新记分，就能把"不会走"和"不会停"拆开——这是纯离线分析。同样可借鉴的是 GPT-6-Astra 的报告方式：50 集里 21 个被接受的 STOP（18 成功 / 3 失败，NE 3.04–4.07 m）与 29 个预算终止（8 成功 / 21 失败），把核验器的 false-accept（3/21）和过保守代价（8 个终止时在 3 m 内）同时摆出来 ([GPT-6-Astra, arXiv 2609.20116](https://arxiv.org/pdf/2609.20116))；BudVLN 定义的四类触发（Premature Stop >3.0 m、Forced Stop、Progress Stall 60 步无新路点、Off-track >3.0 m 或航向误差 >120°）可以直接用作我们的结局标签 ([BudVLN, arXiv 2602.06356](https://arxiv.org/html/2602.06356v1))。

---

## Oracle success 上升 12.83 点大半是机械效应，要按步数预算匹配后重算

OSR 定义为"曾进入 3 m"，对轨迹长度单调非减；一个跑满 500 步的 agent 比在第 60 步停下的 agent 有严格更多的机会登记 oracle success，所以 `none` 的 OSR 63.89→76.73 不能读成"路线跟随变好"。Anderson 等人在 2018 年就明确反对给"靠近但没发信号"记分："the agent must not merely stumble upon the goal, it must understand that the goal has been reached"，并因此推荐 SPL 为主指标——走了两倍路的 agent 即使 100% 成功 SPL 也只有 0.5；他们还建议报告"success rate as a function of the normalized inverse distance traversed" ([Anderson et al., arXiv 1807.06757](https://arxiv.org/pdf/1807.06757))。`none` 的 SPL 50.05→6.93、终距 4.86→7.09 m 已经说明了方向（项目记录）。文献里没有谁量化"OSR 随超时率膨胀多少"，通行的保护是 SPL、TL 与 nDTW 并报，以及把 OSR−SR 差作为终止质量诊断：HarnessVLN 加停止核验后 R2R 差距 15.0→13.0 pp、HM3D-OVON 却 18.0→19.0 且 SPL 34.2→33.0 **[secondary：lilys.ai 摘要，arXiv PDF 不可读]** ([HarnessVLN 摘要页](https://lilys.ai/ko/notes/daily-papers-20260916/harnessvln-agent-harness-navigation))；CA-Nav 发现 oracle-success-only 回合的约束满足分 0.50 低于成功回合的 0.69 ([CA-Nav, arXiv 2412.10137](https://arxiv.org/html/2412.10137v4))。

可执行的补救有三条，全部离线：(a) 把每个 `none` 轨迹在基线同回合的停止步截断后重算 OSR（匹配步数预算）；(b) 报告 stoppers 子集的 OSR 与终距；(c) 画 Anderson 式"成功率 vs 归一化行进距离"曲线，区分"更早找到"与"游荡撞到"。这些数字决定 `oracle`/`foreign` 全量结果出来后能否说"内容改变了去哪儿"而不只是"改变了什么时候停"。

---

## 计划修订清单：补四个格式保持空对照、五个 STOP 中心指标、六条判读规则

下表每一项都可以直接进入 `run_eval.sh --memory-mode` 或离线分析脚本；成本锚点来自项目记录（基线全量 6.54 h 双卡、`none` 因 500 步回合均耗 119.8 s/集；按 1,839 集推算，一个同样大面积超时的模式约需 30 h 双卡）。

| 编号 | 修订项 | 具体做法 | 文献/代码依据 | 成本（锚点） |
|---|---|---|---|---|
| M1 | `current` 空对照 | 8 个槽全部填会话起始帧，记忆句照旧 | Hase "分布内常数"替换；TVBench single-frame 对照 ([2410.07752](https://arxiv.org/pdf/2410.07752v3)) | ≈6.5 h（若正常停止） |
| M2 | `shuffle` ×2 种子 | 自身 uniform 帧按固定种子随机排序；两种子一致才下结论 | VBenchComp 双打乱 ([2505.14321](https://arxiv.org/pdf/2505.14321)) | ≈13 h |
| M3 | `reverse` | 自身 uniform 帧倒序 | 2607.12304 reversal 对照；TVBench reversed 列 ([2607.12304](https://arxiv.org/abs/2607.12304)) | ≈6.5 h |
| M4 | `black` | 8 张黑帧 + 记忆句 | NaVILA `vlnce_frame_sampling` 黑帧补位（`mm_utils.py` 31–49 行）([NaVILA repo](https://github.com/AnjieCheng/NaVILA/blob/main/llava/mm_utils.py))；Cuconasu 随机文档 ([2401.14887](https://arxiv.org/html/2401.14887v4)) | ≈6.5 h；若也触发超时则 ≈30 h |
| M5 | `uniform_colon` 小样本 | 评测句改为训练句"observations: <memory>."（训练有冒号、评测无） | 代码审计：dataset 773 行 vs eval 295 行 ([eval @ e48f6ff](https://github.com/InternRobotics/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_eval.py)) | 先 100 集开发子集（推算 <1 h） |
| M6 | STOP 中心指标升为共同主指标 | limit-hit 率；stoppers 内 SR；首次 STOP 的步数分布；STOP 时终距分布；BudVLN 四类触发标签 | GPT-6-Astra 的 accepted-STOP / budget 双表 ([2609.20116](https://arxiv.org/pdf/2609.20116))；BudVLN 触发定义 ([2602.06356](https://arxiv.org/html/2602.06356v1)) | 离线 |
| M7 | 双协议记分 | 每个模式同时报 Habitat 协议（须 STOP）与 JanusVLN 式"到上限强制 STOP 按终点记分" | JanusVLN `evaluation.py` `max_steps` 强制 `action = 0` ([JanusVLN repo](https://github.com/MIV-XJTU/JanusVLN/blob/main/src/evaluation.py)) | 离线（需终点位置日志） |
| M8 | 匹配预算的 OSR | 在基线同回合停止步截断后重算 OSR；报 stoppers 的 OSR/终距；成功率 vs 归一化行进距离曲线 | Anderson et al. ([1807.06757](https://arxiv.org/pdf/1807.06757)) | 离线（需逐步位置日志） |
| M9 | 预注册"记忆关键子集" | 用已有标志：重访（失败 18.2% vs 成功 9.1%）、入圈后离开（17.2% vs 0.9%）、晚期回退（21.0% vs 0.0%）、长路径（Dual-Anchoring 的 Long 段 [9.81, 21.04] m）、多楼层（如 ep 1121） | TVBench "不变性依赖基准" ([2410.07752](https://arxiv.org/pdf/2410.07752v3))；Dual-Anchoring 分段 ([2604.17473](https://arxiv.org/pdf/2604.17473)) | 离线；项目记录标志 |
| M10 | STOP-logit 探针 | 在每个会话边界生成处记录 {STOP, ↑, ←, →} 的 next-token 分布，按模式与步数索引绘制 | Hase "是否整体分布偏移"检验；L2Stop time embedding ([2009.13112](https://arxiv.org/pdf/2009.13112))；Behavioral Analysis 的 stop-probability 模板 ([2307.10790](https://arxiv.org/pdf/2307.10790)) | 需 adapter 捕获 logits；先在 20/100 集子集 |
| M11 | 记忆内容解码探针 | 用冻结策略的 8×196 记忆特征训练线性探针预测会话索引/已走距离/是否进过圈 | Wijmans 占据解码 IoU 32.5 vs 12.5 ([2301.13261](https://arxiv.org/pdf/2301.13261)) | 离线，特征需落盘 |
| M12 | 强化版 oracle | 20 集 oracle 与 uniform 平均重合 6.22/8 槽（项目记录）；增加 `oracle_distinct`（强制与 uniform 集合不相交或最大化时间/位姿差异） | 项目记录 | ≈6.5 h |

判读规则的修订建议（原预注册表的具体条文笔记未给出，以下按"ΔSR(`none`) 曾被当作记忆依赖度"的前提改写）：

**R1 格式效应。** Δ_format = 指标(`current`/`shuffle`/`black`) − 指标(`none`)，以 limit-hit 率为主、SR 为辅。若格式保持的空对照把 limit-hit 率拉回基线量级（82/1,839 ≈ 4.5%，推算），则 `none` 的 −43.72 pp 主要是格式/阶段效应，论文中只能作为"总效应上界"出现，不能作为"记忆信息价值"。

**R2 内容效应。** Δ_content 用两个配对量：SR(`uniform`) − SR(`foreign`) 与 SR(`oracle`) − SR(`uniform`)，全量 1,839 集，episode bootstrap 与 11 场景 cluster bootstrap 双 CI，McNemar。"不显著"不等于"等价"——建议预先声明一个等价边界（例如 ±2 pp，建议值，由团队定），CI 完全落入边界内才称"内容不敏感"。

**R3 STOP 指标共同主终点。** 任何模式的 SR 变化必须同时报 limit-hit 率与 stoppers 内 SR；只改变"何时停"而不改变"去哪儿"（匹配预算 OSR、stoppers 终距不变）的效应，归类为停止效应而非记忆效应。

**R4 子集分析。** 主结论在全量上给，但"内容不敏感"的声明必须在 M9 子集上复现；子集上 `oracle` 若显著优于 `uniform` 而 `foreign` 不劣于 `uniform`，解释为"策略只在内容极好时才读内容"。

**R5 G2 的 go/no-go。** SR(`oracle`) − SR(`uniform`) 低于等价边界（或 `oracle_distinct` 仍低于边界）→ 训练无关的记忆重选（G2）上限太低，移入 HPC 计划；G3/G4 按"外部核验器"故事推进。

**R6 双协议并报。** 每个模式同时给 Habitat 协议与强制 STOP 协议的 SR；两者的差即"会走不会停"的份额。

---

## G2–G5 逐条重评：G3 因 G1 变强，G2 因 G1 变弱，G4 要改写故事

先说 CVPR 的门槛。已确认的 2025–2026 接收论文（NavForesee、DecoVLN、AwareVLN 为 CVPR 2026；JanusVLN、NavFoM 为 ICLR 2026；NaVILA 为 RSS 2025；NavMorph 为 ICCV 2025）共享同一套实验结构：R2R-CE + RxR-CE val_unseen，15–22 行基线，3–5 张消融表，常有定性真机演示，**几乎从不报告种子/方差，也从不报告 STOP 或回合长度指标**；DecoVLN 明确"does not report stop-action accuracy or average episode length"，NavForesee"no seeds/error bars" ([DecoVLN, arXiv 2603.13133v3](https://arxiv.org/html/2603.13133v3); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/40151); [NavForesee](https://arxiv.org/html/2512.01550v2); [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_NavForesee_A_Unified_Vision-Language_World_Model_for_Hierarchical_Planning_and_CVPR_2026_paper.html))。问题驱动的论文能进：CVPR 2025 的 "Do Visual Imaginations Improve VLN Agents?" 增益只有约 1 点 SR、约 0.5 SPL ([CVF CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Perincherry_Do_Visual_Imaginations_Improve_Vision-and-Language_Navigation_Agents_CVPR_2025_paper.html))；Behavioral Analysis of VLN Agents 是纯干预式分析（HAMT 显式 stop 概率 0.72 vs 隐式 0.65），常被引为 ICCV 2023 但本次未确认 ([arXiv 2307.10790](https://arxiv.org/pdf/2307.10790))。但 2026 年的诊断类预印本（What Limits VLN → StereoNav；Dual-Anchoring；VLN-MME）无一例外都配了模型或基准。绝对 SOTA 已到 Dual-Anchoring 65.6/62.1（32×H200）、NavForesee 66.2/59.7（64×H20）、StereoNav 预印本 72.8（[Dual-Anchoring](https://arxiv.org/pdf/2604.17473); [NavForesee](https://arxiv.org/html/2512.01550v2); [What Limits VLN, arXiv 2605.13328](https://arxiv.org/pdf/2605.13328)），所以**建立在 StreamVLN 56.9 上的论文只能是"机制 + 可迁移的训练无关修复"，不能是榜单条目**。反过来，我们的 bootstrap/McNemar、limit-hit 率、stoppers 内 SR 这些指标在被检索的全部 2026 记忆论文里都没有——这是实打实的"证据贡献"。

| Gap | G1 后是否成立 | 新颖性 | 双 4090 可行 | HPC 版本（成本锚点，文献报告值） | 投稿风险 |
|---|---|---|---|---|---|
| G1 诊断 | **成立且变强**：冻结 video-LLM 导航器上的推理时记忆反事实、超时率、格式 vs 内容分解在文献中均无先例（笔记 streamvln_code KQ5、stop_progress KQ1） | 高（作为分析）；单独不够主会 | 已验证；补 M1–M4 约 26–52 h（推算） | 决定性因果实验：按 Hase 的"训练时暴露反事实"重训阶段一 StreamVLN 加**记忆 dropout**（无先例）并重跑 G1；锚点：StreamVLN 全程 ≈1,500 A100 GPU-h ([2507.05240v2](https://arxiv.org/html/2507.05240v2))，DecoVLN 规模 ≈600 GPU-h/8×A800 ([2603.13133v3](https://arxiv.org/html/2603.13133v3)) | 中：必须配修复或第二检查点才成论文 |
| G2 训练无关记忆重选 | **变弱**：若 `foreign` 全量复现零效应，冻结策略对槽内容几乎不读，训练无关重选的上限由 `oracle`−`uniform` 封顶；20 集 oracle 只换了 ≈1.8 槽就 +15 pp 但 n=20（项目记录） | 中；DecoVLN 已在 CVPR 2026 占"指令感知选 8 帧"（+3.6 SR，需重训 600 GPU-h）([2603.13133v3](https://arxiv.org/html/2603.13133v3)) | 可行，每配置 ≈6.5 h；Efficient-VLN 示警推理时换采样器掉 1.0–2.8 SR ([2512.10310v2](https://arxiv.org/html/2512.10310v2)) | 内容感知记忆监督/记忆 dropout 重训（无先例）；或 Dual-Anchoring 式 IPA 进度 token（IPA 单独 +3.9 SR/+3.2 SPL，32×H200，小时数未报）([2604.17473](https://arxiv.org/pdf/2604.17473)) | 高（单独投）；作为 G4 组件可接受 |
| G3 冻结策略上的 STOP 核验 | **变强**：G1 证明 STOP 是最脆弱的环节且由格式/阶段线索驱动；基线上限仍是 140 集 +7.61 pp（项目记录）；文献核验器通常只收回 OSR−SR 差距的 1/3–1/2（HarnessVLN 100 集 +4.0 pp [secondary]；C2Nav 绝对判断反而 31→21，见早期笔记 [2609.15142v1](https://arxiv.org/html/2609.15142v1)） | 中-高：无人在冻结**训练式** VLN-CE 策略上做全量 false-STOP/false-reject 核算（笔记 stop_progress KQ3 结论） | 可行：裁判仅在 STOP 时稀疏调用，GPU1 跑 Qwen2.5-VL-7B；每配置 ≈7–8 h（早期报告推算） | BudVLN 式 LoRA+GRPO 停止后训练：27 H800 GPU-h，+0.6 SR ([2602.06356](https://arxiv.org/html/2602.06356v1))；VLN-R1 式 RFT：7B 每 epoch ≈12 h/8×A800 但绝对 SR 仅 30.2 ([2506.17221](https://arxiv.org/html/2506.17221v2)) | 中：增益封顶；与 G1 机制合写"STOP 由阶段线索驱动→训练无关修复"叙事完整 |
| G4 条件化检索 + 核验 | **成立但需改写**：若策略不读内容，检索帧只能给裁判用，故事从"记忆增强"改为"外部证据核验器"；空位本身未被占 | 高（两份早期笔记独立确认无先例） | 可行，裁判稀疏触发 ≈8–10 h/配置（早期报告推算） | 把检索/核验信号蒸馏回策略（Dual-Anchoring MLA 式辅助头 +5.6 SR，32×H200）([2604.17473](https://arxiv.org/pdf/2604.17473)) | 中：需同时打败 `recent` 与 `uniform` 两个便宜基线 |
| G5 视图重识别编码器基准 | 不变 | 中（无人在 VPR/MP3D 上测过 V-JEPA 2/2.1） | 完全离线 | 无需 HPC | 低（workshop 级） |

有 HPC 时最有意思的不是"更大的记忆"，而是**因果闭环**：Dual-Anchoring 的 IPA（模型先生成已完成/未完成子目标再出动作）单独 +3.9 SR、与 MLA 合计 +8.7，且相对 SPL 增益从短路径 +12.6% 升到长路径 +33.2%，这恰好是"给模型一条显式进度通道"的实验；AwareVLN（CVPR 2026）用"progress division"数据引擎做同一方向 **[abstract only]**；NavFoM（ICLR 2026）用"temporal-horizon identifier tokens" ([Dual-Anchoring](https://arxiv.org/pdf/2604.17473); [AwareVLN CVPR poster](https://cvpr.thecvf.com/virtual/2026/poster/38378); [NavFoM, ML Anthology](https://mlanthology.org/iclr/2026/zhang2026iclr-embodied/))。决定性的 HPC 实验是：在加了进度/步数 token 或记忆 dropout 的模型上重跑 `none`——如果 STOP 不再坍塌，G1 的机制就从相关变成因果。成本按 8×A100 跑 1–2 周 ≈1,300–2,700 GPU-h（推算），够一次 StreamVLN 级完整配方或 2–5 次 Efficient-VLN 级配方（282 H800 GPU-h，v1 为 Qwen2.5-VL-3B，SR 60.8/64.2†）或 15–30 次 Goal2Pixel-2B（2×H100、80 GPU-h、SR 54.1）([Efficient-VLN v1](https://arxiv.org/html/2512.10310v1); [Goal2Pixel](https://arxiv.org/pdf/2606.01621))。注意 Efficient-VLN 两个版本不一致：v1 是 3B/8×H800/282 GPU-h，v2（2026-06-29）改为 Qwen3-VL-8B 并报 Uniform/Uniform 73.2 ([v2](https://arxiv.org/html/2512.10310v2))。

只有双 4090 时的边界很清楚：没有任何已发表工作在 24 GB 消费卡上 LoRA/QLoRA 微调过 VLN-CE video-LLM（笔记 hpc KQ2 的检索结论）；BudVLN 的 27 H800 GPU-h 换算到 2×4090 只能"合理推测为数天"（推算，无任何论文给 4090 训练时长）；仓库里虽有 `--lora_enable`/`--bits 4` 的 LLaVA 式管线，但官方脚本全是 DeepSpeed ZeRO-2 全参数 8 卡（项目记录）。最便宜且有先例的训练是 NavMorph 式"冻结策略 + 单张 3090 上的小模块"（+4.14 SR 单目 R2R-CE）([NavMorph, ICCV 2025](https://arxiv.org/html/2506.23468v2))——这正是下一节 RSI 分支的形态。

---

## RSI 分支：首选"冻结策略自评的记忆槽选择器"，备选"train split 自标注的比较式 STOP 闸门"

RSI 五个家族里，只有"改外部记忆内容"与"小侧模块"两类能保持 7B 冻结、提示词不变（笔记 rsi KQ1 的结论）。提示词式反思（Reflexion/ExpeL/AWM）在这里不可用：StreamVLN 的提示是固定模板，`none` 已经证明改一句话就能把 SR 砸掉 43.72 pp（项目记录）；而且 Huang 等人证明没有 oracle 标签的"intrinsic self-correction"让 GPT-4 在 GSM8K 从 95.5 掉到 89.0，先前的增益"result from using oracle labels" ([Huang et al., arXiv 2310.01798](https://arxiv.org/html/2310.01798v2)，ICLR 2024 **[recalled]**)。跨回合在评测场景上累积经验的方法——IVLN tours（CVPR 2023）、GSA-VLN（ICLR 2025）、Memoir、FSTTA（ICML 2024）——在文献里全部被当作**独立协议**报告，从不并入标准 val_unseen 表；IVLN 甚至发现把 HAMT 历史跨回合延长反而"falls well short of episodic HAMT"，GSA-VLN 里仅仅"存在"持久记忆的 GR-DUET 变体（56.8/47.5）与 DUET（57.7/47.0）无异 ([IVLN](https://arxiv.org/html/2210.03087v3); [GSA-VLN](https://arxiv.org/html/2501.17403v1); [FSTTA](https://arxiv.org/html/2311.13209v4))。所有 VLN 自训练论文（StreamVLN DAgger +5.5 SR、CorrectNav 65.1 SR、ReflectVLN 62.8 SR、VLN-R1、Nav-R1）都在 **train split** 上滚自身轨迹、用特权专家重标，然后微调；它们的算力是 8×A100 每轮 20 h（CorrectNav）、32×H20 共 ≈76 h（ReflectVLN）、8×A800 ([CorrectNav, arXiv 2508.10416](https://arxiv.org/html/2508.10416v1); [ReflectVLN, arXiv 2607.12680](https://arxiv.org/html/2607.12680v1); [VLN-R1](https://arxiv.org/html/2506.17221v2))，属于 HPC 计划。

**首选分支 B1：Policy-scored memory selector（Frame-Voyager 配方，P1 协议）。** 顶会依据是 Frame-Voyager（ICLR 2025）：对每个 (视频, 查询) 均匀采 M 个候选帧，枚举 T 帧组合，用**冻结**参考 Video-LLM 对真实答案的语言建模损失给每个组合打分，再用 pairwise ranking loss 训练选择器；"the LLM stays frozen during Frame-Voyager's training, and … no parameters are updated during inference"；VILA-8B 从均匀采样到 +Frame-Voyager：Video-MME 47.5→50.5、MLVU 46.3→49.8、NextQA 55.6→60.8；训练用 8×H100 约 8 h，但数据构造的剪枝把构造时间压到 4.4% ([Frame-Voyager, arXiv 2410.03226](https://arxiv.org/html/2410.03226v3); [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d18d208fa9c333483e5724ade7beff0f-Abstract-Conference.html))。它之所以是 RSI：监督信号是冻结策略**自己的**动作似然（reflective），而"选择器→新 rollout→重新打分"可以迭代（recursive，CorrectNav 式飞轮但只有选择器在学）。它之所以干净：训练数据来自 R2R-CE train split（`streamvln_dagger.py` 已经在 `split: train` 上运行，专家是 Habitat `ShortestPathFollower`，并把模型 STOP 且终距 ≥3.0 m 的情形交给专家接管；项目记录），选择器训练完即冻结，val_unseen 只评一次，与现有 1,839 集配对管线直接可比。

最小实验设计：(1) 在 train split 的一个子集上用冻结策略滚 rollout（或直接复用 DAgger 收集脚本的执行轨迹）；(2) 在每个会话边界（第 32n 步）枚举 K 个候选 8 帧集合（uniform、recent、oracle 式、随机子集、打乱），对每个候选做一次冻结策略的前向，记录专家/DAgger 后续 4 个动作的 NLL；(3) 用 G5 评出的冻结编码器（SigLIP/DINOv2/V-JEPA 2.1）给每帧嵌入，加指令嵌入，训练一个小的 pairwise ranking 选择器；(4) 冻结，接到 `--memory-mode selector`，全量 1,839 集评一次，终点 = SR/SPL/OSR + limit-hit 率 + stoppers 内 SR + M9 子集 + 选择器与 uniform 的槽重合率 + 每边界延迟。算力全部是前向：成本 ∝ K × 边界数 × 一次 prefill，上界可用"1,839 集完整 rollout 6.54 h"换算（项目记录）；不碰策略权重，不改提示。Go/no-go 必须前置：全量 `oracle` − `uniform` 若低于等价边界，选择器没有可学的余量——20 集的 +15 pp 是在平均只换 1.8 个槽的情况下得到的（项目记录），既是希望也是警告（选择器可能学会"复制 uniform"）。风险三条：训练/推理采样分布错配（Efficient-VLN 换采样器 −1.0 到 −2.8 SR，[2512.10310v2](https://arxiv.org/html/2512.10310v2)）；`foreign` 若在全量复现零效应，则本分支预期为零，需在设计文档里写明"零结果同样回答了问题"；ReAP 式负迁移——反思记忆在原本成功的任务上最多 84%、某站点 −22.2 点 ([ReAP, arXiv 2506.02158](https://arxiv.org/html/2506.02158v1))——对应到这里就是选择器在基线成功的 1,035 集上的误伤率，必须单独报。

**备选分支 B2：train split 自标注、冻结后评估的比较式 STOP 闸门（与 G3 合流）。** 顶会/代码依据：StreamVLN DAgger 脚本的 ≥3.0 m 特权 STOP 规则给出 train split 上的 STOP 正负标签（项目记录）；C2Nav 的 look-back 比较 + 交换顺序 + 不一致即弃权（早期笔记，[2609.15142v1](https://arxiv.org/html/2609.15142v1)；本次会话 PDF 不可读，**未再确认**）；GPT-6-Astra 的 accepted/budget 双表 ([2609.20116](https://arxiv.org/pdf/2609.20116))。做法：冻结 Qwen2.5-VL-7B 作裁判放 GPU1，只在策略发 STOP 时触发，用 train split 自标注数据只拟合提示变体与接受阈值，冻结后在 val_unseen 全量报 SR/SPL、>3 m 处 STOP 数（false-STOP）、1,035 个基线成功集上的误拒率。它满足"干净协议"和"冻结 7B 旁路"，但它本质上就是 G3 加一个自标注环节，不算独立的第三分支。风险：绝对式"到了吗"判断会崩（C2Nav 31→21）；过保守把 136 个停错换成游荡/超时并压 SPL（HarnessVLN HM3D SPL −1.2 [secondary]；GPT-6-Astra 8/29 预算终止回合其实在 3 m 内）。

**可选的 P2 回合内变体（建议，非文献原方）：记忆模式自洽性 STOP 门。** 策略在会话边界发 STOP 时，用另一个分布内记忆（`recent` 或 `shuffle`）重跑该边界一次生成，两次都 STOP 才接受；只在 STOP 事件触发，不用 oracle，不跨回合，天然合法。它借的是 C2Nav 交换顺序弃权与 VBenchComp 双打乱的思路；若 `foreign` 零效应成立，换记忆大概率翻不动 STOP，这本身也是诊断信息。

**明确不建议的 RSI 形态。** (i) 在 val_unseen 场景上累积记忆/规则的 P3（EvoMemNav 场景级先验、VTM-Nav 场景记忆、CMMR-VLN 的"按终点位置判成败再更新"——后者是 oracle 反馈，且论文未说明记忆来源 split）([EvoMemNav](https://arxiv.org/abs/2606.03509); [VTM-Nav](https://arxiv.org/abs/2607.14514); [CMMR-VLN](https://arxiv.org/html/2603.07997v1))；若非要做，必须按 GSA/FSTTA 模板：顺序打乱多次、报按回合序号的曲线、带 memory-reset 对照，并单列为"scene-adaptation"轨道。(ii) 测试时 LoRA：Reflective Test-Time Planning 用 rank-4 LoRA，rank 升到 (16,32)/(32,32) 就从 53.0% 崩到 41.5%/34.8%，且破坏"冻结" ([arXiv 2602.21198](https://arxiv.org/html/2602.21198v1))。(iii) 用侧车 VLM 自评成败驱动跨回合更新：Huang 等人与 Reflective TTP 的消融（去掉事后重评分，Preparation 掉到 3.17%）都说明自评信号会把系统带偏。

---

## 给服务器 agent 的执行清单草稿

| 步 | 任务 | 产出 | 预计时长（锚点） | 依赖/备注 |
|---|---|---|---|---|
| 0 | 确认 `g1_full_none` 日志是否含逐步位置、终点位置、每次生成的原始文本；确认 1,795 与 1,839 的差额原因；统计 `none` 的 STOP 中有多少来自 `len(action_seq)==0` 回退（eval 340–341 行） | 数据可用性清单 | <1 h | 决定 M7/M8 能否离线完成 |
| 1 | 跑完排队的全量 `oracle`、`foreign` | 两个模式的配对分析（SR/SPL/OSR、CI、McNemar、类别迁移、首次分歧） | ≈6.5 h × 2（项目记录） | 已排队 |
| 2 | 离线：M6 STOP 指标、M7 双协议记分、M8 匹配预算 OSR、M9 子集，对 `uniform`/`none`/`oracle`/`foreign` 四模式统一出表 | 一张 TVBench 式总表（模式 × 指标 × Δ 与 CI） | 离线 | 依赖步 0 |
| 3 | 实现 `current`、`shuffle`（种子参数）、`reverse`、`black` 四个模式；在 20 集工程子集上做确定性检查（1–32 步动作必须与 uniform 一致） | 通过确定性检查的四个模式 | <1 天 | 记忆帧与 `<memory>` token 在 `MEMORY_TOKEN_INDEX` 处拼接，不能只删句子保留帧或反之 |
| 4 | 按 `current` → `shuffle`(种子 A) → `black` → `shuffle`(种子 B) → `reverse` 顺序跑全量 | 五次全量配对结果 | ≈6.5 h 每个；若触发大面积超时约 30 h（推算） | 先看 `current` 是否恢复正常停止，决定后续顺序 |
| 5 | M10 STOP-logit 探针：adapter 捕获会话边界的 next-token 分布；20 集 + 100 集开发子集，全部模式 | P(STOP) vs 步数索引、vs 模式 的曲线 | <半天 | 需改 adapter，不改模型 |
| 6 | M5 `uniform_colon` 在 100 集开发子集 | 格式敏感性的一个廉价数据点 | <1 h（推算） | 阳性则全量 |
| 7 | M12 `oracle_distinct` 全量 | 内容上界的第二估计 | ≈6.5 h | 仅当步 1 的 oracle−uniform 落在等价边界附近时才跑 |
| 8 | 按 R1–R6 出修订后的判读表，更新预注册文档与仓库 README | 判读结果 + 修订记录 | 离线 | 在任何 G2/G3/G4 开发之前完成 |
| 9 | 启动 G5 离线编码器基准（GPU1 空闲时并行） | Recall@1/5 表 | 小时级（早期报告推算） | 为 B1 选嵌入 |
| 10 | B1 go/no-go：若步 1 的 oracle−uniform 超过等价边界且 foreign 显示内容效应，启动 Frame-Voyager 式选择器的 train split 打分流水线；否则把 B1 记为"预期零结果"并转向 B2/G3 | 决策记录 | — | 不改策略、不改提示、不碰 val_unseen |

---

## 结论

G1 改变的不是某个 gap 的排序，而是整个项目的问题陈述：StreamVLN 对记忆块的依赖至少有一大半是对"块在不在"的依赖，而非对"块里是什么"的依赖，并且这种依赖通过 STOP 决策表现出来。这把两件原本分开的事——记忆检索（G2/G4）与停止核验（G3）——合成了一个机制："记忆块充当回合阶段线索，阶段线索门控 STOP"。文献里没有人测过这件事，也没有人在冻结 video-LLM 导航器上报告过超时率、stoppers 内 SR 或格式保持的空对照；这组测量加上一个训练无关的修复、再在第二个能装进 24 GB 的检查点上复现（InternVLA-N1 在 4090 上占 20 GB，[2512.08186v1](https://arxiv.org/pdf/2512.08186v1)），比任何单一模块 +2 点更接近 CVPR 审稿人会记住的东西。

对 RSI 的判断也随之明确：在冻结策略、固定提示、val_unseen 不可触碰的三重约束下，"自我改进"只能发生在 train split 上、只能改侧模块或记忆内容、而且其天花板由排队中的全量 `oracle` 决定。如果 `oracle` 全量只比 `uniform` 高一两个点，那么双 4090 上没有任何 RSI 分支能在标准表上做出像样的数字——这个结论本身就应该写进论文，作为把"更好地选记忆"这条路线交给 HPC 计划（记忆 dropout + 进度 token 重训，再重跑 G1 电池）的依据。
