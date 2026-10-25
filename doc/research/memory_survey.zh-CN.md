# 记忆块是阶段线索：冻结 StreamVLN 的训练无关记忆干预文献调研（2023–2026）

> **日期**：2026-10-22
> **状态**：综述，未运行任何新实验；所有标注"项目记录"的数字来自 notes/00_project_context.md，本文未重新测量任何指标。
> **范围**：（1）逐篇核实项目负责人列出的十篇论文；（2）沿六条线追踪 2023–2026 年 VLN / 具身智能体的记忆优化文献并上下追引；（3）把文献对照到 G1 记忆反事实诊断（STOP 坍塌 / 阶段线索）、超时率与 804 个失败分类；（4）在"冻结 StreamVLN v1-3、双 RTX 4090、不改提示词、暂不微调"的约束下给出训练无关推理时干预的排序；（5）为 HPC 可用后的微调阶段（memory dropout / progress token）给出设计与成本锚点。
> **读者**：项目负责人（Xin）与后续 agent；拟作为 doc/research/memory_survey.zh-CN.md 入库。
> **与早期综述的关系**：建立在本项目 2026-10-10 综述与 2026-10-12 复盘之上。两份早期综述的结论（视频 LLM 历史记忆从"全帧 → 均匀 8 帧 → 指令打分选择"演进且总伴随重训；"仅相关性 top-k"输给均匀采样；停止验证器只收回 OSR–SR 差距的 1/3–1/2，绝对式"我到了吗"判断有害；JEPA/世界模型从未用于 VLN-CE 记忆检索或停止验证）在此视为已知，本文只在定位新发现时引用，不再重述；已被早期综述覆盖的百余篇论文仅在必要处引用。
> **来源与标记**：七份研究笔记（notes/00_project_context.md 至 notes/06_sota_landscape_and_finetuning_stage.md）。文献数字一律附 arXiv ID 或 URL 链接，并分三类标注：**文献报告值**（作者报告）、**项目记录**（本项目测得）、**推算 / 建议**（本文估计或建议）。保留研究员的可靠性标记：[secondary]（二手摘要页）、[abstract only]（仅读摘要）、[unverified]（未核实）、[recalled]（凭记忆）、[title only]（仅见标题）、[derived]（由作者表格推算）。venue 仅在会议/期刊/CVF/ACL Anthology/PMLR/OpenReview 页面确认时写出，否则写"venue 未确认"。

## 1. BLUF / 一页纸结论

**自 2026-10-12 复盘以来最重要的变化：文献中出现了唯一一篇在冻结 StreamVLN、全量 1,839 回合 R2R-CE val_unseen 上做训练无关干预的论文，而它靠的是改提示词。** ReInsVLN（[arXiv 2610.26545](https://arxiv.org/html/2610.26545)，2026-10-19，venue 未确认）在第 2 与第 13 次决策调用中插入一段固定的"回顾已保留历史并复述指令"文本，并对视觉 token 做压缩，报告 StreamVLN SR 55.79 → 64.27、SPL 49.90 → 56.42（仅提醒 60.96，仅压缩 56.77；提醒单独收回 173 个基线失败、带来 78 个回退），但它自建的 ReInsBench 对照基准只给出 +2.34 pp、95% 轨迹簇区间 [−0.99, 5.68]，且不报告 OSR、STOP 统计、超时率或回合长度，作者自己也承认"十一个净成功中有七个发生在初始登记阶段，而登记可能先于提示词真正被使用，对 StreamVLN 尤其如此"（文献报告值）。它的 StreamVLN 基线 55.79 / 49.90 与本项目的 56.28 / 0.5005（项目记录）相差不到 0.5 pp，因此它既是本项目"不改提示词"规则的最强反例，也是最便宜的同机复现对象，而不是可以直接拿来用的构件。

**十篇清单中有六篇被误述或半误述，四篇基本准确但省略了决定性前提。** DecoVLN（[arXiv 2603.13133](https://arxiv.org/abs/2603.13133)，CVPR 2026 已确认）的"纠错"是训练期的测地距离门控纠正微调（τ = 3，≈180K 纠正样本，≈600 GPU-h），推理时没有任何审计或纠偏模块；MemoryVLN 真名是 "From Ego-Aware Memory Representation to Cross-Context Memory Reuse"（[arXiv 2610.18478](https://arxiv.org/abs/2610.18478)，venue 未确认），是带冻结 VGGT 几何 token、6 维位姿与分层记忆库的重训 LVLM，没有物体场景图也没有俯视轨迹图，R2R-CE SR 54.76 低于 StreamVLN [secondary]；ESceme 是 IJCV 2025（2024-07 在线）而非 CVPR 2023，其按回合重置记忆的变体 SR 55 / SPL 51 低于无记忆 HAMT 的 65.7 / 60.9——这是文献中与 G1 `none` 坍塌最接近的类比；VISTA（[arXiv 2610.02200](https://arxiv.org/abs/2610.02200)）是 ARC-AGI-3 等视觉游戏的 harness，没有任何具身实验；ViLoMem（[arXiv 2511.21678](https://arxiv.org/abs/2511.21678)，CVPR 2026 已确认）只做静态多模态问答且有多处负结果；LH-VLN/MGDM 的"长期记忆"是从 LHPR-VLN 数据集检索而非智能体自身历史，且所有表格 SR 为 0；CVLN 的 PerpR 用智能体自身动作困惑度做训练期回放选择；Visual Imaginations 重训 HAMT/DUET 仅 +1.02 SR 且无显式匹配。MapNav（ACL 2025 已确认）与 OVER-NAV（CVPR 2024 已确认）描述基本准确，但前者的消融显示模拟器俯视图比无地图更差，后者依赖 IVLN 跨回合巡游协议。

**文献从机制层面支持 G1 的"记忆块是回合阶段线索、阶段线索门控 STOP"解读，但没有人做过同类测量。** 注意力汇（attention sinks）是内容无关的位置偏置，在随机 token 序列上也会出现（[ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/f1b04face60081b689ba740d39ea8f37-Paper-Conference.pdf)）；填充 token 带来与内容无关的增益，而打乱或放错位置即失效（[arXiv 2607.03502](https://arxiv.org/html/2607.03502)）；视频 LLM 的稳健性阶梯"全黑 < 单帧重复 < 打乱 ≈ 原序"（LLaVA-Video-7B 0.351 / 0.443 / 0.628 / 0.638，[arXiv 2607.13305](https://arxiv.org/pdf/2607.13305)）与 G1 的 `current` −16.75 pp、`shuffle` −3.97 pp（项目记录）方向一致；NaVILA 去掉 STOP 标签再平衡后 SR 49.7 → 30.0（[arXiv 2412.04453](https://arxiv.org/pdf/2412.04453)）说明 STOP 是脆弱的受门控决策；StreamingVLM 的固定上下文格式一旦被外来驱逐策略破坏即输出 0.00（[arXiv 2510.09608](https://arxiv.org/html/2510.09608v2)）。但 2025–2026 年全部 R2R-CE 视频 LLM 导航论文（从 NaVid 到 SimpleVLN）都不报告种子、STOP 准确率、超时率或回合长度分布，也没有任何论文在冻结检查点上做推理时记忆反事实——G1 仍是唯一的此类测量，没有论文操纵冻结模型的"时间流逝感"，也没有论文分析无历史时为何跑过头。

**对双 4090 阶段的结论：记忆槽不是可用的增益通道，外部闸门才是。** 六条线一致指向：向冻结 7B 开源模型的视觉输入注入标记、文字、地图或生成图，没有一例正结果（SoM 作者自述 LLaVA-1.5 与 MiniGPT-v2"几乎无法解读标记"，[arXiv 2310.11441](https://arxiv.org/html/2310.11441)；文字叠加使 Qwen3-VL 翻转 19–49% 的答案，[arXiv 2602.06652](https://arxiv.org/pdf/2602.06652)；坐标地图让 GPT-4V 变差，模拟器俯视图让 MapNav 变差；生成视图比真实视图差 8 SR，[arXiv 2410.09874](https://arxiv.org/html/2410.09874v1)）；而对冻结策略有效的训练无关包装全部是 +1 到 +2 SR 量级（DART-VLN、EVE、ATENA 的 R2R-CE 行），更大的增益都伴随训练或前沿闭源模型在 100 回合子集上的结果。因此本文把 STOP 侧干预（P2 记忆重询自一致闸门、G3/B2 比较式验证器，二者都不向策略注入任何文本）排在首位，把"一槽负对照"（black / map-in-slot / goal-image-in-slot / 伪进度锚）作为 G1 的"记忆格式"扩展（预期 ≈0 或为负、便宜、首创），把负责人的"犹豫触发检索 + 文本提示"草图拆开：在固定提示词规则下只有触发器与检索存活，文本通道关闭；是否放开提示词是一个需要负责人决断的权衡——ReInsVLN 与 Route2Step 表 5（给冻结 StreamVLN 追加"Current Sub-instruction" +0.6 SR / +1.8 SPL，[arXiv 2608.03143](https://arxiv.org/html/2608.03143v1)）是必须先在本机复现的先例。

**对 HPC 阶段的结论：三臂 LoRA（对照 / memory dropout / dropout + 阶段或进度 token），每臂在 uniform / current / none 三种记忆模式下按 G1 后报告规则评估。** 没有任何 VLN 或视频 LLM 导航论文在训练时随机丢弃历史/记忆块，最近的先例在操作领域（Variable History Training 以 p = 0.8 保留全上下文，[arXiv 2606.16447](https://arxiv.org/html/2606.16447)；MAMMOTH 伯努利模态掩码 p = 0.5，[arXiv 2607.12965](https://arxiv.org/pdf/2607.12965)；BPP 指出无记忆策略会"过早按下完成键"，[arXiv 2602.15010](https://arxiv.org/html/2602.15010v1)）与流式视频 LLM（VideoLLM-online 用 LoRA 训练逐帧 EOS 头，[arXiv 2406.11816](https://arxiv.org/html/2406.11816v1)）。成本锚点（文献报告值）：StreamVLN ≈1,500 A100 GPU-h、DecoVLN ≈600 GPU-h、NaVid 672、Uni-NaVid 1,400、Efficient-VLN v1 282 H800 / v2 544 H200、BudVLN LoRA 阶段 27 H800、MapNav ≈240 A100 GPU-h；一次覆盖 10–30% VLN 片段的 LoRA 干预微调约 30–100 H200 GPU-h（推算）。StreamVLN 仓库自带未写入文档的 `lora_enable`（r = 64, α = 16）与 `bits ∈ {4, 8, 16}` NF4 开关（[GitHub](https://github.com/InternRobotics/StreamVLN)），使之成为配置问题而非工程问题；但训练片段需要 61 个 MP3D 训练场景与训练轨迹，项目记录目前只核验了 11 个 val_unseen 场景及其标注，训练数据是否已在本地未见记录，数据的获取与确认是 HPC 阶段的前置条件。

**决定更新（2026-10-25）。** 负责人已放开"提示词模板不变"的约束（[ADR 0002](../decisions/0002-prompt-template-relaxed.zh-CN.md)）。工作设计按 6.2 节的选项 B：改提示词的干预作为单独的实验臂报告，固定提示词臂（第 6 节候选 1–7）仍承担论文主张；文本臂 1（ReInsVLN reminder-only 同机复现）提前到 7.2 节第 1–2 周的策略 GPU 空闲时段，详见 6.2 节末的决定记录。

## 2. 十篇参考论文核实表

下表每篇一行；"领队描述"指 notes/00_project_context.md 第 6 节记录的原始说法。数字均为文献报告值，来源链接在"真实出处"列；[secondary] 等标记随数字保留。

| 论文 | 真实出处（arXiv ID、venue、日期） | 领队描述是否准确 | 实际机制 | 基座与基准 | 训练无关？冻结策略？ | 作者报告数字 | 未报告项 | 对本项目的含义 |
|---|---|---|---|---|---|---|---|---|
| 1. VISTA: A Visual Harness for Reasoning in an Interactive World | [arXiv 2610.02200](https://arxiv.org/abs/2610.02200) v1 2026-10-01（Kaiming He 组，[HTML](https://arxiv.org/html/2610.02200v1)）；venue 未确认 | 两点描述（无损视觉记忆、可回看早先帧/放大区域）**准确**，但场景是视觉游戏与谜题，非具身 | harness 无损保存每一帧（含动画中间帧），`inspect` 放大矩形区域或取回早先若干帧，`read_pixels` 读像素；回看由模型自行发起，无固定调度、无不确定性触发；上下文将满时写交接摘要；另有 GUIDE.md / WORKING.md 两个笔记文件 | Claude Opus 5.0、GPT-5.6 Sol、GLM-5.3 Flash；ARC-AGI-3（25 个公开游戏）、GameWorld、AI GameStore、BabyVision | 训练无关（"不涉及任何训练模型"）；被包装的是通用推理模型，不是冻结导航策略 | ARC-AGI-3 RHAE：Opus 5.0 40.68 → 100.00，GPT-5.6 Sol 13.33 → 99.00；BabyVision 41.0 → 63.2；累积消融中"无损记忆 + 回看"贡献 70.05 → 94.10；每局 30.7M token（200K 上下文） | 回看调用频率与单次延迟；GameWorld / AI GameStore 具体数字（仅图）；任何具身/导航实验；尚无引用论文 | 回看增益只出现在"会自己提问"的推理模型上，对不能提问的冻结策略没有触发器可借；与 VISTAv2（[arXiv 2512.00041](https://arxiv.org/abs/2512.00041)，生成式世界模型 VLN）和 "VISTA: Generative Visual Imagination for VLN"（[arXiv 2505.07868](https://arxiv.org/abs/2505.07868)）重名，引用时须区分 |
| 2. ViLoMem: Agentic Learner with Grow-and-Refine Multimodal Semantic Memory | [arXiv 2511.21678](https://arxiv.org/abs/2511.21678) v1 2025-11-26 / v2 2026-05-02；**CVPR 2026 poster 已确认**（[CVPR 页](https://cvpr.thecvf.com/virtual/2026/poster/36737)） | 机制描述（双流 schema 记忆、闭环反思成结构化准则、插件式）**准确但不完整**：只做静态问答、写记忆需要真值验证器、注入通道是提示词文本、记忆跨回合 | 逻辑记忆 = 文本准则列表；视觉记忆 = (准则, 源图) 对；两阶段检索（图像嵌入 top-k 再文本重排）+ 问题感知注意力图作辅助图像；grow-and-refine 按相似度阈值合并或新增；只有答错（与真值比较）才生成记忆 | 求解器 GPT-4.1 / Qwen3-VL-235B / Qwen3-VL-8B；MMMU、MathVista、MathVision、HallusionBench、MMStar、RealWorldQA、WeMath、MathGlance（CVPR 版"九个基准"） | 求解器权重不更新，但提示词被修改；跨回合记忆 | GPT-4.1：MMMU 74.00 → 77.26，MathVista 70.40 → 76.88，MathVision 46.12 → 53.95，HallusionBench 58.50 → 75.29（仅 step 提示已 74.44）；Qwen3-VL-8B MMMU 66.38 → 69.90；**负结果**：Qwen3-VL-235B RealWorldQA 79.30 → 77.22；注意力图使 GPT-4.1 MathVision 53.95 → 50.66；跨基准记忆使 Qwen3-VL-8B MMMU 降到 65.14；66 个 MMMU 回退中 44 来自空检索；Dynamic Cheatsheet 多数基准低于无记忆基线 | 阈值 τ、k 数值；任何序列决策或具身任务 | 三重不适用（需真值验证器、文本通道、跨回合）；其负结果是"文本准则记忆会拖低强基座，失败点在检索触发而非内容"的证据；血统来自 ACE（[arXiv 2510.04618](https://arxiv.org/abs/2510.04618)，ICLR 2026 按 arXiv 注释 [abstract only]） |
| 3. DecoVLN: Decoupling Observation, Reasoning, and Correction for VLN | [arXiv 2603.13133](https://arxiv.org/abs/2603.13133) v1 2026-03-13、v3 2026-03-26 [secondary]（[HTML v3](https://arxiv.org/html/2603.13133v3)）；**CVPR 2026 poster 已确认**（[CVPR 页](https://cvpr.thecvf.com/virtual/2026/poster/40151)） | **误述**：不存在"独立评估轨迹合理性并纠正漂移的推理时纠错模块" | "纠错" = 状态–动作对级纠正微调：SFT 策略在 Habitat 滚动，到专家轨迹的最小测地距离 0 < DM ≤ τ = 3 时由 ShortestPathFollower 标注纠正动作并加入 ≈180K 纠正样本，DM > τ 则中止回合，再与 LLaVA-Video-178K 混合微调（即信任域门控的 DAgger）；推理时策略不变。AMR 记忆 = 指令相关性 + 视觉多样性 + 时间覆盖贪心选 K = 8 帧，每步重算，另加最近 4 帧，输出 4 动作块 | LLaVA-Video-7B（SigLIP + Qwen2-7B）；R2R-CE / RxR-CE val-unseen；≈360K SFT 样本；8×A800 ≈600 GPU-h | 否；AMR 只在用 AMR 训练过的模型上评估过 | R2R-CE NE 5.01 / OSR 63.5 / SR 56.3 / SPL 50.5；RxR-CE SR 54.2 / SPL 46.3 / nDTW 63.5；AMR 相对均匀采样 +3.6 SR（47.3 → 50.9）；纠正微调 +5.4 SR（50.9 → 56.3）；τ = 1 / 3 / 6 → 53.7 / 56.1 / 55.9；vs DAgger 240K 56.0；StreamVLN 在表 1 为 52.8、表 7 为 55.7（RGB）/ 56.9（RGB-D） | STOP 准确率、回合长度、超时率、种子；λ_R、w_V、w_T 数值；真机只有定性结果 | 记忆再选择的增益只在"用它训练"时出现，与 G1 oracle ≈ 0（项目记录）一致；纠正微调（+5.4）是 HPC 阶段的先例；不要用其表 1 的 StreamVLN 行当基线锚 |
| 4. MemoryVLN: Memory-Augmented VLN（领队称 ICLR 2026 / OpenReview） | 真名 "MemoryVLN: From Ego-Aware Memory Representation to Cross-Context Memory Reuse in Vision-Language Navigation"，[arXiv 2610.18478](https://arxiv.org/abs/2610.18478)，2026-10-13，cs.RO；**venue 未确认**（未查到 OpenReview / ICLR 2026 记录）；全文多次限流，机制与数字取自 [alphaXiv 摘要](https://www.alphaxiv.org/abs/2610.18478) [secondary] | **误述**（标题、venue、机制均对不上）：没有"局部场景图 + 物体实体"，没有"历史动作俯视可视化" | [secondary] 长序列压缩（分块、近期块更多帧配额、块内关键帧采样）；自我感知视觉空间表示 = Qwen ViT 2D 语义 token + 冻结 VGGT 3D 几何 token 残差相加 + 6 维位姿；分层记忆库 = FIFO 短期池 + 容量受限长期池（合并相似槽）+ 带置信门控写回的跨回合 context bank（回合内记忆重置，bank 在"环境范围"内持续）；Top-K 检索与当前视觉 token 融合 | LVLM（规模未见）+ 冻结 VGGT；R2R-CE / RxR-CE val-unseen（摘要称 RxR-CE 3,669 回合） | 否（标准 VLN 轨迹训练，无 DAgger，无额外导航数据） | [secondary] R2R-CE NE 3.52 / SR 54.76 / SPL 50.26（配对 SR 差"为正但不显著"）；RxR-CE SR 57.2 vs JanusVLN 51.0（配对 bootstrap CI +4.5 至 +8.0 pp，McNemar p = 2.71e-12；消融表给 57.84 / 50.42）；去掉 context bank 57.84 → 57.37；去掉长序列压缩 OOM | 运行时、STOP、超时、回合长度、种子；基座规模、GPU 与小时；bank 是否看到同场景其他 val_unseen 回合 | R2R-CE 低于 StreamVLN 的作者报告 56.9 与项目记录 56.28；跨回合库仅 +0.47 SR；但它是少数报告配对 CI 与 McNemar 的 VLN 论文，可作方法学先例。领队描述最接近的真实论文：轨迹渲染成图——FloorPlan-VLN（[arXiv 2603.17437](https://arxiv.org/abs/2603.17437)）、MapNav、STAMP（[Sensors 2026](https://www.mdpi.com/1424-8220/26/12/3698)）、GTA（[arXiv 2602.15400](https://arxiv.org/abs/2602.15400)）；物体场景图——SpatialNav（[arXiv 2601.06806](https://arxiv.org/abs/2601.06806)）、OVER-NAV、CGFM-Nav（[arXiv 2608.29114](https://arxiv.org/abs/2608.29114)）；另一同名 MemVLN（[arXiv 2607.23504](https://arxiv.org/abs/2607.23504)）是 Qwen3-VL 分辨率金字塔记忆 |
| 5. MapNav: A Novel Memory Representation via Annotated Semantic Maps | [arXiv 2502.13451](https://arxiv.org/abs/2502.13451) v1 2025-02-19 / v5 2026-05-09（[HTML v5](https://arxiv.org/html/2502.13451v5)）；**ACL 2025 Long Papers pp. 13032–13056 已确认**（[ACL Anthology](https://aclanthology.org/2025.acl-long.638)，Anthology 标题多 "VLM-based"） | **准确**（标注语义地图作记忆、聚合成全局网格），但未提它是重训模型、远低于 StreamVLN、且地图表示极其敏感 | RGB-D + 位姿 → 点云 → Mask2Former 掩码 → 俯视 C×W×H 张量（障碍、已探索、当前位置、历史位置 + 每类物体通道）→ 连通域面积超阈值处在质心写文本锚（"chair"）；ASM 替代历史帧作策略输入（可再加 2–4 历史帧） | LLaVA-OneVision 式 7B（SigLIP-so400m + Qwen2-7B-Instruct），投影层 + LLM 微调，视觉编码器冻结，1 epoch，≈1M 对；8×A100 ≈30 h（≈240 GPU-h）；R2R-CE 1,839 / RxR-CE 1,517 回合 | 否 | ASM + 当前帧 R2R-CE NE 5.92 / OSR 50.3 / SR 36.5 / SPL 34.3；+2 历史帧 39.7 / 37.2；无 ASM 27.1；**模拟器原生俯视图 26.4 < 无地图 27.3**；无文字语义图 29.1（文字值 +7.4 SR）；RGB-D 作策略输入 23.1 < RGB 27.1；0.25 s/步（NaVid 1.22）；地图内存 0.17 MB 常量；真机 50 条指令 SR 60–90% | 种子、STOP、超时、回合长度、地图分辨率、阈值 τ、GPU 内存 | 地图表示对模型高度敏感，与 G1"非训练分布的槽内容有害"同向；ASM 使 OSR 与 SR 同幅上升（差距 14.1 → 13.8 [derived]），改善的是"到达"而非"停止"；即便端到端训练也比 StreamVLN 低 ≈17 pp |
| 6. OVER-NAV: Elevating Iterative VLN with Open-Vocabulary Detection and StructurEd Representation | [arXiv 2403.17334](https://arxiv.org/abs/2403.17334) 2024-03-26（[HTML](https://arxiv.org/html/2403.17334v1)）；**CVPR 2024 pp. 16296–16306 已确认**（[CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_OVER-NAV_Elevating_Iterative_Vision-and-Language_Navigation_with_Open-Vocabulary_Detection_and_StructurEd_CVPR_2024_paper.html)） | **准确但省略关键前提**：IVLN 巡游协议（一个场景内最多 100 个有序回合、记忆跨回合保持、回合间有 oracle 阶段把智能体拖到下一起点），且导航器用 omnigraph 输入重训 | Omnigraph = 已访问视点节点 + GPT-3.5 从指令抽取的关键词 + OWL-ViT（ViT-L/14）开放词汇检测（框、标签、置信度、绝对朝向），重访刷新检测；连续环境中距所有记录视点 > 1 时新建视点，距某视点 < 0.25 时检测；关键词/距离/朝向嵌入融合进导航器 | HAMT（离散 IR2R）/ MAP-CMA（连续 IR2R-CE）；IR2R val-unseen 11 场景 2,349 回合 33 巡游；两张 RTX 3090（一张训练一张跑检测器） | 检测器与 LLM 仅推理，导航器重训；"无需额外标注或重训"指检测器泛化到未见场景 | IR2R val-unseen HAMT TL 9.4 / NE 4.7 / SR 56 / SPL 54 / t-nDTW 50 → OVER-NAV NE 4.1 / SR 60±1 / SPL 57 / t-nDTW 55±1；IR2R-CE MAP-CMA SR 35 / t-nDTW 47 → 35±1 / 50±2（"回合级增益在方差之内"）；开放词汇 vs 固定 12 类 t-nDTW 55 vs 52；距离 + 视角属性 +4.3 t-nDTW；oracle 记忆上界 56 | 延迟、API 成本、token 数、STOP、超时、回合长度（但报告了 ± 方差，罕见） | 跨回合协议已被本项目拒绝；可迁移的是 omnigraph 式簿记（指令名词的开放词汇检测 + 位置去重 + 访问状态）用于外部闸门而非策略输入；"检测器独占一张 GPU"的布局与本项目双卡一致 |
| 7. Towards Long-Horizon VLN: Platform, Benchmark and Method（LH-VLN / MGDM） | [arXiv 2412.09082](https://arxiv.org/abs/2412.09082) v3 2025-03-19（[HTML v3](https://arxiv.org/html/2412.09082v3)）；**CVPR 2025 pp. 12078–12088 已确认**（[CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Song_Towards_Long-Horizon_Vision-Language_Navigation_Platform_Benchmark_and_Method_CVPR_2025_paper.html)） | **半误述**："长期记忆"是从 LHPR-VLN 数据集检索观测–动作对（最近邻动作加权当前决策），不是智能体自身回合历史；"短期记忆"是熵引导的特征池化；CoT 是运行时调用 GPT-4 | 三视角 RGB（前、±60°）；短期记忆达 N 后在置信向量熵最低处做窗 2 平均池化并与新观测合并；长期记忆 top-k 余弦检索数据集样本、平均其动作加权当前决策；GPT-4 在每个子任务开始与导航中周期性调用 | Vicuna-7B v0 + 冻结 EVA-CLIP-02-Large；Habitat 3 / HM3D 216 场景；LHPR-VLN 3,260 任务（2–4 子任务，均 150.95 步，1 m / 60° FOV 成功判据） | 否（IL 与轨迹监督交替，Adam lr 3e-5） | **所有表格 SR = 0**；表 3 MGDM SR 0 / OSR 26.92 / SPL 0 / NE 1.70（NaviLLM 6.67 / 6.67）；表 2（3–4 子任务）ISR 4.69 / CSR 3.30 / CGT 5.83；w/o LT Mem ISR 2.20，w/o Adap Mem 0；作者承认 MGDM"难以有效判断目标是否达成" | 种子、停止准确率、步数上限、划分大小、GPU 小时、GPT-4 调用数与成本 | 多阶段基准把子任务终止变成主导失败却不度量它；对冻结 StreamVLN 无可迁移机制；可引用来定位本项目的超时 / 错停报告为新 |
| 8. ESceme: VLN with Episodic Scene Memory | [arXiv 2303.01032](https://arxiv.org/abs/2303.01032v1)（v1 2023-03；[HTML v3](https://arxiv.org/html/2303.01032v3)）；**IJCV vol. 133(1) pp. 254–274（2025 年刊，2024-07-26 在线，DOI 10.1007/s11263-024-02159-8）已确认**（[Springer](https://link.springer.com/article/10.1007/s11263-024-02159-8)）；**无 CVPR 2023 记录** | **部分准确**（"回忆早先访问以补全未见视角"），但省略了它是评估期跨回合、按场景 scan ID 索引的记忆 | 每场景一张已访问视点图（节点特征 = 邻域视图特征最大池化，边连接相继访问节点）；候选视图若是旧节点则查表并与当前特征拼接过 MLP（"candidate enhancing"），否则零向量；推理时更新无需反传；作者承认 scan ID"不可避免地让智能体知道此处曾来过" | HAMT 式编码器，IL + RL 重训；离散 R2R / R4R / CVDN；单张 V100，100K 迭代，batch 8 | 否；VLN-CE 未评估（称可借 CWP 扩展） | R2R val_unseen HAMT SR 66 / SPL 61 → ESceme 68 / 64 → ESceme* 68 / 64；多次运行 SPL 60.9±0.7 → 63.2±0.5 → 64.0±0.4；**按回合重置记忆（表 11）val_unseen SR 55 / SPL 51，低于无记忆 HAMT 的 65.7 / 60.9** [derived]；每步 +1.4 ms（+4.8%）；R4R SR 44.6 → 45.6；回合顺序 5 种子 SPL 63.7±0.3 | STOP 准确率；训练期是否跨回合累积记忆；每场景回合数 | 本项目拒绝的"val_unseen 跨回合累积"的典型；表 11 是文献中与 G1 `none`（−43.72 pp，项目记录）最接近的类比——用记忆训练的模型把空记忆当作分布外；它从未尝试 memory dropout |
| 9. Continual VLN（CVLN，ESR / PerpR） | [arXiv 2403.15049](https://arxiv.org/abs/2403.15049) v1 2024-03 / v3（[HTML v3](https://arxiv.org/html/2403.15049v3)）；**BMVC 2025 paper 84 已确认**（[BMVC 2025](https://bmvc2025.bmva.org/proceedings/84)） | **准确**，但 ESR / PerpR 都是训练期回放选择，不是推理时记忆 | PerpR：动作困惑度 AP = exp(−(1/N)Σ log P(a_i\|v_i,I))（智能体自身预测概率），每学完一个域把高 AP 回合加入固定大小记忆、剔除低 AP；ESR：存各步动作 logits，后续域下以 L_ESR 回归（L = L_Dsc + 0.2 L_M + 0.2 L_ESR） | VLN-BERT（I-CVLN：R2R + RxR 英文 20 域，15,700 训练 / 1,563 验证）、随机初始化 HAMT（D-CVLN：CVDN 11 域）；离散 | 否 | 3 条课程均值±std（I-CVLN SPL / SR）：Vanilla 23.1±0.8 / 25.6±0.6；RandR 24.9±0.6 / 28.0±0.7；PerpR 26.1±1.6 / 28.9±1.8；ESR 28.2±0.4 / 31.9±0.9；Joint 上界 40.1±0.2 / 42.6±0.1；反向 PerpR（选低 AP）24.6 / 27.1 | 训练算力、遗忘/后向迁移指标、VLN-CE、显著性 | 策略自身动作困惑度被接受为"难度/重要性"分数——对冻结 StreamVLN 可从 logits 免费获得，用作触发器或 P2 评分；但没有论文验证它与 STOP 正确性的关系。后继：VLNCL（[arXiv 2409.02561](https://arxiv.org/abs/2409.02561) [abstract only]）、M³E（[ICLR 2026](https://iclr.cc/virtual/2026/poster/10007347)）、TuKA（[arXiv 2603.14276](https://arxiv.org/abs/2603.14276) [abstract only]） |
| 10. Do Visual Imaginations Improve VLN Agents? | [arXiv 2503.16394](https://arxiv.org/abs/2503.16394) 2025-03-20（[HTML](https://arxiv.org/html/2503.16394v1)）；**CVPR 2025 pp. 3846–3855 已确认**（[CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Perincherry_Do_Visual_Imaginations_Improve_Vision-and-Language_Navigation_Agents_CVPR_2025_paper.html)） | 前半**准确**（按指令用扩散模型离线生成地标图），后半**误述**：没有显式"当前视图与想象图匹配"，想象嵌入只是拼进文本 token 经交叉注意力"pivot" | FG-R2R 子指令 → spaCy 名词短语（黑名单去掉计数/方向词）→ SDXL 1024² 离线生成（均 2.96 张/指令，H100 ≈3.2 s/张，共 41,558 / 3,055 / 6,857 / 12,412 张）→ ViT-B/16 + 3 层 MLP + 类型嵌入 → 拼接到 HAMT 语言分支 / DUET 粗细编码器；辅助余弦损失 λ = 0.5 | HAMT、DUET；离散 R2R / REVERIE；每智能体三阶段 100k 迭代 ≈1.5 天 V100 | 否 | HAMT val_unseen SR 66.24 / SPL 61.51 → 67.26 / 62.02（**+1.02 / +0.51**）；DUET 71.52 / 60.41 → 72.12 / 60.48；DUET test 69 / 59 → 71 / 60；REVERIE DUET 46.98 → 48.28；测试期消融：遮蔽想象 66.92、随机错误想象 66.24（= 基线）、正确 67.26；仅目标图 66.79；文本子指令替代 66.67；LangSAM 检出 ≥1 名词短语 98.4–99.0% | 种子、STOP、OSR、nDTW、VLN-CE、推理延迟、生成–真实分布差 | "想象作记忆"证据薄弱（≈1 pp，无种子）；重训模型学会忽略无用图（错图 = 基线），增益不来自匹配；对冻结 StreamVLN，G1 已证明他路真实帧 −11.85 pp、重复帧 −16.75 pp（项目记录），生成帧入槽预期有害；离线生成 val_unseen 全部 ≈5.5k 张在 4090 上 ≈5–8 GPU-h（推算），只值得用于外部验证器 |

### 2.1 逐篇说明：误述之处与真实内容对本项目的意义

**DecoVLN 的"纠错"是训练期纠正微调，不是推理模块。** 论文自称 "corrective fine-tuning strategy"（第 3.3 节）、"state–action pair-level corrective finetuning"（摘要）与 "Error-Correction Fine-tuning"（第 4.5 节）；流程是 SFT 策略在 Habitat 中自行滚动，每步计算到专家轨迹任一状态的最小测地距离 DM，0 < DM ≤ τ = 3 时由 ShortestPathFollower 标注纠正动作并存入纠正数据集，DM > τ 则中止回合，最终在 ≈180K 纠正样本上再微调；推理时策略完全不变（[arXiv 2603.13133v3](https://arxiv.org/html/2603.13133v3)）。表 2 显示纠正微调贡献 +5.4 SR（50.9 → 56.3），大于 AMR 记忆模块的 +3.6（47.3 → 50.9），表 5 显示它比普通 DAgger 240K（56.0）略好。与本项目的关系有三层：第一，"记忆再选择"的收益只在用它训练的模型上出现，与 G1 的 oracle 反事实（−0.92 pp，CI 含 0，项目记录）一致，进一步支持 G2 no-go；第二，真正的推理时审计器在别处（Navigation Heads、SC²-WM、AdaNav、GroundControl、R3，见第 3 节线 1）；第三，DecoVLN 引用 StreamVLN 的 R2R-CE SR 在表 1 为 52.8、表 7 为 55.7，而项目测得 56.28、作者报告 56.4（Table I）/ 56.9（正文），跨论文 ±3 pp 的比较没有意义。

**MemoryVLN（arXiv 2610.18478）不是领队描述的那篇论文。** 真实论文是北理工/中关村学院/北大 2026-10-13 的预印本，venue 未确认；全文在本轮五次尝试中均被 arXiv 限流，机制与数字只能取自 alphaXiv 摘要 [secondary]。它是重训的 LVLM：2D 语义 token 加冻结 VGGT 分支的 3D 几何 token 再加 6 维位姿，分层记忆库（FIFO 短期池、合并相似槽的长期池、带置信门控写回的跨回合 context bank），Top-K 检索融合；没有物体场景图，也没有俯视轨迹图。其 R2R-CE SR 54.76 / SPL 50.26 低于 StreamVLN，R2R 增益"为正但不显著"，RxR-CE 相对 JanusVLN 的 +6 pp 才显著；context bank（本项目已拒绝的跨回合累积）在自身消融里只值 +0.47 SR。对本项目有用的只有两点：它报告配对 bootstrap CI 与 McNemar 检验，是 VLN 文献中罕见的、与本项目 G1 后统计规则相同的做法；而领队想要的"场景图 + 俯视轨迹图"组合在文献中没有单篇实现，每一半各有真实论文（FloorPlan-VLN、MapNav、STAMP、GTA；SpatialNav、OVER-NAV、CGFM-Nav），且全部要么重训、要么只在前沿闭源模型上零样本。

**ESceme 是 IJCV 2025，且其重置变体是 G1 `none` 的最佳文献类比。** CVF 开放获取上没有 ESceme 的 CVPR 2023 记录，arXiv v1 为 2023 年 3 月，Springer 记录为 IJCV 第 133 卷第 1 期（2025 年 1 月刊，2024-07-26 在线）。它的"情景场景记忆"在评估期跨回合保持，用场景 scan ID 索引，作者自己承认这给了智能体"此处曾来过"的信号；表 11 把记忆改为每回合重新初始化后，val_unseen SR 55 / SPL 51，不仅比全记忆的 68 / 64 低 13 pp，还比不带记忆的 HAMT 基线 65.7 / 60.9 低约 11 pp [derived]（[arXiv 2303.01032v3](https://arxiv.org/pdf/2303.01032v3)）。这与 G1 `none`（SR 12.56，超时 74.8%，项目记录）在性质上相同：带记忆训练的模型把空记忆当作分布外输入。ESceme 没有报告重置后是跑过头还是错停，也没有尝试 memory dropout，这两点都是本项目可以补上的。

**Visual Imaginations 重训 HAMT/DUET，只得 +1.02 SR。** SDXL 想象图离线生成后经 ViT-B/16 + MLP 拼入文本 token，HAMT 与 DUET 都在三阶段 100k 迭代上重训；val_unseen HAMT 66.24 → 67.26 SR，DUET 71.52 → 72.12，无种子（[arXiv 2503.16394](https://arxiv.org/html/2503.16394v1)）。决定性的是测试期消融：随机换成错误想象图时 SR 回到 66.24，恰好等于基线——重训模型学会了忽略无用图，增益并非来自"当前视图匹配想象图"（论文根本没有做匹配）。对冻结 StreamVLN 而言，把生成帧放进标注为"历史观测"的槽位是语义上的谎言（"我已经看过这个"），G1 已经测出他路真实帧 −11.85 pp、8 张相同帧 −16.75 pp 且入圈后错停 136 → 416（项目记录），没有任何文献理由预期生成帧会更好。

**VISTA 与 ViLoMem 的教训是反向的。** VISTA 的核心增益（累积消融 70.05 → 94.10 RHAE）只在"模型自己决定何时回看"时出现，论文既不报告回看频率也不报告单次成本（[arXiv 2610.02200v1](https://arxiv.org/html/2610.02200v1)）；它和本项目 G4（按未完成指令子句检索旧视图）同构，但对"策略不会提问时如何触发"没有任何证据。ViLoMem 把"何时写记忆"交给与真值比较的验证器，把"如何注入"交给提示词文本，两者都是本项目已拒绝的通道；它最有价值的内容是负结果——66 个 MMMU 回退中 44 个来自空检索、强基座被记忆拖低、Dynamic Cheatsheet 普遍低于无记忆基线（[arXiv 2511.21678v2](https://arxiv.org/html/2511.21678v2)）——即失败点在触发而非内容，这正是本项目把"触发器精度/召回率对照 804 个失败类别"列为预注册项的理由。

**LH-VLN 与 CVLN 的可迁移物只有一个信号。** MGDM 的"长期记忆"从训练数据集检索最近邻观测并平均其动作，所有表格 SR 为 0，作者承认模型"难以判断目标是否达成"（OSR 26.92 vs SR 0，[arXiv 2412.09082v3](https://arxiv.org/pdf/2412.09082v3)）——这是"到了但没停对"的极端形式，却没有停止准确率指标。CVLN 的 PerpR 把智能体自身动作困惑度当作回合重要性分数（[arXiv 2403.15049v3](https://arxiv.org/html/2403.15049v3)），这个量对冻结 StreamVLN 可从 logits 免费得到，是第 6 节候选 (3)/(4) 的触发信号来源之一，但文献从未把它与 STOP 正确性对照。

**MapNav 与 OVER-NAV 都真实存在，但各自的消融/协议削弱了领队的用法。** MapNav 的表 4 显示同一个训练好的模型用模拟器原生俯视图时 SR 26.4，低于无地图的 27.3，而自家 ASM 36.5、去掉文字标注 29.1（[arXiv 2502.13451v5](https://arxiv.org/html/2502.13451v5)）：地图是表示专属的，一个从未见过地图的冻结 StreamVLN 收到地图图像时应预期像 `foreign`/`current` 那样掉分。OVER-NAV 的全部增益建立在 IVLN 巡游协议（跨回合记忆 + oracle 阶段）之上，IR2R-CE 的回合级 SR 没有超出方差（35 → 35±1，[arXiv 2403.17334v1](https://arxiv.org/html/2403.17334v1)），单回合 val_unseen 里图谱只包含当前回合所见，冻结 StreamVLN 也没有接收关键词嵌入的输入通道；能迁移的只有簿记结构本身，用于外部闸门。


## 3. 引文追踪：记忆优化的六条线各自做了什么

每条线按三个问题组织：已确立的事实（带数字）；关于冻结的、训练好的视频 LLM 导航器的直接证据；负结果与警告。线 1–5 对应 notes/01 至 notes/05，线 6 对应 notes/06。

### 3.1 线 1：智能体式外部记忆与解耦纠错

**已确立的事实。** 2025–2026 年"包装一个冻结的训练好的导航策略"的工作极少，没有一篇在冻结视频 LLM 导航器上给出全量 val_unseen 的 SR 增量。Navigation Heads（[arXiv 2603.13782](https://arxiv.org/html/2603.13782v1)，venue 未确认）保持 NaVILA 冻结并在全部 1,839 回合上评估，但只报告偏航检测：回合检测率 41.9%、误报回合率 9.6%，步级精度 ≈91–93%、召回 ≈65–69%（val-seen / val-unseen 两份记录略有出入），每步 +19.8 ms，没有恢复后的 SR；它用的是三个注意力头（[21,12]、[16,1]、[14,1]）上指令到帧注意力熵相对滚动均值的比值。ATENA（[NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119128)，[arXiv 2506.06630](https://arxiv.org/html/2506.06630v1)）在 R2R-CE 上只给 ETPNav 57 → 58、BEVBert 59 → 60 的 +1 SR，而且在每回合后更新策略参数，不是冻结。SC²-WM（[ICML 2026](https://proceedings.mlr.press/v306/yao26u.html)，[arXiv 2608.07548](https://arxiv.org/pdf/2608.07548v1)）测试时只更新世界模型，但策略与世界模型联合训练：VLN-3DFF 43.8 → 50.9、ETPNav 57 → 59、HNR 61 → 66，触发式自适应 50.90 vs 固定间隔 T = 2 的 50.30。DART-VLN（[arXiv 2607.01043](https://arxiv.org/html/2607.01043v4)，venue 未确认）是真正训练无关的冻结 GridMM 包装，但只在离散 R2R / REVERIE：R2R val-unseen SR 74 → 76、SPL 64 → 66、TL 13.27 → 12.41，回溯率 2.30% → 2.01%，停止头不动。R3（[arXiv 2511.14131](https://arxiv.org/html/2511.14131v1)）让 GPT-4o 在环路（重访 > 4 或轨迹 > 20）时接管，REVERIE SR 51.37 → 53.76；其"ending"判据（Runner 发 STOP 时由 GPT-4o 核对是否到达）去掉后 SR 仅 53.76 → 53.54，RGSPL 29.86 → 25.85，即 STOP 审计改善了定位而非成功率。AdaNav（[arXiv 2509.24387](https://arxiv.org/html/2509.24387v1)）用动作熵触发推理，NaVILA 54.0 → 60.19、NaVid 37.0 → 47.7，熵触发 47.7 vs 随机 42.53 vs 固定每 5 步 40.12，但它用 RL 联合训练了策略。NavProbe（[arXiv 2609.27526](https://arxiv.org/html/2609.27526v2)）由 GPT-5.5 做全部推理，在 100 回合分层子集上 SR 71.7，检索在 46.71% 的决策中被调用，去掉检索与整合降到 57.3。操作领域的冻结策略 + 验证器模板（EVE [arXiv 2512.21430](https://arxiv.org/html/2512.21430v1)：+0.99 至 +2.18，单次验证 9.4–23.1 s；VLA-Corrector [arXiv 2607.01804](https://arxiv.org/abs/2607.01804) [abstract only]）同样是 +1 到 +2 的量级。文本准则记忆在 LLM 规划器基准上增益很大（BrainMem [arXiv 2604.16331](https://arxiv.org/html/2604.16331v1)：GPT-4o EB-Navigation 57.7 → 71.0；MetaNav [arXiv 2604.02318](https://arxiv.org/html/2604.02318v1)：GOAT-Bench 71.4，去掉反思 66.3，每回合 1.9 次反思、VLM 调用 5.40 s），但全部注入 GPT-4o 级规划器的提示词，没有一例把准则交给冻结的专用策略。

**关于冻结视频 LLM 导航器的直接证据。** 只有两篇：Navigation Heads（检测，无 SR）与 ReInsVLN（文本提醒，有 SR、无 STOP 统计）。审计信号方面，五个家族在用：动作分布熵（AdaNav、VerNav [arXiv 2609.00920](https://arxiv.org/abs/2609.00920) [abstract only]、ATENA 的 δ = 0.1 阈值、SC²-WM 的低熵门）、冻结 VLA 内部注意力统计（Navigation Heads）、轨迹几何（R3 重访计数、DART-VLN 回溯惩罚、GroundControl 的距离动力学与振荡率、MetaNav 的探索增益停滞）、预测与观测潜变化之差（SC²-WM、VLA-Corrector、EVE 的 MMD）、STOP 时的 VLM 判断（R3）。GroundControl（[arXiv 2606.20479](https://arxiv.org/pdf/2606.20479)）的离线排序结果是对"犹豫 = 熵"的直接警告：成功预测的 E-AURC 轨迹统计 0.00 vs 熵 0.19 vs 自一致 0.18，AURC 0.20 vs 熵 0.38，不过它没有研究任何恢复策略，且距离到目标 d_t 是否特权未说明。

**负结果与警告。** Reflexion 式自我诊断在 16 个"冻结"ALFWorld 环境中 0/121 条反思提到正确目标物（Honest Lying，[arXiv 2605.29463](https://arxiv.org/abs/2605.29463)，ICML 2026 workshop [abstract only]），改为程序化提取轨迹级失败信号后正确率 86%；信任过期空间记忆的智能体"死亡率比无记忆高两倍以上"（When Memory Lies，[arXiv 2608.04574](https://arxiv.org/abs/2608.04574) [abstract only]）；RPMS 称情景记忆"不与当前状态对齐时在某些任务上有害"（[arXiv 2603.17831](https://arxiv.org/abs/2603.17831) [abstract only]）；GUI 智能体中把完整历史截图塞进上下文会增加动作级失败，动作锚定的局部裁剪反而好 33.3%（[arXiv 2606.14106](https://arxiv.org/abs/2606.14106) [abstract only]）。对动作闸门最关键的警告来自 Navigation Heads：物理回滚"若不重新同步 VLA 的内部上下文，会触发重复性认知错误"——本项目每 32 动作的会话重置是一个文献尚未利用的天然重同步点。固定调度的推理（AdaNav 固定每 5 步 40.12 < 触发式 47.7；SC²-WM 固定 50.30 < 触发 50.90；CheckVLA 周期性重规划 27.6% < 验证触发 36.1%）一致劣于触发式，这支持本项目"只在 STOP 或犹豫时介入"的设计。

### 3.2 线 2：空间 / 拓扑 / 地图记忆

**已确立的事实。** 两个簇。簇 A 是冻结的通用 MLLM 加显式地图/图谱，训练无关但多在子集与闭源模型上：MapGPT（[ACL 2024](https://aclanthology.org/2024.acl-long.529.pdf)）的地图是文本（节点 ID 与连通性，坐标因 GPT 用不好而被删），GPT-4V 在 R2R val-unseen 43.7 SR，72 场景消融里坐标地图 41.2 低于无地图 42.6；GTA（[arXiv 2602.15400](https://arxiv.org/html/2602.15400v1)，venue 未确认）给冻结 GPT-5.1 一张带坐标格的 TSDF 俯视图、四个方向的 RGB-D 视图、带访问计数的拓扑图与"CRITICAL: Potential Loop Detected"文字告警，在全量 1,839 回合 R2R-CE 上 NE 4.95 / OSR 56.2 / SR 48.8 / SPL 41.8，蓝图消融 OSR 48.3 → 56.7、SR 45.0 → 47.2，换成 Qwen3-VL-235B 只有 37.2 SR（GPT-5.1 47.2）；SpatialNav（[arXiv 2601.06806](https://arxiv.org/html/2601.06806v1)）用预先探索的 MP3D 点云建层级场景图喂 GPT-5.1，100 回合随机子集 SR 64.0，但"Qwen3-VL-Plus 加了地图反而略降"，并明确写道"把 SSG 集成进有监督智能体尚未探索，因为它们没有用俯视图输入训练"；TopoGraph + VisitInfo 提示（[arXiv 2509.20499](https://www.alphaxiv.org/abs/2509.20499) [secondary]）让 GPT-5-mini 在全量 R2R-CE 上 SR 41，300 回合消融去掉 VisitInfo 46 → 40、去掉 TopoGraph 46 → 37；GC-VLN（[CoRL 2025](https://proceedings.mlr.press/v305/yin25a.html)，[arXiv 2509.10454](https://arxiv.org/html/2509.10454v1)）全量 SR 33.6；LG-VLN（[arXiv 2609.15098](https://www.alphaxiv.org/abs/2609.15098) [secondary]）550 回合子集 SR 21.3。簇 B 是用地图/图谱输入重训的导航器：MapNav（ACL 2025，39.7 SR）、BSG（[arXiv 2308.04758](https://www.alphaxiv.org/abs/2308.04758) [secondary]）、BEVBert [recalled]、ETP-R1（[arXiv 2512.20940](https://www.alphaxiv.org/abs/2512.20940) [secondary]）、DGNav / TagaVLM / HSAN [abstract only]、两篇 3D 高斯地图（[arXiv 2605.26500](https://www.alphaxiv.org/abs/2605.26500)、[arXiv 2605.26503](https://www.alphaxiv.org/abs/2605.26503) [secondary]，离散 R2R ≈+2 SR）、FloorPlan-VLN（[arXiv 2603.17437](https://www.alphaxiv.org/abs/2603.17437) [secondary]：微调 Qwen2.5-VL 读"逐帧 + 动态平面图"双视图后 SR 20.9%，零样本 SOTA 多模态模型 < 5%）、MemoryVLN。跨簇规律：地图主要提高 OSR / 路径保真而非停止决策——MapNav OSR +9.1 / SR +9.4（差距 14.1 → 13.8 [derived]）、MapGPT GPT-4 OSR +10.2 / SR +4.6、GTA OSR +8.4 / SR +2.2、OVER-NAV t-nDTW +3 / SR +0。序数指令方面，NavNuances（[arXiv 2409.17313](https://arxiv.org/html/2409.17313v1)）的"数值理解"类别所有模型 ≤ 39.13（NavGPT4v）vs 人类 89.13，带拓扑/度量地图的 DUET 26.92、BEVBERT 24.35、ScaleVLN 26.92 并不比无地图模型好；OrdinalBench（[arXiv 2603.07786](https://www.emergentmind.com/papers/2603.07786) [secondary]）显示 Qwen2.5-VL-7B 的序数识别从步长 1 的 42.62% 跌到步长 2 的 11.80%；唯一的视频 LLM 序数结果是 ReInsVLN 真机"第五盆植物"5/8 vs StreamVLN 1/4（[arXiv 2610.26545](https://arxiv.org/html/2610.26545)）。建图成本：MapNav 全链路 0.25 s/步（含 Mask2Former 与 7B VLM）、高斯地图 0.07 s/步 [secondary]、YOLO-World-L 在 V100 上 52 FPS（[CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.html)）、Grounding DINO 在 A100 上 ≈100–200 ms/图 [secondary，供应商博客]。

**关于冻结视频 LLM 导航器的直接证据。** 没有找到任何来源把渲染的地图、轨迹草图或标注帧在推理时放进 NaVid / StreamVLN / NaVILA / Uni-NaVid / JanusVLN / InternVLA-N1 的历史或记忆槽而不重训。每篇"地图图像 → 视频 LLM"的论文都微调模型（MapNav、FloorPlan-VLN、MemoryVLN），每篇"冻结模型 + 地图"的论文用的都是通用 MLLM；SpatialNav 与 GTA 都明确不对有监督导航器做声明。线 2 里唯一的冻结 StreamVLN 干预仍是 ReInsVLN（文本 + token 剪枝，无地图、无图像注入）。

**负结果与警告。** 地图表示是模型专属的，三个独立结果同向：坐标地图让 GPT-4V 变差（41.2 vs 42.6）、模拟器俯视图让 MapNav 变差（26.4 vs 27.3）、顶视图让 Qwen3-VL-Plus 变差（SpatialNav）；MapNav 的文字标注值 +7.4 SR，说明地图的可读性在于标注而非几何。跨回合图谱永远是单独协议：IVLN 的 TourHAMT 从 50% 跌到 28% t-nDTW、迭代建图优于每回合重置、给全场景 oracle 地图的智能体并不优于巡游中自建地图（[IVLN 摘要页](https://www.alphaxiv.org/abs/2210.03087) [secondary]）；MemoryVLN 的 context bank 只值 +0.47 SR [secondary]。没有任何地图增强的 VLN-CE 智能体报告重访/环路率、超时率或 STOP 准确率（GTA、SpatialNav、TopoGraph、GC-VLN、MapNav 全部"未报告"），本项目已经计数的 146 个 leave-and-return 失败 vs 94 个成功（项目记录）是文献里没有的度量。

### 3.3 线 3：长程、情景、持续、想象与进度跟踪

**已确立的事实。** 2025 年起，VLN-CE 的进度跟踪从标量进度监视器转向第二个 VLM 产生的文本进度状态：Progress-Think（[CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Progress-Think_Semantic_Progress_Reasoning_for_Vision-and-Language_Navigation_CVPR_2026_paper.html)，[arXiv 2511.17097](https://arxiv.org/html/2511.17097v1)）用 NVILA-2B 预测"已完成的指令前缀"并以软分布训练，R2R-CE NE 4.68 / OSR 63.6 / SR 60.1 / SPL 53.6，OSR–SR 差 3.5 [derived]，表 3 另一设置里文本片段 43.8 vs 数值进度回归 33.4，三阶段在 8×H20 上 ≈8 + 60 + 60 h；Route2Step（[arXiv 2608.03143](https://arxiv.org/html/2608.03143v1)，venue 未确认）用两个独立训练的 Qwen2.5-VL-3B，把"当前子指令 + Normal/Recovering 状态"串成文本，R2R-CE 55.3 / 48.2，"Recovering"在 1,839 回合中的 791 个里至少出现一次、在该子集上 +4.68 pp（121 失败→成功，84 成功→失败）；VLN-AIEP（[arXiv 2610.13104](https://arxiv.org/html/2610.13104)）把进度做成嵌入级调制，R2R-CE SR 60 / SPL 50、离散 R2R 77；零样本流水线 EmergeNav（[arXiv 2603.16947](https://arxiv.org/html/2603.16947)）在 100 回合上 Qwen3-VL-8B SR 30.0、去掉记忆 17.0 且步数 145.9 → 219.8，SparseNav（[arXiv 2609.26408](https://arxiv.org/abs/2609.26408) [abstract only]）R2R-CE 42.8，SkillNav（[arXiv 2508.07642](https://arxiv.org/abs/2508.07642)）只在离散 R2R。NavGPT-3（[arXiv 2610.10787](https://alphaxiv.org/abs/2610.10787v1) [secondary]）把"任务是否完成"交给规划器而非 VLA（"VLA 停止滚动不等于规划器结束回合"），全量 R2R-CE SR 81.51 vs 单独 VLA 74.51，真机优先级监控把漏停从 7/30 降到 2/30。情景/持续记忆的所有跨回合方法（ESceme、CVLN、M³E、Memoir [arXiv 2510.08553](https://arxiv.org/html/2510.08553)、VLNCL、TuKA）都在自己的协议下评估；回合内"情景"记忆的 2026 代表 MemVLN（[arXiv 2607.23504](https://arxiv.org/html/2607.23504)）是 Qwen3-VL-4B/8B 上按时间远近用 512/256/128 px 的分辨率金字塔，8B 版 R2R-CE 58.4 SR，升序（近帧最清晰）53.8 vs 降序 43.8，8 GPU ≈27 h，无重访分析。想象簇里每一个消费生成内容的 VLN 方法都重训导航器：Visual Imaginations（+1.02）、VISTA 生成式（[arXiv 2505.07868](https://arxiv.org/html/2505.07868v2)：SD1.5-LoRA 256² 想象图 + LoRA 训练的 LLaMA2-7B 策略，离散 R2R 77.8 SR）、SALI（[arXiv 2412.01857](https://arxiv.org/html/2412.01857v2)：仅现实 70 / 仅想象 58 / 两者 82 SR）、Memoir、MonoDream [abstract only]、LCVN [abstract only]；冻结策略用法只在 VLN 之外（Navigation World Models 为外部策略采样的轨迹打分，[arXiv 2412.03572](https://arxiv.org/abs/2412.03572) [abstract only]；ImagineNav 让未训练的 VLM 在想象视图中选择，真实视图 64 vs 生成视图 56 SR，[arXiv 2410.09874](https://arxiv.org/html/2410.09874v1)）。生成成本：SDXL 1024² 在 H100 ≈3.2 s/张，RTX 4090 ≈3–5 s/张 [secondary]。

**关于冻结视频 LLM 导航器的直接证据。** 只有一条：Route2Step 表 5 把 M_IA 输出的"Current Sub-instruction: …"追加到冻结导航器的文本输入，NaVid 42.5 → 47.4、Uni-NaVid 52.1 → 54.6、NaVILA 54.3 → 55.4、StreamVLN 56.8 / 50.5 → 57.4 / 52.3（SR / SPL），无 NE/OSR/超时/停止行为，单次运行无 CI（[arXiv 2608.03143](https://arxiv.org/html/2608.03143v1)）。这是文本注入，被本项目规则禁止；但它表明一个外部 3B VLM 说出当前子指令就能让最强的冻结视频 LLM 略有改善，且 StreamVLN 的增益是四个导航器中最小的。

**负结果与警告。** 没有任何 2024–2026 年 VLN-CE 论文报告停止准确率、过早停止率或超时率，证据全是间接的（OSR−SR 差、DART-VLN 的"STOP 前步数"、NavGPT-3 的真机漏停计数）。"想象作记忆"的证据薄弱且方向不利：仅想象远差于仅现实（SALI 58 vs 70）、生成视图差于真实视图（ImagineNav −8）、错误想象等于基线（Visual Imaginations）；没有任何论文把生成帧混入冻结导航器的真实历史并测量，没有任何论文量化生成帧与真实 MP3D 帧的分布差——这是一个空白而非负结果，但 G1 的 `foreign` / `current` 让预期为害。跨回合记忆永远是单独协议（IVLN 巡游、GSA-VLN、CVLN 域序列、ESceme 的 scan ID、Memoir 的 IR2R/GSA-R2R），任何用它的结果都要与 ESceme/Memoir 类基线比较，而不是与 65–66 SR 的 SOTA 表。

### 3.4 线 4：冻结策略上的训练无关推理时干预

**已确立的事实。** 触发器方面，冻结导航策略上验证过的信号只有：冻结特征上的学习头（To Ask or Not to Ask，[WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Abraham_To_Ask_or_Not_to_Ask_Detecting_Absence_of_Information_WACV_2025_paper.html)：冻结 DUET 上的指令含糊分类器精度 63.07 / 召回 17.51；Navigation Heads 的注意力熵头）与冻结 DUET/HAMT 上的共形预测集大小（ENCP，[arXiv 2609.17499](https://arxiv.org/pdf/2609.17499)：|C| > 15 时求助，SR 71.2 → 76.9，求助率 6.4%，但助手是 oracle）；动作 token 熵作触发只存在于重训设置（AdaNav）。操作侧的运行时监控给出了报告模板：CheckVLA（[arXiv 2607.26789](https://arxiv.org/pdf/2607.26789)）在 5% 回合级误报目标下及时召回 77.9%，对本会成功回合的不必要首次介入 4.8%，对干净延续的伤害 2.1%，监控 p95 延迟 16.4 ms；VLA-Corrector（[arXiv 2609.06508](https://pith.science/paper/2609.06508) [secondary]）用 4 帧确认 + 10 步冷却，触发精度 79.2%，LIBERO 70.7 → 82.6；StopLoss（[arXiv 2610.25525](https://arxiv.org/html/2610.25525)）用"成功保留率 vs 失败捕获率"报告外部中止监控。测试时扩展方面，best-of-N 加验证器在冻结操作 VLA 上 +5–14 pp（DiVeR [arXiv 2610.04933](https://arxiv.org/html/2610.04933v1)：N = 32 +5.8、RoboCasa N = 16 +5.9 / +11.6；E-TTS [arXiv 2606.27268](https://arxiv.org/html/2606.27268v1)：零样本 Qwen2.5-VL-7B 作验证器，13.43 s/步），MG-Select（[arXiv 2510.05681](https://arxiv.org/html/2510.05681v2)）用"屏蔽条件输入后的参考分布与完整输入预测之间的 KL"选动作块，RoboCasa 5.3% → 14.2%，并指出"基于似然的选择对微调 VLA 一般无效，因为分布过度集中"；导航侧没有任何在冻结 VLN-CE 策略上采样多条滚动的 R2R-CE 结果，只有零样本智能体的努力度扩展（[arXiv 2607.26148](https://arxiv.org/html/2607.26148v3)：rand100 子集上 fable-5 默认 68.3±1.5 → 最大努力 78 SR，每回合中位 206 s）。STOP 闸门方面，C2Nav（[arXiv 2609.15142](https://arxiv.org/html/2609.15142)）在 100 回合协议上终端"绝对单视图到达判断"SR 21.0 低于比较式 31.0，"回看分歧导致弃权而非强制停止"，被拒的候选停点保留 Walk-Back 标记；HarnessVLN（[arXiv 2609.15195](https://arxiv.org/html/2609.15195)）的停止必须同时满足语义、几何与进度三个标志，100 回合累积消融 +停止验证 60.0 → 64.0 SR，但 HM3D-OVON 上 SPL 34.2 → 33.0，全量 R2R val-unseen 用 GPT-5.5 达 60.8；NavHarness（[arXiv 2609.34276](https://www.alphaxiv.org/abs/2609.34276) [secondary]）停止前由独立裁判核对、矛盾时送回一次；AgenticNav（[arXiv 2606.10577](https://arxiv.org/html/2606.10577v1)）无停止验证，100 回合 SR 55。STOP 概率信号的类比在 VLN 之外：VideoLLM-online（[CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_VideoLLM-online_Online_Video_Large_Language_Model_for_Streaming_Video_CVPR_2024_paper.pdf)）对 P[EOS] 设 θ = 0.5 阈值"远好于无阈值"；CoDE-Stop（[arXiv 2604.04930](https://arxiv.org/html/2604.04930v1)）用置信度轨迹而非瞬时值，因为"原始置信度受噪声与模型相关校准影响"；"Stable Answers, Unfinished Reasoning"（[arXiv 2609.09989](https://arxiv.org/html/2609.09989v1)）证明自一致是持续性而非终止性信号，首次共识正确率 50.5% vs 完整运行 90.7%。格式/阶段线索方面见第 4 节。槽内容操纵方面，冻结 VLN-CE 导航器上唯一有数字的训练无关操作都是 token 级：StreamVLN 自己的体素剪枝（[arXiv 2507.05240](https://arxiv.org/html/2507.05240v2)：Prune-Mem 记忆 token −28%，R2R SR 56.4 → 57.4、SPL 50.2 → 51.1；Prune-All 56.0 / 48.5）与 ReInsVLN 的压缩（+0.98；早层 KV 剪枝 −0.71）。

**关于冻结视频 LLM 导航器的直接证据。** ReInsVLN 是唯一一篇：冻结 StreamVLN（流式）与 InternVLA-N1 System 2（非流式），全量 1,839 回合，提醒文本"仅插入"现有决策调用、不增加模型调用、不取回被丢弃的帧；它的 8 张记忆帧从未被提及为被更改。其自建诊断 ReInsBench（406 回合 812 个实例，检查点 = 与参考动作首次分歧处，重放前缀恢复模拟器状态）里，"回顾 + 复述"相对中性提示净 +2.34 pp、CI [−0.99, 5.68]；三方子集（198 实例）B 40 / N 53 / R0 64 次成功；作者指出归因需要"内容匹配与历史可用性对照"（[arXiv 2610.26545](https://arxiv.org/html/2610.26545)）。效率上 StreamVLN 视觉 token −11.88%、预填充 −5.14%、KV −10.27%（A100 40 GB，99 次匹配调用）。它没有说明用的是哪个检查点、块大小与记忆帧设置，基线 55.79 与项目 56.28、作者 56.4 的差异无法归因。

**负结果与警告。** 熵不是可靠的失败预测器（GroundControl E-AURC 0.19 vs 轨迹统计 0.00；VLA-FAIL 的 ACE 熵基线"不能实时"）；似然选择对微调 VLA 无效（MG-Select）；共识不等于终止（2609.09989）；所有求助类结果都依赖 oracle 助手，其 SR 增益只是"只会否决的验证器"的上界而非预期；停止验证会拉低 SPL（HarnessVLN HM3D-OVON −1.2）——与本项目"拒停后游荡"风险同源，应预注册拒停后步数与距离；前沿零样本智能体 30 个失败里 7 个是停止决策（锚定命名物体而非标注终点，中位目标距离 4.9 m），26/30 回合自愿 STOP 且 23 个在 3.1–34.1 m 处宣称成功（[arXiv 2607.26148](https://arxiv.org/html/2607.26148v3)），说明"自认为到了"的判断在前沿模型上也不可靠。

### 3.5 线 5：向冻结模型的视觉输入注入非原生内容

**已确立的事实。** 视觉标记只对大型闭源模型可靠有效：SoM（[arXiv 2310.11441](https://arxiv.org/html/2310.11441)）自述"只有 GPT-4V 配合 SoM 展现出涌现的接地能力"，LLaVA-1.5 与 MiniGPT-v2"几乎无法解读标记"；每一个能读标记的开源模型都经过标记图训练（SoM-LLaVA 加 30k 样本，[GitHub](https://github.com/zzxslp/SoM-LLaVA)；ViP-LLaVA [arXiv 2312.00784](https://arxiv.org/html/2312.00784)；Magma 把 SoM/ToM 当预训练目标，[arXiv 2502.13130](https://arxiv.org/html/2502.13130v1)；TraceVLA 用 150K 轨迹标注微调 OpenVLA，[arXiv 2412.10345](https://arxiv.org/pdf/2412.10345)；PIGEON-7B 经 GRPO，[arXiv 2511.13207](https://arxiv.org/pdf/2511.13207)；EgoPathBench 上 Qwen3.5-4B 微调前后 3.9 → 38.9 [secondary]）；Scaffold 的坐标点阵只在 GPT-4V 上验证（+9.6，[arXiv 2402.12058](https://arxiv.org/pdf/2402.12058)）。"Same Answer, Different Representations"（[arXiv 2602.06652](https://arxiv.org/pdf/2602.06652)）测得文字叠加是最具破坏性的保义扰动：Qwen3-VL-2B 在 SEEDBench 上翻转率 19.2% vs 几何变换 6–8%，内部表示漂移达无关图像间距离的 ≈78%，且规模不救（TextOverlay 翻转率 2B 0.192 → 4B 0.270；MMMU 0.254 → 0.488）。烧入文字方面，冻结 VLM 读得很准却不照做：渲染的问题被 Qwen3-VL-8B 以 87.6% 精确转写，但推理准确率掉 15–28 pp，通道冲突时跟随打字提示 80.5%、跟随图内指令 8.1%（[arXiv 2608.04726](https://www.alphaxiv.org/abs/2608.04726.md) [secondary]）；Qwen2.5-VL-7B 在问题渲染进图时平均 −6.9%（[arXiv 2602.22426](https://arxiv.org/html/2602.22426)）；误导性文字则极其有效（LLaVA-1.5 50.8 → 9.9，[arXiv 2402.00626](https://arxiv.org/html/2402.00626v3)；真实便利贴使 llava 1.6 7B 97.50 → 58.43，[arXiv 2504.04893](https://arxiv.org/html/2504.04893v7)；矛盾叠加使 Qwen3-VL-8B 的 Video-MME 42.7 → 7.1 [secondary]；具身智能体被场景标牌劫持 ASR 高达 95.5%，[arXiv 2510.00181](https://arxiv.org/html/2510.00181v2)）。生成目标图只在"策略训练时就消费目标槽且有拒绝机制"时可用于冻结策略（ViNT 用预测时间距离忽略坏子目标，[ar5iv 2306.14846](https://ar5iv.labs.arxiv.org/html/2306.14846)；SuSIE 对背景幻觉稳健，[arXiv 2310.10639](https://arxiv.org/pdf/2310.10639)），而 2025–2026 的 VLN 世界模型（VISTAv2 [arXiv 2512.00041](https://arxiv.org/html/2512.00041v1)、AstraNav-World [arXiv 2512.21714](https://www.arxiv.org/pdf/2512.21714)、Schrödinger's Navigator [arXiv 2512.21201](https://arxiv.org/pdf/2512.21201v1)）都把想象内容送进价值图或潜空间交叉注意力，从不作为帧喂给冻结策略。地图图像只有冻结的强通用 MLLM 在专门设计的提示下能用（GTA 48.8；TopV-Nav 用 Qwen2.5-VL-7B 读 1,000×1,000 px 俯视图在 HM3D ObjectNav 52.0 SR，[arXiv 2411.16425](https://arxiv.org/html/2411.16425v2)），开源模型读图明显更差（MapBench 中 Qwen2-VL-7B 21.5% 的查询"找不到路径"，[arXiv 2503.14607](https://arxiv.org/html/2503.14607v1)）。

**关于冻结视频 LLM 导航器的直接证据。** 没有任何论文在推理时把标记、文字、地图或生成图叠加/插入 NaVid–StreamVLN 家族的历史帧；七篇端到端导航器论文的历史/记忆消融本质上全是重训变体（Uni-NaVid 表 X 明说"每种消融重训整个模型"，当前 token 单独 SR 9.61 vs 48.7；StreamVLN 表 IV 是一阶段训练；NaVILA 8–64 帧与 JanusVLN 缓存窗口 50.5 → 52.8 → 52.3 是否固定检查点未说明）。附带证据显示即便"原生"的额外时间上下文也不免费：微调 OpenVLA 加 6 帧历史 40.2 → 34.2%（TraceVLA），冻结 Gemini Flash 加历史帧 SR 46.8 → 40.4（VLMnav，[arXiv 2411.05755](https://arxiv.org/html/2411.05755v1)）。

**负结果与警告。** 对 7B 开源冻结模型，没有一个非原生视觉通道有正结果：标记（SoM 自述、VLNVerse 上航点标注反转 −4 至 −6 SR 并增加碰撞，[arXiv 2607.26148](https://arxiv.org/pdf/2607.26148)）、文字（典型翻转与"读而不从"）、地图（表示敏感）、生成图（−8 SR）。按安全性排序（notes/05 KQ7）：外部验证器且槽不动 ≫ 自身帧伪进度锚 > 自身帧上的小几何标记 > 槽内轨迹地图 ≈ 烧入文字 > 历史槽里的生成目标图。注入位置也有讲究：Qwen2.5-VL / LLaVA-NeXT-Video 的注意力集中在首尾时间单元，换成全黑帧锚点位置不变（[arXiv 2604.12582](https://arxiv.org/pdf/2604.12582)），末帧聚合时间线索（[arXiv 2508.11576](https://arxiv.org/html/2508.11576v2)），因此槽 8（最近记忆）是放非原生内容最坏的位置，槽 1 次之。此外，"异常内容会被绑定而非忽略"（插入干扰片段导致 24–30% 的主体绑定幻觉，离证据越近越严重，[arXiv 2605.27101](https://arxiv.org/pdf/2605.27101)）解释了 G1 `foreign` 为何不是无害的噪声。

### 3.6 线 6：SOTA 版图与报告规范

**已确立的事实。** 视频 LLM 策略在 R2R-CE val_unseen 上的前沿从 37.4 SR（NaVid，2024）→ 56.4（StreamVLN，2025）→ 60–66（JanusVLN、InternVLA-N1、NavForesee、AwareVLN、Dual-Anchoring、Efficient-VLN v1，2025 末至 2026 中）→ 73.2（Efficient-VLN v2，2026-06，Qwen3-VL-8B）→ 声称的 76.7（SimpleVLN，2026-10，Qwen3.5-9B [secondary]）。2026 年前沿的推进来自基座换代（Qwen3-VL-8B、Qwen3.5-9B、NVILA-2B/3B）与训练方式（KV 缓存复用打包、RL、自纠正滚动），而不是记忆设计——历史帧数停留在 8–16 张均匀采样（NaVILA 8、StreamVLN 8、DecoVLN 8+4、AwareVLN 8、SimpleVLN ≤ 8+1、Efficient-VLN 12–16），因此 StreamVLN 上的 memory dropout / 阶段 token 发现对整个家族可迁移。下表汇总（val_unseen；作者报告；NE / OSR / SR / SPL）：

| 方法（arXiv） | venue | 基座 | 记忆/历史机制 | R2R-CE NE / OSR / SR / SPL | RxR-CE NE / SR / SPL | 数据与算力 | 种子 / STOP 准确率 / 回合长度 / 超时 | 冻结检查点上的记忆消融 | 公开权重可在 24 GB 推理 |
|---|---|---|---|---|---|---|---|---|---|
| NaVid（[2402.15852](https://arxiv.org/html/2402.15852v5)） | [RSS 2024](https://roboticsproceedings.org/rss20/p079.html) | Vicuna-7B（LLaMA-VID） | 全部历史帧各 4 token + 当前 64 | 5.47 / 49.1 / 37.4 / 35.9 | 8.41 / 23.8 / 21.2（零样本） | 510K 导航 + 763K 网络；24 A100 × ≈28 h = 672 GPU-h | 无 / 无 / "30–90 步典型，5.91% > 90" / 无 | 无 | 官方权重未确认 |
| Uni-NaVid（[2412.06224](https://arxiv.org/pdf/2412.06224)） | [RSS 2025](https://www.roboticsproceedings.org/rss21/p013.html) | Vicuna-7B + EVA-CLIP | 在线 token 合并：当前 64、短期 4/帧（64 帧缓冲）、长期 1/帧（cos ≥ 0.95 合并） | 5.58 / 53.3 / 47.0 / 42.7 | 6.24 / 48.7 / 40.9 | 3.6M 导航 + 2.3M 网络；40 H800 × ≈35 h = 1,400 GPU-h | 无 / 无 / 无 / 无（500 步上限） | 无（重训消融：仅当前 token SR 9.61） | 仅第三方转换 [secondary] |
| NaVILA（[2412.04453](https://arxiv.org/pdf/2412.04453)） | [RSS 2025](https://roboticsproceedings.org/rss21/p018.html) | VILA 8B（Llama-3） | 均匀采样历史帧（首帧必留），196 token/帧，8 帧 | 5.22 / 62.5 / 54.0 / 49.0 | 6.77 / 49.3 / 44.0 | ≈20K YouTube 轨迹 + R2R/RxR/EnvDrop + VQA；最终 SFT 4 A100 节点 × 18 h | 无 / STOP 再平衡（去掉：49.7 → 30.0）/ 无 / 无 | 无（8–64 帧 49.7–50.1，是否重训未说明） | 是（≈1 FPS 单 4090，作者） |
| StreamVLN（[2507.05240](https://arxiv.org/html/2507.05240v2)） | venue 未确认 | LLaVA-Video-7B（Qwen2-7B + SigLIP） | 8 记忆帧 × 196 token，8 轮滑窗，体素剪枝 | 表 I：4.90 / 63.6 / 56.4 / 50.2（†）；正文 56.9 / 51.9 | 表 I †：5.65 / 54.4 / 45.4；正文 52.9 / 46.0 | 450K VLN + 150–300K ScaleVLN + 240K DAgger + 248K VQA + 230K MMC4；≈1,500 A100 GPU-h | 无 / 无 / 无 / 无 | 无（表 IV 为重训：2×196 37.3、4×196 38.9、8×196 45.5、全帧 40.0） | 是（项目记录 17.6 GiB） |
| JanusVLN（[2509.22548](https://arxiv.org/html/2509.22548v2)） | [ICLR 2026](https://iclr.cc/virtual/2026/poster/10009466) | Qwen2.5-VL-7B + VGGT | 双隐式 KV 缓存记忆：初始 8 帧永留 + 48 帧 FIFO | 4.78 / 65.2 / 60.5 / 56.8（无额外数据 52.8 / 49.2） | 6.06 / 56.2 / 47.5 | +155K ScaleVLN 轨迹 + 14K DAgger；GPU-h 未报告 | 无 / 无 / 无 / 无（评估代码在 400 步强制 STOP） | 缓存窗 8/32/48/64 → 50.5/51.7/52.8/52.3（是否固定检查点未说明） | ModelScope 权重；作者单 A10 推理 |
| NavFoM（[2509.12129](https://arxiv.org/html/2509.12129v2)） | [ICLR 2026](https://iclr.cc/virtual/2026/poster/10007754) | Qwen2-7B + DINOv2 + SigLIP | BATS 预算采样（1,024–2,048 token）；历史 4 token/帧；TVI = 相机角 + 正弦时间步嵌入 | 单视角 5.01 / 64.9 / 56.2 / 51.2；四视角 4.61 / 72.1 / 61.7 / 55.3 | 单 5.51 / 57.4 / 49.4；四 4.74 / 64.4 / 56.2 | 12.7M 实例；56 H100 × ≈72 h ≈ 4,032 GPU-h | 无 / 无 / "RxR 均 ≈122 步" / 无 | 无 | 无权重链接 |
| InternVLA-N1 / DualVLN（[2512.08186](https://arxiv.org/html/2512.08186v1)） | [ICLR 2026](https://iclr.cc/virtual/2026/poster/10010507) | Sys-2 Qwen2.5-VL-7B（StreamVLN 数据配方）+ Sys-1 DiT | 正文未说明（随 StreamVLN） | 4.05 / 70.7 / 64.3 / 58.5 | 4.58 / 61.4 / 51.8 | 763K 社交导航回合；GPU-h 未报告 | 无 / 附录有 "STOP" 节（内容未取到）/ 无 / 无 | 无 | 是（≈16.8 GB safetensors，作者称 4090 ≈20 GB） |
| NavForesee（[2512.01550](https://arxiv.org/html/2512.01550v2)） | [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_NavForesee_A_Unified_Vision-Language_World_Model_for_Hierarchical_Planning_and_CVPR_2026_paper.html) | Qwen2.5-VL-3B-Instruct | 过去 H 帧（H 未给）+ 文本进度（已完成子指令 + 下一子目标） | 3.94 / 78.4 / 66.2 / 59.7 | 4.20 / 66.3 / 53.2 | ≈1.5M 样本，Gemini-2.5-Pro 标注；64 H20 × 3 epoch | 无 / 无 / 无 / 无 | 无 | 无权重声明 |
| Efficient-VLN v1（[2512.10310v1](https://arxiv.org/html/2512.10310v1)） | venue 未确认 | Qwen2.5-VL-3B + StreamVGGT-1B | 滑窗 12 帧，步长 4 | 4.18 / 73.7 / 64.2 / 55.9 | 3.88 / 67.0 / 54.3 | ≈3.7M 样本；8 H800，282 GPU-h | 无 / 无 / 无 / 无（500 步） | 无 | 无 |
| Efficient-VLN v2（[2512.10310v2](https://arxiv.org/html/2512.10310v2)） | venue 未确认 | Qwen3-VL-8B | KV 缓存复用 + 连续 RoPE；16 历史帧 | 3.29 / 78.2 / 73.2 / 65.0 | 3.18 / 75.6 / 60.0 | 106K 轨迹；544 H200 GPU-h（2×8 H200 ≈34 h）；159 ms/块 | 无 / 无 / 无 / 无（500 步） | 无 | 无 |
| DecoVLN（[2603.13133](https://arxiv.org/html/2603.13133v3)） | [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/40151) | LLaVA-Video-7B | K = 8 评分记忆帧 + 最近 4 帧 | 5.01 / 63.5 / 56.3 / 50.5 | 5.73 / 54.2 / 46.3 | ≈360K + ≈180K + LLaVA-Video-178K；8 A800 ≈600 GPU-h | 无 / 无 / 无 / 无 | 无 | 有代码链接，权重未声明 |
| Dual-Anchoring（[2604.17473](https://arxiv.org/html/2604.17473v4)） | venue 未确认 | StreamVLN（LLaVA-Video） | StreamVLN 记忆 + 指令前缀进度文本（IPA）+ 地标世界模型头（推理时丢弃） | 4.15 / 69.2 / 65.6 / 62.1 | 4.42 / 61.7 / 53.3 | 3.6M 进度 + 937K 地标 + 240K DAgger 等；32 H200，小时未报告 | 无 / 无 / 仅按测地长度分箱 / 无 | 无 | 未提及 |
| AwareVLN（[2605.22816](https://arxiv.org/html/2605.22816)） | [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/38378) | NaVILA 式预训练（基座未命名） | 8 均匀帧 + 上次推理文本 ⊕ 步距 (t − t_prev)；[REASON]/[ACT] 特殊 token | 4.02 / 73.5 / 65.4 / 55.1 | 3.95 / 67.6 / 56.1 | 4 个 H20 节点（细节未报告） | 无 / 无 / 无 / 无（去掉"停止错误"推理数据：65.4 → 60.0） | 无 | 无 |
| SimpleVLN（[2610.23203](https://www.alphaxiv.org/abs/2610.23203)）[secondary] | venue 未确认 | Qwen3.5-9B（消融 Qwen3-VL-4B） | 单轮输入：指令 + 当前帧 + ≤ 8 均匀全局历史帧 + 1 近期帧 | SR 76.7（其余不在摘要） | SR 80.1 | IL + DAgger + RL；细节不在摘要 | 无 / 无 / 无 / 无 | 无 | 不详 |
| Progress-Think（[2511.17097](https://arxiv.org/html/2511.17097v1)） | [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Progress-Think_Semantic_Progress_Reasoning_for_Vision-and-Language_Navigation_CVPR_2026_paper.html) | NVILA-2B | 观测历史 + 预测的进度文本（指令前缀） | 4.68 / 63.6 / 60.1 / 53.6 | 8.30 / 27.5 / 22.7（仅 R2R-CE 训练） | ≈1.2M + 500K DAgger；8 H20 ≈128 h | 无 / 无 / 无 / 无 | 无 | 无 |
| Goal2Pixel（[2606.01621](https://arxiv.org/html/2606.01621)） | venue 未确认 | InternVL3 2B / 7B | 像素目标接地 | 2B 4.85 / 59.9 / 54.1 / 52.5；7B 4.80 / 58.3 / 53.9 / 52.7 | 7B 6.91 / 48.1 / 44.7 | 2.64M 样本；80 / 176 H100 GPU-h | 无 / 无 / 无 / 无 | 无 | 无 |
| BudVLN（[2602.06356](https://arxiv.org/html/2602.06356)） | venue 未确认 | StreamVLN 设置，LLM 上 LoRA | StreamVLN 式 | 4.74 / 65.6 / 57.6 / 51.1 | 5.79 / 56.1 / 46.6 | 纠正阶段 27 H800 GPU-h（vs DAgger 114 h） | 无 / 定义过早停止与强制停止触发器但无比率 / 无 / 无 | 无 | 无 |
| MemVLN（[2607.23504](https://arxiv.org/html/2607.23504)） | venue 未确认 | Qwen3-VL-4B / 8B | 分辨率金字塔情景记忆 + 程序性动作 token | 8B 4.98 / 65.3 / 58.4 / 51.2；4B 5.34 / 63.2 / 56.6 / 50.0 | 8B 4.56 / 66.0 / 57.3 | 1 epoch，8 GPU ≈27 h | 无 / 无 / 无 / 无 | 无 | 无 |
| MemoryVLN（[2610.18478](https://www.alphaxiv.org/abs/2610.18478)）[secondary] | venue 未确认 | LVLM + 冻结 VGGT | 自我感知记忆 + 跨回合复用 | NE 3.52 / SR 54.76 / SPL 50.26 | SR 57.2（或 57.84） | 无 DAgger；算力不详 | 无 / 无 / 无 / 无 | 无 | 不详 |
| Route2Step（[2608.03143](https://arxiv.org/html/2608.03143v1)） | venue 未确认 | 2 × Qwen2.5-VL-3B | 解耦的进度状态（当前子指令 + Normal/Recovering） | 4.78 / 61.9 / 55.3 / 48.2 | 5.52 / 54.8 / 42.6 | ≈200K + ≈650K 样本；4 × PRO 6000 | 无 / 无 / 无 / 无 | 冻结迁移表 5（文本注入） | 无 |
| ReInsVLN（[2610.26545](https://arxiv.org/html/2610.26545)） | venue 未确认 | 冻结 StreamVLN / InternVLA-N1 | 文本提醒（第 2、13 次调用）+ token 压缩 | StreamVLN 55.79 / 49.90 → 64.27 / 56.42（SR / SPL，无 OSR） | 无 | 训练无关 | 无 / 无 / 无 / 无 | 否（只改文本与 token） | 真机推理服务器为 RTX 4090 |

**关于冻结视频 LLM 导航器的直接证据。** 这些论文里"记忆消融"全是重训变体，没有任何一篇在冻结检查点上做推理时记忆消融；两条重训的"无记忆"行恰好落在 G1 `none` 附近（Uni-NaVid 仅当前 token 9.61 vs 48.7；StreamVLN 表 IV 2×196 → 37.3），但都不报告超时，所以没有人确定过重训的无记忆策略是靠"永不停"还是"错停"失败——这正是 G1 补上的维度（`none` 超时 74.8%，`current` 18.6%，项目记录）。JanusVLN 的评估代码默认 `--max_steps` 400 且到限即发 STOP（[GitHub](https://github.com/MIV-XJTU/JanusVLN/blob/main/src/evaluation.py)），论文未提，因此其 60.5 SR 按构造是强制停止 SR，应与本项目的 forced-stop SR 56.4（项目记录）而非 STOP-required SR 相比。社区引用的 StreamVLN 基线是正文的 56.9 / 51.9（JanusVLN、Efficient-VLN、Dual-Anchoring、NavForesee、InternVLA-N1 都用它），而 StreamVLN 自己的表 I 是 56.4 / 50.2，与项目复现的 56.28 / 50.05 一致；本项目应引表 I 并注明差异。适合作"第二检查点"的公开权重：InternVLA-N1 System-2（Qwen2.5-VL-7B，StreamVLN 数据配方，≈16.8 GB，4090 ≈20 GB）是最近的亲属，NaVILA（VILA/Llama-3-8B，均匀历史含首帧，文本提示标记，单 4090 ≈1 FPS）是最好的异构对照，JanusVLN（隐式 KV 记忆）可作"删记忆块 = 截断 KV"的对照但评估协议须先对齐。

**负结果与警告。** 报告规范上，这个家族没有一篇报告种子/方差、STOP 准确率、超时率或回合长度分布；500 步是事实上的预算（VLN-CE 配置 `MAX_EPISODE_STEPS: 500`，[GitHub](https://github.com/jzhzhang/NaVid-VLN-CE)；Uni-NaVid 与 Efficient-VLN 明说），唯一的长度统计是 NaVid 的"5.91% 回合 > 90 步"与 NavFoM 的"RxR ≈122 步"；BudVLN 定义了 60 步进度停滞、过早停止与强制停止触发器却不报告比率；AwareVLN 去掉"停止错误"推理数据损失 5.4 SR（65.4 → 60.0）、去掉"子任务完成"数据损失 13.1（→ 52.3）；NaVILA 的 STOP 标签再平衡值 19.7 SR。因此本项目的超时率、SR-among-stoppers、forced-stop SR 是这个家族里的新报告规范，而非仅仅是项目惯例。


## 4. 与 G1 的对照：文献如何解释"记忆块是回合阶段线索、阶段线索门控 STOP"

G1 的解释阶梯（项目记录，描述性，各干预不嵌套）：`none` → `current` ≈ 27 pp 是**格式效应**（仅记忆块与那句话的存在）；`current` → `foreign` ≈ 4.9 pp 是"帧必须像走过的历史"；`foreign` → `uniform` ≈ 11.85 pp 是自身内容；`uniform` → `shuffle` ≈ 4 pp 是时间顺序；`uniform` → `oracle` ≈ 0 是"重选自身帧无余量"。STOP 终点：从不 STOP 的回合 uniform 82、current 342、none 1,375；入圈后错停 uniform 136、current 416；`none` 下 1,200 / 1,795 个回合恰在第 32 个动作（首次进入记忆）处分歧。下面按五类文献证据逐一对照，最后给出对待运行模式的预测。

### 4.1 结构 token 优先于内容：注意力汇（attention sinks）、填充 token（filler tokens）与时间戳锚

三条独立的 transformer 机制文献说明"一个在训练中总是出现的 token 块会被网络当作位置/结构锚，其存在比内容更重要"。注意力汇"更像 key 偏置，存放可能无信息的多余注意力"，在随机 token 序列上也会出现，位置由训练数据决定且"可以移到第一个 token 以外"，去掉可学习的汇 token 会导致"显著的性能下降"（[ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/f1b04face60081b689ba740d39ea8f37-Paper-Conference.pdf)）；"任何第一个 token 都能充当汇"，推理时去掉 ⟨bos⟩ 使 Gemma 7B 的 Ruler-4096 跌到 0%（[COLM 2025 摘要页](https://lacuna.tiptreesystems.com/work/why-do-llms-attend-to-the-first-token/wrk_f20fd055d7a106e70db22309b9a2d71a) [secondary]）。填充 token 给 DeepSeek V3 / Kimi K2 带来无需专门训练的增益（单事实加法 54% → ≈72%），点、计数与字母序列效果相当，打乱的序列更差，放在问题之前则无效——"关键是一段不破坏性的 token 序列，而非特定内容"（[arXiv 2607.03502](https://arxiv.org/html/2607.03502)）。DATE 以训练无关方式在帧 token 组之间插入文本时间戳，Qwen2.5-VL-7B 在 256 帧下 Video-MME 65.8 → 67.3、LVBench 43.7 → 47.4，作者称"时间戳 token 充当时间锚"（[arXiv 2509.09263](https://arxiv.org/html/2509.09263v1)）。对照 G1：StreamVLN 的记忆块（固定句子 + 8 × 196 token）在训练数据的每个非初始窗口里都出现（项目记录），其"存在"本身足以把超时率从 74.8% 拉回 18.6%，这与"汇/填充 token 的增益与内容无关、与结构有关"是同一类现象；DATE 则表明冻结的 Qwen 系模型确实会把一个训练无关的文本阶段线索读成时间锚——只是本项目的文本通道是关闭的，唯一的训练无关阶段线索通道是记忆帧的像素内容。

### 4.2 视频 LLM 稳健性阶梯：全黑 < 单帧重复 < 打乱 ≈ 原序

"Accuracy Without Grounding"（[arXiv 2607.13305](https://arxiv.org/pdf/2607.13305)）在 16 个开源模型上用四种条件评估：LLaVA-Video-7B 在 Video-MME 上全黑 0.351、单帧重复 0.443、打乱 0.628、原序 0.638；Qwen2.5-VL-7B 0.333 / 0.425 / 0.572 / 0.630；恢复顺序最多 +0.078，帧多样性项 +0.075 至 +0.185——"当前架构在该分辨率下不使用时间顺序"。但在真正依赖顺序的任务上顺序很重要：TemRobBench（[ACL 2025](https://arxiv.org/html/2505.14405v1)）中片段打乱使 Qwen2-VL 54.9 → 24.6、翻转率 83.7%，LLaVA-OV-7B 72.2%；"Causality Matters"（[arXiv 2508.11576](https://arxiv.org/html/2508.11576v2)）发现位置编码贡献很小，但固定位置编码后把帧序反转使 Qwen2.5-VL-7B 的 MCQ 概率最多 −15.45%，顺序经因果注意力读取、**末帧聚合时间线索**；VECTOR（[arXiv 2512.08979](https://arxiv.org/pdf/2512.08979)）中事件打乱使 GPT-4o 的精确匹配 40.82 → 2.06%。对照 G1：`current`（8 张相同帧，−16.75 pp）对应"单帧重复 ≪ 多样帧"，方向相同而幅度更大，因为导航器还同时失去了阶段/进度线索；`shuffle`（−3.97 pp）落在"顺序依赖任务"的区间而非通用问答的 ≤ 0.08；`foreign`（−11.85 pp）对应"异常内容被绑定而非忽略"（插入干扰片段导致 24–30% 主体绑定幻觉，[arXiv 2605.27101](https://arxiv.org/pdf/2605.27101)）；`oracle` ≈ 0 对应 7B 开源模型无法利用额外的上下文视觉证据（带标签示例使 LLaVA-OV-0.5B 0.72 → 0.04、Qwen2-VL-7B 0.96 → 0.79，Qwen2.5-VL-7B 持平，[arXiv 2608.02830](https://arxiv.org/pdf/2608.02830)；只有 Gemini 级长上下文模型能在 948 帧巡游中定位目标帧 80–95%，[Mobility VLA](https://arxiv.org/pdf/2407.07775)）。聚合层面还有一个方法学提醒：压缩或损坏可在总分持平时让 ≈10% 的问题双向翻转（2607.13305），所以本项目的逐回合配对 McNemar 设计是正确的仪器，单看 SR 会低估槽内容效应。

### 4.3 用记忆训练的模型把空记忆当作分布外：ESceme、Uni-NaVid、StreamVLN 表 IV、BPP

ESceme 的每回合重置变体（val_unseen SR 55 / SPL 51）低于无记忆 HAMT（65.7 / 60.9）约 11 pp [derived]（[arXiv 2303.01032v3](https://arxiv.org/pdf/2303.01032v3)）；Uni-NaVid 重训的"仅当前 token"变体 SR 9.61 vs 48.7（[arXiv 2412.06224](https://arxiv.org/pdf/2412.06224)）；StreamVLN 一阶段训练的记忆 2×196 → 37.3 vs 8×196 → 45.5、全帧 40.0（[arXiv 2507.05240](https://arxiv.org/html/2507.05240v2)）。三者都把"无/少记忆"做成了重训变体，都不报告超时，因此没有人区分过无记忆策略是靠游荡（永不 STOP）还是错停失败——G1 的 `none`（超时 74.8%、从不 STOP 1,375 个回合）是第一次。操作领域给出了方向相反的"另一面"：BPP 观察到无记忆策略会"过早按下完成键"（真机：仅当前观测 14.4%、朴素历史 12.8%、PTP 31.8%、关键帧 53.6%，[arXiv 2602.15010](https://arxiv.org/html/2602.15010v1)）；PTP 指出回归式策略出现 copycat、扩散策略则低估历史（[arXiv 2505.09561](https://arxiv.org/html/2505.09561v1)）；Swamy 等证明带历史的离线 BC 会"锁定"自己过去的错误，on-policy 训练是匹配专家的充要条件（[arXiv 2208.02225](https://arxiv.org/html/2208.02225v3)）。在 de Haan 的因果混淆框架（[arXiv 1905.11979](https://alphaxiv.org/abs/1905.11979)）里，记忆块是 STOP 的"虚假信息输入"；经典解法——干预数据（StreamVLN 配方里已有 240K DAgger）与表示掩码——没有消除依赖，因为 DAgger 窗口同样总是带着记忆块。这把 HPC 阶段的 memory dropout 定位为"直接对混杂因子做干预"的实验，在 VLN 中没有先例（第 8 节）。

### 4.4 STOP 是脆弱的受门控决策：NaVILA 49.7 → 30.0 与同类证据

NaVILA 去掉 STOP 标签再平衡后 R2R-CE SR 49.7 → 30.0（[arXiv 2412.04453](https://arxiv.org/pdf/2412.04453)），是视频 LLM 导航器中"STOP 监督的平衡是 SR 的一阶驱动"的最强证据；AwareVLN 去掉"停止错误"推理数据损失 5.4 SR（[arXiv 2605.22816](https://arxiv.org/html/2605.22816)）；MGDM 在 LH-VLN 上 OSR 26.92 而 SR 0（[arXiv 2412.09082v3](https://arxiv.org/pdf/2412.09082v3)）；NavGPT-3 干脆把"任务是否完成"从 VLA 手里拿走交给规划器，全量 R2R-CE 74.51 → 81.51 [secondary]（[arXiv 2610.10787](https://alphaxiv.org/abs/2610.10787v1)）；流式视频 LLM 的"现在该回应吗"也是靠阈值门控（VideoLLM-online 的 θ = 0.5"远好于无阈值"）。一个与阶段线索假说直接相关的探针结果：冻结 OpenVLA / π0.5 的特征能线性预测类价值目标（R² 0.51–0.55），但对**已流逝时间**的预测"接近零"（[arXiv 2605.28527](https://www.alphaxiv.org/abs/2605.28527) [secondary]）——即冻结 VLA 的表示里不显式编码时间流逝，这与"StreamVLN 需要一个外部代理（记忆块）来感知回合阶段"的解读相容，但它是操作领域的间接证据。

### 4.5 固定上下文格式被破坏时流式 VLM 失效

StreamingVLM（[ICLR 2026](https://arxiv.org/html/2510.09608v2)）的 KV 缓存由 512 个汇 token + 512 个近期文本 token + 16 s 视觉窗构成并用连续 RoPE 保持位置索引有界；原生 RoPE 在无限流上胜率 25.09 vs 66.18（索引越过训练范围），把 ReKV 的驱逐策略套到微调模型上得到 0.00——"它依赖一个固定的上下文格式，而 ReKV 的驱逐破坏了它，常常不输出任何东西"；视觉窗 0 s 时 52.90。"Don't Pause"（[arXiv 2606.06991](https://arxiv.org/html/2606.06991)）的训练无关终止控制器阈值 α ≈ 1.05 太低会频繁触发、太高则停在静默态，说明外部干预阈值对流式模型极敏感。对照 StreamVLN：每 32 个动作重置 KV 使位置索引保持在训练范围内；8 帧记忆块是固定格式；ReInsVLN 的早层 KV 剪枝 −0.71、StreamVLN 自己的记忆 token 剪枝 +1.0——即"减少块内冗余 token"可容忍，"改变块的含义"（G1 foreign/current/shuffle）有害，"删除块"（none）灾难。任何槽内或 KV 级干预都必须保持块的 token 布局。

### 4.6 没有人操纵"时间流逝感"，没有人分析无历史时为何跑过头

明确的空白（notes/04 KQ4）：没有任何论文以训练无关方式操纵冻结流式 VLM 的时间流逝感来改变其 EOS/STOP 行为；没有任何论文分析端到端导航器在无历史时为何永不停止，也没有人测量超时率随记忆格式的变化。DATE 是唯一的训练无关阶段线索，而且走文本通道。G1 的阶梯因此不仅是本项目的发现，也是这类测量在文献中的唯一实例——这既是论文的卖点，也意味着没有外部结果可以校验它，第二检查点复现（第 7 节）因此重要。

### 4.7 对待运行的 `black` / `reverse` / `shuffle seed 1` 的预测（推算）

| 模式 | 文献依据 | 预测 ΔSR（相对 56.28） | 预测超时率 | 预测入圈后错停 | 判读规则 |
|---|---|---|---|---|---|
| `black`（8 张全黑） | 全黑在所有正常模型上低于单帧重复（LLaVA-Video-7B 0.351 vs 0.443，[2607.13305](https://arxiv.org/pdf/2607.13305)）；把锚点帧换成全黑不改变注意力位置（[2604.12582](https://arxiv.org/pdf/2604.12582)）；汇在随机 token 上也出现 | SR ≤ `current` 的 39.53，推算 30–40（ΔSR −16 至 −26 pp）；前 32 动作与基线 0 处不一致 | 介于 `current` 的 18.6% 与 `none` 的 74.8% 之间，更靠近前者（格式仍在） | 高于基线 136；是否达到 `current` 的 416 不确定（全黑未必被读成"无进展"） | 若 black ≈ current：格式效应由 token 布局独自承载；若 black 明显差于 current 并向 none 靠拢：块必须含摄影内容才起阶段线索作用；若 black 好于 current：`current` 里"相同帧 = 无进展"是额外伤害 |
| `reverse`（自身 8 帧倒序） | 固定位置编码下反转帧序使 Qwen2.5-VL-7B 最多 −15.45%，远大于打乱位置编码的 ≈0（[2508.11576](https://arxiv.org/html/2508.11576v2)）；末帧聚合时间线索；首尾槽注意力最大 | 比 `shuffle`（−3.97）更负，推算 −5 至 −12 pp | 方向不确定：若槽 8 的"起点帧"被读成"回合刚开始"则超时上升；若被读成混乱则错停上升——两端都预注册 | 可能上升 | 若 reverse 显著差于 shuffle：顺序效应集中在"最近记忆应在末槽"，支持末槽为阶段锚；若 reverse ≈ shuffle：顺序效应是整体性的 |
| `shuffle seed 1` | seed 0 为 −3.97 [−5.82, −2.17]（项目记录） | 落在 seed 0 的 CI 内 | ≈4.4%（与 seed 0 相同） | ≈ 基线 | 若落在 CI 外：顺序效应依赖具体置换；事后按"末槽是否被移动"分层分析（推算：末槽未动的回合受影响更小） |

这些预测写在实验之前，应与结果一起报告为"预注册预测 vs 观测"。

## 5. Gap 清单

下表只收录研究员在笔记中明确写出"no source found / 未找到来源"的空白；每条给出来源笔记与对本项目的含义。这些空白合起来定义了本项目可以首创的内容。

| # | 文献空白（研究员明确声明未找到来源） | 来源笔记 | 对本项目的意义 |
|---|---|---|---|
| 1 | 没有任何论文在冻结视频 LLM 导航器上做推理时记忆反事实，并报告超时率 / STOP 级账目；最近的是离线不确定性排序（GroundControl）与注意力头探针（Navigation Heads） | notes/01 KQ6；notes/05 KQ6；notes/06 B5 | G1 是首创；论文的"机制"章节无需与任何已有结果竞争，但也无外部校验 |
| 2 | 没有任何 STOP 闸门在冻结 VLN-CE 策略的全量划分上报告 false-STOP / false-reject，也没有人区分"拒停后游荡"与"拒停后恢复" | notes/04 KQ3 | G3/P2 的预注册终点（错停捕获、成功回合误拒率、拒停后步数/距离）将是该类首个报告 |
| 3 | 没有人替换冻结导航器的单个记忆槽为外来 / 全黑 / 生成 / 地图内容并报告 SR、超时与停止准确率；也没有任何按槽位的敏感性研究 | notes/05 KQ7；notes/02 KQ5 | 一槽负对照（候选 7）是首创的"记忆格式"数据 |
| 4 | 没有任何 VLN-CE 导航器报告 STOP token 概率统计；没有人把策略的 STOP 对数概率用作进度/阶段信号 | notes/04 KQ7(b) | 候选 3 零成本可做；校准完全未知 |
| 5 | 没有来源用另一种记忆重询导航器以检查 STOP 一致性 | notes/04 KQ3 gap | 候选 1（P2）无先例；最近类比是 MG-Select 的屏蔽条件 KL |
| 6 | 没有在冻结 VLN-CE 策略上采样多条滚动 / 多个动作块的 R2R-CE 结果；全部 best-of-N 证据在操作领域 | notes/04 KQ2 | 本项目不必做 best-of-N 也不落后于文献；若做，STOP 时一次重询是唯一预算内的形式 |
| 7 | 没有任何 VLN 论文报告触发器（犹豫/环路/回看）相对带标签失败类别的精度/召回；Navigation Heads 的标签是偏航而非"需要回看" | notes/01 KQ3、KQ5 | 候选 4 的离线验证（804 失败 × 5 类）是新报告项 |
| 8 | 没有任何 VLN 或视频 LLM 导航论文在训练时丢弃/掩码记忆块，或在训练后做无记忆推理并报告 STOP/超时 | notes/06 B1、B5；notes/03 §8 | HPC 三臂实验是首个因果检验 |
| 9 | 没有任何 2024–2026 年 VLN-CE 进度/记忆方法报告停止准确率、过早停止率或超时率 | notes/03 §5 | 本项目的五类失败 + 超时报告是新的报告规范 |
| 10 | 没有研究把准则文本通过任何通道交给冻结的专用导航策略并测量效果（搜索词覆盖"guideline memory / reflection rules / frozen policy"） | notes/01 KQ4 | 负责人草图的"解释文本 → StreamVLN"无任何正先例 |
| 11 | 没有任何地图增强的 VLN-CE 智能体报告重访/环路率、超时率或 STOP 准确率；没有人把地图纯用于冻结导航器的外部闸门 | notes/02 KQ4、KQ8 | 候选 5 的预期收益无法从文献界定，只能从本项目 804 失败分类估计 |
| 12 | 没有论文在冻结的 7B 开源模型（LLaVA-Video-7B-Qwen2 / Qwen2-VL-7B / Qwen2.5-VL-7B）上做"有/无标记"消融；没有人在训练好的端到端导航器的历史帧上叠加标记或文字 | notes/05 KQ1、KQ2 | 任何槽内标注实验都是首创，但所有类比预示为害 |
| 13 | 没有论文量化生成帧与真实 MP3D 帧的分布差，或把生成帧混入视频 LLM 的真实历史并测量 | notes/03 §6 gap | goal-image-in-slot 是空白而非负结果，但预期为害 |
| 14 | 没有论文同时报告全量 1,839 与 100 回合子集的结果，子集偏差无法量化 | notes/01 KQ2 gap | 与 C2Nav / HarnessVLN / NavProbe / AgenticNav 的比较只能定性 |
| 15 | 没有训练无关地操纵冻结流式 VLM"时间流逝感"从而改变 EOS/停止行为的工作；没有人分析端到端导航器无历史时为何跑过头 | notes/04 KQ4 | 第 4.6 节；伪进度锚（候选 7d）是唯一的像素通道尝试 |
| 16 | 没有人为 VLN-CE 的"数值理解/序数"指令报告按指令类型的成功率；R2R-CE val_unseen 中序数指令数量未知 | notes/02 KQ6 | 序数 STOP 否决只能作为按类型的分析，不能当头条 |
| 17 | 没有来源报告 RTX 4090 上 Mask2Former / Grounding DINO / YOLO-World 的延迟，也没有 LLaVA-Video-7B 在 ≥ 3K 视觉 token 下 LoRA 的实测峰值显存 | notes/02 KQ7；notes/06 B3 | 候选 5 与 HPC 阶段的成本必须在本机实测 |

## 6. 候选的训练无关、推理时记忆干预方案（双 4090、冻结 StreamVLN、提示词不变）

> 决定更新（2026-10-25）：提示词约束已放开（[ADR 0002](../decisions/0002-prompt-template-relaxed.zh-CN.md)）。本节候选 1–7 不改提示词，作为固定提示词臂继续承担论文主张；文本臂见 6.2 节末的决定记录与 7.2 节。

约束与成本锚（项目记录）：全量 1,839 回合在双卡上 ≈6.5 h（24.9 s/回合，21.8 次模型调用/回合，均 86 步、中位 60、P90 113）；若第二张卡给 sidecar（冻结 Qwen2.5-VL-7B 裁判），策略只在一张卡上跑，墙钟翻倍；策略进程峰值 ≈17.6 GiB 分配 / 22.3 GiB 保留；前 32 个动作没有记忆，任何仅记忆的干预必须与基线 0 处不一致。下表按本文的综合排序给出八个候选；"预期收益"中的数字均为推算，上限来自 804 失败分类（140 入圈后失败 = +7.61 pp 的事后上限；82 超时中仅 4 个入圈；forced-stop SR 56.4 vs SR 56.28）。

| 排序 | 方案 | 介入通道 | 直接针对的失败类别（140 入圈后失败 / 664 未入圈 / 82 超时） | 文献先例与新颖性 | 可行性与成本（墙钟，按 6.5 h 全量锚推算） | 预期收益与上限 | 主要风险 | 预注册终点 |
|---|---|---|---|---|---|---|---|---|
| 1 | **(7) 一槽（one-slot）负对照，作为 G1 扩展**：`black`（已计划，8/8）、map-in-slot（渲染俯视轨迹图放入 1 槽）、goal-image-in-slot（参考路径终点帧或 SDXL 地标图放入 1 槽，◇ 诊断）、伪进度锚（起点帧复制到槽 1 / 最近路口帧到槽 8） | 记忆槽（1/8 或 8/8）；提示词不变 | 不针对任何失败类别；目的是"记忆格式"分析（内容必须像走过的路；槽位敏感性） | 无人替换冻结导航器的单个槽（Gap 3）；锚点位置首尾最重（[2604.12582](https://arxiv.org/pdf/2604.12582)）；异常内容被绑定（[2605.27101](https://arxiv.org/pdf/2605.27101)）；MapNav 模拟器地图 26.4 < 无地图 27.3；FloorPlan-VLN 零样本读轨迹图 < 5% [secondary]；ImagineNav 生成图 −8；**首创** | 每个模式一次全量 6.5 h；地图渲染免费（Habitat 位姿）；SDXL 地标图离线 ≈5–8 GPU-h 或用参考终点帧（◇）；建议 3 个新模式 ≈20 h | 预期 ≈0 或为负（推算：一槽 −1 至 −6 pp，8/8 地图 −10 pp 以上）；价值在机制：量化非原生槽内容的代价与槽位效应 | 审稿人视为堆砌负结果——应合并为一张"记忆格式"表；goal-image 若用参考路径则只能是 ◇ 诊断 | ΔSR 与配对 CI、超时率、入圈后错停数、从不 STOP 数、首次分歧步、前 32 动作 0 不一致、按槽位（1 vs 8）效应 |
| 2 | **(1) STOP 时记忆重询自一致（self-consistency）闸门（P2）** | 外部闸门；策略发 STOP 时，把当前会话前缀用另一种分布内记忆（最近 8 帧 / 另一置换 / 不同步长均匀采样）重算一次，两次都 STOP 才接受；原回合槽内容不变 | 140 入圈后失败（136 stop_after_entering + 4 limit_after_entering）与 48 stop_never_entered_near 中的错停；不针对 664 未入圈与 82 超时的主体 | 无先例（Gap 5）；类比 MG-Select 屏蔽条件 KL（RoboCasa 5.3 → 14.2，[2510.05681](https://arxiv.org/html/2510.05681v2)）、C2Nav"分歧即弃权"、NavHarness 一次送回；警告：共识 ≠ 终止（首次共识正确率 50.5% vs 90.7%，[2609.09989](https://arxiv.org/html/2609.09989v1)）、GroundControl 自一致 AURC 0.37 vs 0.20 | 每个 STOP 事件 ≤ 1 个会话前缀重算（≤ 8 次调用，通常更少）；≈95% 回合会 STOP；推算全量 +5–35% 调用 → 7–9 h；离线预验证：对基线 136 错停 + 1,035 成功的 STOP 时刻重放，无需新策略运行 | 上限 +7.61 pp；推算 +1–3 pp（冻结策略包装的文献量级 +1–2；验证器收回差距的 1/3–1/2） | 对 1,035 成功的误拒 → 拒停后游荡；拒停后策略可能立刻再发 STOP → 需"k 次拒绝后接受"规则；若 STOP 由阶段线索而非内容门控，两种分布内记忆可能同样"同意"→ 灵敏度不足（这本身是机制检验） | 错停被拒数、成功回合误拒率、两种计分下 SR/SPL、超时率、SR-among-stoppers、forced-stop SR、拒停后步数与终距、**机制检验：136 错停上的分歧率 vs 1,035 成功上的分歧率** |
| 3 | **(2) 比较式 STOP 验证器（G3/B2）：冻结 Qwen2.5-VL-7B 在 GPU1，仅 STOP 触发，比较式判断，不一致则弃权，不向策略注入任何文本（ReInsVLN-free）** | 外部闸门；裁判收到：指令（文本）、当前视图、候选终点证据（检索到的旧视图 / 候选 5 的地标统计），输出"当前视图 vs 备选"的相对判断 | 同上 | C2Nav 绝对判断 31 → 21 而比较式 + 弃权更好（[2609.15142](https://arxiv.org/html/2609.15142)）；HarnessVLN 三标志联合验证 +4 SR / HM3D-OVON SPL −1.2（[2609.15195](https://arxiv.org/html/2609.15195)）；R3 ending 改善 RGSPL 不改 SR；NavGPT-3 规划器决定停止；Mobility VLA 冻结模型定位目标帧 80–95%；TopV-Nav 的 Qwen2.5-VL-7B 能读简单俯视图；Qwen2.5-VL-7B 在额外上下文图像下稳定（[2608.02830](https://arxiv.org/pdf/2608.02830)）；**新颖：首个冻结 VLN-CE 策略全量上带 false-STOP / false-reject 的闸门** | 策略单卡 → ≈13 h/全量；裁判每回合 ≈1 次调用（推算 5–10 s）可忽略；离线验证 0 策略 GPU-h（`current` 的 416 错停、基线 136 错停、1,035 成功的 STOP 帧）；B2 训练集自标注需要训练场景数据（前置条件，见第 9 节） | 上限 +7.61 pp；推算 +2–4 pp；SPL 可能下降（拒停延长路径） | 误拒；序数指令裁判不可靠（OrdinalBench：Qwen2.5-VL-7B 步长 2 时 11.80%）；指令渲染进图会降 6.9%（[2602.22426](https://arxiv.org/html/2602.22426)）→ 指令必须走文本；"自认为到了"在前沿模型上也错（[2607.26148](https://arxiv.org/html/2607.26148v3)：30 个失败中 7 个是停止决策） | 同 (1) + 裁判离线 AUROC / 精度-召回、弃权率、每回合裁判调用数与延迟、按失败类别的收回数 |
| 4 | **(3) 策略 STOP 对数概率（log-prob）轨迹作为进度/阶段信号** | 不介入；适配器级 logit 捕获（每次调用记录 STOP 与各动作 token 的对数概率），模型、提示词不变；作为 (1)(2)(4) 的特征与阈值来源 | 诊断全部 804；为闸门提供阶段信号 | 导航中无（Gap 4）；类比 VideoLLM-online EOS θ = 0.5、CoDE-Stop 的置信轨迹规则（瞬时值"受噪声与校准影响"，[2604.04930](https://arxiv.org/html/2604.04930v1)）、StopLoss 的 Abort-logit、AdaNav 的熵历史、PerpR 的困惑度；警告 MG-Select"分布过度集中"、冻结 VLA 探针时间流逝 R² ≈ 0 [secondary]；**新颖** | 并入下一次基线/反事实运行则 0 额外 GPU-h；单独 1 次全量 6.5 h；在 uniform / current / none 三种模式下各记一次 ≈19.5 h（推算） | 不直接产生 SR；产出"STOP 概率随步数与记忆模式的曲线"——若 `none` 下 STOP 概率始终低、`current` 下过早高，即阶段线索假说的直接证据 | 校准未知；动作块采样方式可能使跨调用概率不可比 | STOP logprob 对"STOP 在圈内 vs 圈外"的 AUROC、与步数的相关、跨记忆模式曲线、校准图 |
| 5 | **(4) 熵 / 环路 / 停滞触发的外部否决（veto），绝不注入文本** | 外部闸门；触发器来自位姿（≥ 8 次连续低位移前进、leave-and-return、节点访问计数）与 logits（熵/困惑度）；动作：以规则化的最小机动替换被否决的前进块，并优先把覆盖安排在 32 动作会话边界（KV 本就重置，记忆从真实帧重采样 = 天然重同步） | 82 超时（≥ 8 连续低位移前进覆盖全部 82 超时，99 失败 vs 8 成功）、146 leave-and-return（vs 94 成功）；间接针对 538 stop_never_entered_far 中的环路部分 | 检测：Navigation Heads 41.9% / 9.6%（停滞基线 24.5% / 4.8%，[2603.13782](https://arxiv.org/pdf/2603.13782)）；R3 环路判据；DART-VLN 回溯惩罚 +2 SR（离散）；MetaNav 停滞触发 +5.1；GroundControl 振荡特征；CheckVLA 4.8% 不必要介入、VLA-Corrector 4 帧确认 + 10 步冷却；**新颖：冻结 VLN-CE 策略上全量 SR 增量的触发式否决无先例** | 触发器离线验证 0 GPU-h（804 失败轨迹与行为标志已在手）；一次全量 ≈6.5–7 h | 超时转成功上限极低（82 超时仅 4 入圈；forced-stop 仅 +0.12 pp）；真正收益取决于否决后能否脱离环路——文献无数据；推算 0 至 +2 pp，SPL 可能略升 | 覆盖动作而不重同步上下文 → 重复错误（Navigation Heads 警告）；误触发 8 + 94 个成功；否决后策略仍在同一局部 | 触发器对 5 类失败的离线精度/召回；回合检测率 vs 误报回合率；成功保留率 vs 失败捕获率；SR/SPL/超时/步数分布；每回合否决次数 |
| 6 | **(5) Map-as-gate：位姿图（0.8 m 节点合并、访问计数）+ 指令名词的开放词汇检测（网格去重），只在触发器 / STOP 闸门内使用，绝不作策略输入（GTA 风格簿记）** | 外部闸门的特征源 | (4) 的环路部分；(2) 的序数否决（"第 N 个门"，count < N 则否决 STOP）与进度特征（"已见指令地标比例"） | OVER-NAV 关键词簿记（开放词汇 vs 固定类 +3 t-nDTW，位置属性 +4.3）；GTA 访问计数环路告警（未测效果）；TopoGraph VisitInfo 46 → 40（300 子集）[secondary]；NavNuances：地图不解决序数；OrdinalBench：VLM 不该自己数；**新颖：无人把地图纯用于冻结导航器的闸门** | 位姿图免费；YOLO-World-L（48M 参数，V100 52 FPS）或 Grounding DINO（A100 100–200 ms/图 [secondary]）；推算同步 +10–20% 墙钟、异步 ≈0；与策略共驻一张 24 GB 卡（策略保留 22.3 GiB）须实测；若裁判已占 GPU1 则墙钟翻倍由 (2) 承担 | 不单独产生 SR；提升 (2)/(4) 触发精度；序数份额小（val_unseen 序数指令数未知，NavNuances 在其离散集中只找到 78 条） | 遮挡/光照下标签不准（MapNav 自述）；多视角重复计数需去重；序数比例可能太小 | 触发精度提升量；序数子集上错停减少数（按指令类型报告，不作头条） |
| 7 | **(8) 负责人草图：犹豫触发检索 + 文本提示给 StreamVLN** | 固定提示词规则下：触发器 → (4)，检索 → G4 证据送 (2) 的裁判而非策略；放开规则下：文本注入 StreamVLN | 原意针对序数/阶段混淆导致的错停与游荡 | ReInsVLN 提醒单独 +5.17（55.79 → 60.96）但 CI [−0.99, 5.68]；Route2Step 表 5 +0.6 SR / +1.8 SPL；Reflexion 式解释 0/121 正确；PINA 指出长历史会稀释注入文本（[2601.13612](https://arxiv.org/html/2601.13612v1)）；熵触发只存在于训练内（AdaNav / VerNav） | 固定规则版 = (2) + (4) + (5)；放开版：复现 ReInsVLN reminder-only ≈6.5 h；复现 Route2Step 需其 M_IA 权重（未声明公开） | 固定规则版见 (2)(4)；放开版若复现则 +0.6 至 +5 pp 头条但机制归因不清 | 检索到的帧入槽 = G2（oracle ≈ 0，no-go）；解释文本本身需验证；"又一个提示词技巧" | 若放开：必须加 G1 后终点（超时、SR-among-stoppers、forced-stop）回答 ReInsVLN 没回答的"增益来自少错停还是少超时" |
| 8 | **(6) 预算感知强制 STOP（接近 500 步时在验证器最高分处停）** | 外部闸门（仅临近上限） | 82 超时 | 无先例；仅"把剩余预算告诉零样本智能体"（[2607.26148](https://arxiv.org/html/2607.26148v3)） | 0（事后计分）或并入 (2) | 上限 ≈ +0.12 pp（forced-stop SR 56.4 vs SR 56.28，项目记录），除非闸门回溯到更早的最佳点——**低价值** | 可能被视为计分花招 | 只作为报告变体（forced-stop SR 已是 G1 后规则） |

### 6.1 对负责人草图的诚实评估

草图有三个部件：犹豫触发器（动作分布平坦、原地打转）、对最近 ≈50 步关键帧的检索（滤掉走廊、保留路口与地标）、把抽取的空间关系作为文本提示给 StreamVLN（"你在第 10 步经过第一扇门；这是第二扇门；按指令，STOP"）。逐一对照文献与项目记录：

触发器部件有部分先例且是文献中最被认可的部分。熵触发在 AdaNav（触发 47.7 vs 随机 42.53 vs 固定 40.12）、ATENA（δ = 0.1）、PerpR 中被接受，但全部在训练回路内；冻结策略上只有注意力头与轨迹几何被验证过，而每步熵作为失败预测器弱于轨迹统计（GroundControl E-AURC 0.19 vs 0.00）。本项目的行为标志（≥ 8 次连续低位移前进 99 失败 vs 8 成功）已经给出与 Navigation Heads（41.9% / 9.6%）同量级的操作点，因此触发器应先离线对 804 个失败做精度/召回验证，再上线——这部分完全存活。

检索部件是 G4，存活但去向变了。VISTA 与 NavProbe 证明"只送最后一帧、按需回看"有效，但只在推理模型自己决定何时看时；对 StreamVLN，检索到的帧只有两个去处：放回 8 个槽（= G2 的自身帧再选择，oracle 反事实 −0.92 pp、CI 含 0，已 no-go），或交给外部裁判（= G3 的证据验证器）。文献方向与项目的 G4 改写一致："外部证据验证器"而非"记忆增强"。

文本提示部件在固定提示词规则下不存在通道，在放开规则下也有三条反对意见。其一，解释文本本身需要验证：Reflexion 式自我诊断在冻结 ALFWorld 环境中 0/121 条提到正确目标（Honest Lying），"你在第 10 步经过第一扇门"若错了就是一条误导性指令，而误导性文字对 7B 模型极其有效（线 5）。其二，序数计数不能交给 VLM（OrdinalBench），只能由规则计数器完成（候选 5），而规则计数器的输出更适合做 STOP 否决而非文本。其三，ReInsVLN 的自家诊断显示提醒效应与"复述指令""重新推理"不可分离且 CI 含零，十一个净成功里有七个发生在尚无历史的初始登记阶段——这与 G1"记忆块是阶段线索"的解读相容：一条在第 2 与第 13 次调用出现的固定文本可能只是另一个阶段线索。把草图的文本部件换成"像素通道"也不可行：烧入帧内的文字被 Qwen 系模型转写得很准却只被遵循 8.1%，且是最具破坏性的扰动（线 5）。

### 6.2 是否放开提示词约束：交给负责人的决策

需要决断的是一条规则，三种选项，每种的代价都能从本文的证据写清楚。

**选项 A：维持"提示词模板不变"。** 收益：1,839 回合配对协议的纯度（任何仅记忆/仅闸门的干预都与基线前 32 动作一致，0 处不一致是项目的确定性检查）；论文叙事"机制 + 可迁移的训练无关修复"不与 ReInsVLN、Route2Step 这类提示词方法竞争；避免"又一个提示词技巧"的审稿评价。代价：放弃文献中唯一被报告为 +5 pp 量级的训练无关头条（ReInsVLN 提醒单独 55.79 → 60.96）；候选 1–6 的预期总和（推算 +2–5 pp）可能低于它。

**选项 B（建议）：把提示词文本作为一个单独的实验臂，与固定提示词臂分开报告。** 具体做法：同机复现 ReInsVLN 的 reminder-only 消融（预期：若复现 60.96 则 +4.7 pp；若不复现则本身是发现）和 Route2Step 表 5 的"Current Sub-instruction"追加（若 M_IA 权重不可得，则用本项目的规则化子指令切分作替代，并声明差异），全部加上 G1 后终点（超时率、SR-among-stoppers、forced-stop SR、入圈后错停），回答 ReInsVLN 没回答的问题：增益来自更少错停、更少超时，还是更早的"阶段登记"。固定提示词臂（候选 1–7）承担论文主张；文本臂只作为"相关工作的受控复现 + 机制解释"出现。代价：每个文本臂一次全量 6.5 h；文本臂与基线在第 2 次调用起就分歧，不能用前 32 动作一致性做确定性检查，需要另一种检查（如固定种子下重复运行同一 20 回合子集仅用于确定性而非解释）。

**选项 C：全面放开，把文本注入作为主方法。** 收益：最大的头条潜力。代价：论文变成 ReInsVLN 的增量工作（它已占据"冻结 StreamVLN + 训练无关 + 全量"的位置）；机制归因困难（ReInsVLN 自己都承认需要内容匹配对照）；本项目相对文献的独特资产（G1 反事实、超时/错停账目、预注册闸门终点）被稀释。

权衡的核心事实：ReInsVLN 的头条 +8.48 pp 与其受控诊断 +2.34 pp [−0.99, 5.68] 之间的差距，本身就是一个值得本项目用自己的协议回答的问题；而回答它并不要求把文本注入变成本项目的方法。


**决定记录（2026-10-25）。** 负责人 Xin 于 2026-10-25 决定放开该约束（原话："放开该约束"），记为 [ADR 0002](../decisions/0002-prompt-template-relaxed.zh-CN.md)。工作设计按选项 B 执行，除非负责人另行指定选项 C：文本臂单独成表，不并入记忆模式阶梯；每个文本臂声明注入的确切文本与决策调用序号并入库版本化；确定性检查改为固定种子下重复运行同一 20 回合子集（只用于确定性，不作解释）；报告义务与固定提示词臂相同（超时率、SR-among-stoppers、forced-stop SR、入圈后错停、首次分歧步、配对 ΔSR 区间与 exact McNemar）。首个文本臂为 ReInsVLN reminder-only 的同机复现，第二个为 Route2Step 表 5 的子指令追加；若文本臂 1 复现成功，再加一组等长无关文本的内容匹配对照，回答 ReInsVLN 自己没有回答的归因问题。

## 7. 排序与推荐

### 7.1 新颖性、可行性与预期影响的三维排序

"新颖性"以 CVPR 级文献（NavForesee、DecoVLN、AwareVLN、Progress-Think 为 CVPR 2026 已确认；JanusVLN、NavFoM、InternVLA-N1 为 ICLR 2026 已确认）与 2026 年 10 月的预印本（ReInsVLN、SimpleVLN、MemoryVLN）为参照；"预期影响"分"对论文主张的影响"与"对 SR 的影响"两列，因为二者在本项目里经常相反。

| 方案 | 相对 CVPR 级文献的新颖性 | 可行性（墙钟，推算） | 对论文主张的影响 | 对 SR 的影响（推算） | 综合序 |
|---|---|---|---|---|---|
| 待运行 G1 模式（black / reverse / shuffle s1）+ 一槽负对照 (7) + STOP logprob 捕获 (3) | 高：无人在冻结视频 LLM 导航器上做槽级反事实或报告 STOP 概率（Gap 1、3、4） | 高：每模式 6.5 h，无新模块；logprob 捕获可并入 | 决定性：完成"记忆块是阶段线索"的机制章节并给出按槽位的格式分析 | 0（诊断） | 1 |
| P2 记忆重询自一致闸门 (1) | 高：无先例（Gap 5）；是直接从 G1 机制推出的干预 | 高：7–9 h/全量；离线预验证不需新运行 | 高：机制 → 修复的闭环；分歧率对照（错停 vs 成功）本身是机制证据 | +1–3 pp，上限 +7.61 | 2 |
| 比较式 STOP 验证器 G3/B2 (2) | 中高：STOP 闸门存在于零样本智能体（C2Nav、HarnessVLN、NavGPT-3），但冻结 VLN-CE 策略全量 + 预注册 false-STOP / false-reject 无先例（Gap 2） | 中：13 h/全量（策略单卡）；裁判提示设计需离线迭代 | 高：若与 (1) 组合，构成"训练无关修复"主张 | +2–4 pp，上限 +7.61 | 3 |
| 触发式外部否决 (4) | 中：检测有先例（Navigation Heads），触发式否决在冻结 VLN-CE 上无全量 SR 先例（Gap 7） | 高：离线验证 0 GPU-h；全量 6.5–7 h | 中：触发器精度/召回表是新报告项；SR 影响小 | 0 至 +2 pp | 4 |
| Map-as-gate (5) | 中高：无人把地图纯用于冻结导航器的闸门（Gap 11） | 中：需实测检测器与策略共驻显存；+10–20% 墙钟 | 中：只作为 (2)/(4) 的特征；序数分析按类型报告 | 间接 | 5 |
| 第二检查点复现 G1 核心（InternVLA-N1 System-2 或 NaVILA） | 高：论文叙事"在第二检查点上复现"的必要条件 | 低中：需适配评估线束；InternVLA-N1 4090 ≈20 GB [文献报告值]；每模式 6.5 h 量级 | 决定性（对可泛化性主张） | 0 | 6（与第 5 周起并行） |
| 文本臂：ReInsVLN reminder-only / Route2Step 追加复现 (8，放开版) | 低：两篇先例已存在 | 高：6.5 h/臂（Route2Step 需权重） | 中：受控复现 + 机制解释；按 ADR 0002 作为单独臂 | +0.6 至 +5 pp（头条但归因不清） | 7（2026-10-25 已决定放开，按选项 B 执行；臂 1 提前到第 1–2 周） |
| 预算感知强制 STOP (6) | 低 | 高 | 低 | ≈ +0.1 pp | 8 |

### 7.2 未来 4–6 周在双 4090 上的建议执行顺序

每一步给出 go/no-go 判据与 G1 后规则下的报告义务（任何 SR 变化必须同时报告超时率、SR-among-stoppers、forced-stop SR；`none` 的 ΔSR 只能作上界引用；文献数字带 arXiv ID；作者报告值、项目诊断与项目正式基准分开陈述；20 回合结果永不用于解释）。

**第 0–1 周：关闭机制章节。** 运行 `black`、`shuffle seed 1`、`reverse`（≈20 h 墙钟），并在其中至少一次运行里启用适配器级 STOP/动作 logprob 捕获；若日志开销可忽略，则对 `uniform` 重跑一次带捕获的基线（6.5 h，兼作确定性复核）。Go/no-go：第 4.7 节的预注册预测与观测并列报告；若 `black` 显著好于 `current`，则"相同帧 = 无进展"成为独立发现并进入候选 7 的伪进度锚设计；若 `reverse` 与 `shuffle` 无差异，则末槽锚点假说降级。报告义务：每模式的 ΔSR 配对 CI、exact McNemar、超时率、从不 STOP 数、入圈后错停数、首次分歧步分布、前 32 动作 0 处不一致。

**第 1–2 周：离线工作，不占策略 GPU。** （a）候选 4 的触发器离线验证：用已有的 1,839 条轨迹与行为标志，对 5 类失败分别计算每个触发器（≥ 8 连续低位移前进、leave-and-return、访问计数阈值、动作熵/困惑度阈值）的精度/召回，并给出"成功保留率 vs 失败捕获率"曲线（StopLoss 格式）；go 判据（建议）：至少一个触发器在成功回合上的误触发 ≤ 5%（与 CheckVLA 的 5% 回合级误报目标对齐）且对超时 + leave-and-return 的捕获 ≥ 50%。（b）候选 2 的裁判离线验证：在 GPU1 上用冻结 Qwen2.5-VL-7B 对 `current` 的 416 个错停、基线 136 个错停与 1,035 个成功的 STOP 帧做比较式判断，报告 AUROC、弃权率、按失败类别的召回；go 判据（建议）：在成功回合上的误拒率 ≤ 5% 时对错停的召回 ≥ 30%（对应 +2 pp 量级的可回收量）。（c）候选 1 的离线预验证：对基线的 136 个错停与 1,035 个成功回合，在 STOP 时刻用替代记忆重算会话前缀，统计分歧率；go 判据（建议）：错停上的分歧率至少是成功上的 2 倍。（d）B2 的训练集自标注前置条件核查：训练场景与 DAgger 脚本的 ≥ 3 m 特权规则是否可用（项目记录目前只核验了 11 个 val_unseen 场景及其标注，训练场景与轨迹是否已在本地待确认）。（e）**文本臂 1（ADR 0002 后新增）**：第 0–1 周的 G1 模式跑完后策略 GPU 在本周空闲，安排 ReInsVLN reminder-only 的同机复现（6.5 h）；前置条件是适配器级的调用级文本注入钩子与注入日志，以及固定种子 20 回合子集的确定性复核。Go/no-go：若复现到 60.96 量级，则第 5–6 周加内容匹配对照；若不复现，则把差异本身写入机制章节（ReInsVLN 自己的受控对照只有 +2.34 pp）。

**第 2–3 周：候选 1（P2）全量运行。** 约 7–9 h。预注册：错停被拒数、成功回合误拒率、两种计分下的 SR/SPL、超时率、SR-among-stoppers、forced-stop SR、拒停后步数与终距变化、"k 次拒绝后接受"的 k 值（建议 k = 2）、以及分歧率对照。No-go 条件：离线分歧率对照未达 2 倍，则跳过全量、只报告离线结果作为机制证据。

**第 3–4 周：候选 2（G3 验证器）全量运行。** 约 13 h（策略单卡）。设计固定为比较式 + 弃权 + 不注入文本；指令走文本、图像走图像；证据来源为 G4 检索（按未完成子句检索旧视图）与候选 5 的地标统计（若第 1–2 周已实现）。预注册同上，另加裁判调用数与延迟。No-go 条件：离线误拒率在 5% 操作点上召回 < 30%。

**第 4–5 周：一槽负对照（候选 7）与 map-as-gate（候选 5）。** 三个新模式（map-in-slot、goal-image-in-slot ◇、伪进度锚）≈20 h；map-as-gate 只在候选 2 或 4 的离线结果显示需要"已见地标比例"或"访问计数"特征时才实现，先实测 YOLO-World-L 与策略共驻一张 24 GB 卡的可行性（Gap 17）。报告义务：合并为一张"记忆格式"表，按槽位报告效应，明确标注 ◇ 诊断模式。

**第 5–6 周：第二检查点与（视决策）文本臂。** 第二检查点优先 InternVLA-N1 System-2（同数据配方、公开、4090 可跑），至少复现 `uniform` / `current` / `none` 三种模式以检验"阶段线索"是否跨检查点成立；文本臂 2（ADR 0002 后）：Route2Step 表 5 的子指令追加复现（6.5 h；M_IA 权重不可得时用规则化子指令切分并声明差异），以及在文本臂 1 复现成功的前提下，一组等长无关文本的内容匹配对照（6.5 h），全部严格作为单独臂报告。

### 7.3 哪些步骤用训练集 / 开发子集，哪些用唯一一次 val_unseen 评估

阈值与提示设计一律在 val_unseen 之外或在"诊断"数据上完成：触发器阈值与裁判提示在 `current` 的 416 个错停（诊断模式的产物）与训练集 DAgger 自标注（B2）上调；ENCP 与 NavNuances 都在 val_unseen 上扫描了阈值并自称"探索性"（[arXiv 2609.17499](https://arxiv.org/pdf/2609.17499)），本项目应避免这种双重使用。每个方法只允许一次确认性的全量 val_unseen 运行，不在 val_unseen 上做超参扫描；离线使用 val_unseen 轨迹仅限诊断（分歧率、AUROC），其结果不得反过来调整上线阈值。20 回合子集只用于确定性与线束检查。第二检查点的复现同样是单次全量运行。

## 8. HPC 阶段：微调方案（memory dropout / progress token）

### 8.1 三臂 LoRA 设计

| 臂 | 训练改动 | 评估（每臂全量 1,839，三种记忆模式） | 预期（推算，依据第 4 节） | 判读 |
|---|---|---|---|---|
| 对照 | 与发布配方相同的数据子集上做 LoRA 继续训练，记忆块在所有非初始窗口始终存在 | uniform / current / none，报告 SR、SPL、OSR、超时率、SR-among-stoppers、forced-stop SR、入圈后错停 | uniform ≈ 发布检查点（±1–2 pp）；none 仍坍塌（超时 ≫ 50%） | 必需：任何微调都破坏前 32 动作与发布检查点的一致性，需要自己的基线；同时排除"任何继续训练都能修复 none"的解释 |
| memory dropout | 以概率 p（建议 0.2–0.5；Variable History Training 的默认是 p = 0.8 保留全上下文，即 0.2 丢弃）在非初始窗口中删除 8 帧记忆块及其句子 | 同上 | uniform 下降 ≤ 2 pp；none 的超时率显著下降；但 BPP / G1 `current` 预示 none 下可能转为"过早停止"（错停上升） | 若 none 的超时率从 74.8% 显著下降而 uniform 不显著变差，则"记忆块作为阶段线索门控 STOP"从相关变为因果 |
| dropout + 阶段/进度 token | 在 dropout 之上加入显式阶段线索：最便宜的是步数文本线索（AwareVLN 式 t − t_prev 或 NavFoM 式时间步嵌入，须在所有窗口出现以保持前 32 动作可比），或规则推导的粗粒度阶段 token（"stage k of K"），或 Dual-Anchoring / Progress-Think 式指令前缀进度文本 | 同上 | none 下超时与过早停止同时受控；uniform 下可能 +1–4 pp（Dual-Anchoring IPA 单独 56.9 → 60.8） | 若该臂在 none 下既不坍塌也不过早停止，则阶段线索可由显式 token 替代记忆块承担；与 dropout 臂的差即"内容"与"阶段"的分解 |

每臂在 uniform / current / none 下评估，是把 G1 的反事实变成因果检验的必要条件：没有 current 行就无法区分"修复了格式依赖"与"修复了内容依赖"。

### 8.2 最便宜的配方与文献先例

按标注成本排序（全部为建议，算力锚见 8.3）：（1）**仅 memory dropout**，零标注：复用 StreamVLN 的一阶段/二阶段窗口，在非初始窗口以 p 删除记忆块；因果检验只需要"无记忆 SR/超时曲线是否移动"，一个 450K VLN 片段的子集即可；外部先验来自 Variable History Training（在上下文长度分布上训练代价很小，低数据下 1.25–2× 优于朴素长上下文，[arXiv 2606.16447](https://arxiv.org/html/2606.16447)）、MEMBOT 的观测可用性掩码课程（[arXiv 2509.11225](https://arxiv.org/html/2509.11225v1)）与 MAMMOTH 的 mask-and-ignore（[arXiv 2607.12965](https://arxiv.org/pdf/2607.12965)）。（2）**步数文本线索**，零标注：AwareVLN 把 t − t_prev 作为相对位置线索融合（[arXiv 2605.22816](https://arxiv.org/html/2605.22816)），NavFoM 用正弦时间步嵌入（[arXiv 2509.12129](https://arxiv.org/html/2509.12129v2)）；这改变提示词模板，在 HPC 阶段允许，但必须在所有窗口出现。（3）**进度前缀文本或粗阶段 token**：Dual-Anchoring 用 Qwen3-VL 沿 GT 轨迹离线生成 3.6M 条"已完成子目标 = 指令的逐字前缀"（[arXiv 2604.17473](https://arxiv.org/html/2604.17473v4)），Progress-Think 用软前缀分布（[arXiv 2511.17097](https://arxiv.org/html/2511.17097v1)），Route2Step 用 CLIP 相似度 + 动作一致性的动态规划对齐子指令而不用人工标签（[arXiv 2608.03143](https://arxiv.org/html/2608.03143v1)）；文献偏好文本而非标量（Progress-Think 表 3：文本片段 43.8 vs 数值回归 33.4）。（4）**STOP 头**：VideoLLM-online 用 LoRA（rank 128，全部 LLM 线性层）训练逐帧 EOS 头、推理时阈值 θ ∈ [0.5, 0.8]、训练 12 h（硬件未说明）（[arXiv 2406.11816](https://arxiv.org/html/2406.11816v1)）；监督来自轨迹本身（末步 STOP 标签；DAgger 窗口用 ≥ 3 m 特权规则）；这是把 STOP 决策与记忆 token 解耦的最直接模板。BPP 的"无记忆策略过早按下完成键"（[arXiv 2602.15010](https://arxiv.org/html/2602.15010v1)）与 G1 `current`（零信息记忆下错停 136 → 416）预示仅 dropout 会把失败从"永不停"推向"过早停"，因此 dropout 与阶段 token 必须分别与联合测试。

### 8.3 成本锚点（文献报告值；GPU 型号随表）

| 模型 | 规模 | 硬件 | 成本 | 数据 | 来源 |
|---|---|---|---|---|---|
| StreamVLN | 7B | A100 | ≈1,500 GPU-h（两阶段，128 片段/步） | ≈1.47M 样本/epoch | [2507.05240](https://arxiv.org/html/2507.05240v2) |
| DecoVLN | 7B | 8 × A800 | ≈600 GPU-h | ≈360K SFT + ≈180K 纠正 + LLaVA-Video-178K | [2603.13133](https://arxiv.org/html/2603.13133v3) |
| NaVid | 7B | 24 × A100 | ≈28 h ≈ 672 GPU-h | 510K 导航 + 763K 网络 | [2402.15852](https://arxiv.org/html/2402.15852v5) |
| Uni-NaVid | 7B | 40 × H800 | ≈35 h = 1,400 GPU-h，1 epoch | 3.6M 导航 + 2.3M 网络 | [2412.06224](https://arxiv.org/pdf/2412.06224) |
| NaVILA | 8B | 4 个 A100 节点 | 最终 SFT 18 h（+ 4 h 连接器 + 30 h VL 预训练）；按 8 卡/节点 ≈576 GPU-h [estimate] | ≈20K YouTube 轨迹 + VLN-CE + VQA | [2412.04453](https://arxiv.org/pdf/2412.04453) |
| Efficient-VLN v1 | 3B + 1B | 8 × H800 | 282 GPU-h | ≈3.7M 样本 | [2512.10310v1](https://arxiv.org/html/2512.10310v1) |
| Efficient-VLN v2 | 8B | 2 × 8 H200 | 544 GPU-h（≈34 h） | 106K 轨迹 | [2512.10310v2](https://arxiv.org/html/2512.10310v2) |
| MapNav | 7B | 8 × A100 | ≈30 h ≈ 240 GPU-h | ≈1M 对 | [2502.13451](https://arxiv.org/html/2502.13451v5) |
| Goal2Pixel | 2B / 7B | H100 | 80 / 176 GPU-h | 2.64M 样本 | [2606.01621](https://arxiv.org/html/2606.01621) |
| BudVLN | StreamVLN 设置，LLM 上 LoRA | H800 | 纠正阶段 27 GPU-h（vs DAgger 114 h） | on-policy 滚动 | [2602.06356](https://arxiv.org/html/2602.06356) |
| VLN-R1 | 7B | 8 × A800（ZeRO-3） | SFT ≈36 h（≈288 GPU-h）+ RFT ≈12 h/epoch | 1.8M SFT + 20K RFT | [2506.17221](https://arxiv.org/html/2506.17221v2) |
| Progress-Think | 2B | 8 × H20 | ≈8 + 60 + 60 h（≈1,024 GPU-h [estimate]） | ≈1.2M + 500K DAgger | [2511.17097](https://arxiv.org/html/2511.17097v1) |
| MemVLN | 4B | 8 GPU（型号未说明） | ≈27 h，1 epoch | 416K ScaleVLN + 557K + 278K DAgger | [2607.23504](https://arxiv.org/html/2607.23504) |
| NavFoM | 7B | 56 × H100 | ≈72 h ≈ 4,032 GPU-h | 12.7M 实例 | [2509.12129](https://arxiv.org/html/2509.12129v2) |
| VideoLLM-online（非 VLN） | 7B/8B LoRA r = 128 | 未说明 | 12 h | Ego4D / COIN / GoalStep | [2406.11816](https://arxiv.org/html/2406.11816v1) |

JanusVLN、InternVLA-N1、NavForesee、Dual-Anchoring、AwareVLN 均未报告 GPU 小时。两个与本项目直接可比的 7B 锚是 StreamVLN 与 DecoVLN。

### 8.4 StreamVLN 仓库的未文档化 LoRA / 4-bit 开关与吞吐估计

在上游 commit e48f6ff 的 `streamvln/args.py` 中存在 `lora_enable: bool = False`、`lora_r: int = 64`、`lora_alpha: int = 16`、`lora_dropout: float = 0.05`、`bits: int = 16`、`double_quant: bool = True`、`quant_type: str = "nf4"`，训练脚本在 `bits ∈ {4, 8}` 时加载 BitsAndBytesConfig、在 `lora_enable` 时调用 PEFT 的 `get_peft_model`（[GitHub](https://github.com/InternRobotics/StreamVLN)）；README 没有记录任何一个开关，作者是否使用过未知，`lora_enable` 路径与自定义 StreamVLN 模型类（投影层/视觉塔包装）是否兼容在任何公开来源中都未测试 [unverified]。公开的显存锚点：LLaVA-NeXT-Video-7B LoRA SFT 在 A10 / 3090 / V100 上 ≈21 GB（[ms-swift](https://swift2x-en.readthedocs.io/en/latest/Multi-Modal/llava-video-best-practice.html)，帧数与 batch 未给）；LLaMA-Factory 估计 7B 的 LoRA 16-bit 16 GB、QLoRA 4-bit 6 GB（[GitHub](https://github.com/hiyouga/LLaMA-Factory)）；Qwen2-VL-7B QLoRA 最低 12 GB [secondary]。本项目环境（Torch 2.1.2、CUDA 11.8、Transformers 4.45.1）与 bitsandbytes 的兼容版本需核对 [unverified]。

吞吐估计（全部为推算，第 9 节列为未确认项）：StreamVLN 全配方 ≈2.2M 片段遍历 / 1,500 A100 GPU-h ≈ 1,500 片段遍历每 A100 GPU-h（≈0.4 片段/s）；LoRA 不减少冻结 7B 主干的前向/反向 FLOPs，只省优化器与权重梯度，A100 上至多 1.3–1.5×；RTX 4090（bf16 稠密 ≈0.5× A100，24 GB 迫使 micro-batch 1 + 梯度检查点）按 ≈0.3–0.5 片段/s 估：45K 片段（450K VLN 片段的 10%）≈25–40 GPU-h ≈ 双 4090 一天；一整个 450K 的 epoch ≈250–400 4090-GPU-h ≈ 5–8 天；完整两阶段配方 ≈1,200–2,000 4090-GPU-h，本地不可行，HPC 上约 150–250 H200 GPU-h（Efficient-VLN v2 的 544 H200 GPU-h 含 DAgger 采集，是最近的公开锚）。QLoRA（bits = 4）把权重显存从 ≈15 GB 降到 ≈4 GB，可换更长上下文或 micro-batch 2，代价是对 bf16 检查点保真度的损失。任何微调后的检查点都需要先跑自己的 `uniform` 基线，再做记忆反事实。

### 8.5 最小 HPC 申请（建议）

训练：三臂 × 覆盖 10–30% VLN 片段的 LoRA 继续训练，每臂 ≈30–100 H200 GPU-h（与 BudVLN 的 27 H800 GPU-h LoRA 阶段同量级），合计 ≈100–300 H200 GPU-h；若要完整两阶段配方加 dropout，≈600 H200 GPU-h（≈一个 8 × H200 节点 3 天）。评估：三臂 × 三模式 × 1,839 回合 = 9 次全量，可在本地双 4090 上完成（≈59 h），不占 HPC。因此一份最小申请是 ≈300 H200 GPU-h 训练 + 本地评估，预留到 600 GPU-h。前置条件：（a）训练片段需要 MP3D 训练场景（61 个）与训练轨迹，项目记录目前只核验了 11 个 val_unseen 场景，训练数据是否已在本地待确认；（b）StreamVLN 训练数据的生成脚本与 DAgger 采集脚本在 Slurm 上可运行；（c）bitsandbytes / PEFT 版本与现有环境兼容。成功判据：dropout 臂在 `none` 下的超时率显著低于对照臂，且 `uniform` 下 SR 与对照臂的配对差在 ±2 pp 内；dropout + 阶段 token 臂在 `none` 下同时抑制超时与入圈后错停。

## 9. 风险、未确认项与本综述的局限

**经二手摘要读取的来源。** MemoryVLN（[arXiv 2610.18478](https://arxiv.org/abs/2610.18478)）全文在本轮每条路径上都被限流，机制、数字、基座规模与算力全部来自 alphaXiv 摘要 [secondary]；SimpleVLN（[arXiv 2610.23203](https://www.alphaxiv.org/abs/2610.23203)）四次限流，SR 76.7 / 80.1、数据与算力、"Qwen-RobotNav 8B 76.5" 均 [secondary / unverified]；NavGPT-3（[arXiv 2610.10787](https://alphaxiv.org/abs/2610.10787v1)）的规划器模型在图与正文中不一致，数字来自含 AI 生成概览的页面 [secondary]；HarnessVLN 附录 3.3"停止决策与失败案例"与 InternVLA-N1 附录"STOP"节的内容未能取回，二者可能含有该家族唯一的停止统计；TOMATO 的逐模型打乱/反转数字未取到；DecoVLN v2 日期未知；ViLoMem 与 EvoNav 的 CVF PDF 未直接阅读。

**venue 未确认的论文。** StreamVLN、Efficient-VLN v1/v2、Dual-Anchoring、Goal2Pixel、BudVLN、VLN-R1、Route2Step、MemoryVLN、SimpleVLN、ReInsVLN、Navigation Heads、AdaNav、GTA、SpatialNav、VISTA（harness 与生成式两篇）、DART-VLN、R3、GroundControl、MetaNav、MemVLN、VLN-AIEP、EmergeNav、SALI（[recalled] CVPR 2025，未核）、MonoDream（AAAI 条目见于搜索未打开 [secondary]）、SkillNav（ACL 2026 条目见于搜索未打开 [secondary]）、MG-Select（第三方页标 ICLR 2026 [unverified]）、ImagineNav 与 NWM（会议页见于搜索未打开 [secondary]）。本文对这些一律写"venue 未确认"或标注来源性质。

**RxR-CE 回合数不一致。** MemoryVLN 与 Route2Step 称 val-unseen 3,669 回合（Route2Step 另排除 99 条无有限测地路径）、MapNav 用 1,517、GC-VLN 用 11,006；划分约定未调和，RxR-CE 数字的跨论文比较需先核对协议。

**StreamVLN 基线在各论文中的分歧。** 52.8（DecoVLN 表 1、Route2Step）、55.7（DecoVLN 表 7，RGB）、55.79（ReInsVLN）、56.4（StreamVLN 表 I）、56.9（StreamVLN 正文，被 JanusVLN 等引用）、57（2607.26148）与项目记录 56.28；±3 pp 内的跨论文比较无意义，本项目应引表 I 并注明。

**论文内部不一致。** DecoVLN SR 56.3 vs 56.1、"+2.8% SPL" vs 计算的 3.3；Progress-Think 表 3 与表 1 不符且 RxR-CE 训练数据说明自相矛盾；GTA RxR-CE 46.2 vs 42.2；MemoryVLN 57.2 vs 57.84；MapNav NE 5.92 vs 5.22、w/o-map 27.1 vs 27.3；ReInsVLN 表 V 的 61.45 vs 表 IV 的 60.74；VISTAv2 同一比较 +3.6 vs +1.6；SALI 两表数字不同；Select2Plan 百分比三处不一；AdaNav 的"20% / 11.7%"头条与绝对差 +10.7 / +6.19 不符；VISTA 生成式的"8 FPS"与 4.2 s/张不符。

**搜索预算耗尽、未能完成的追引。** MapNav、OVER-NAV、VISTA 的 cited-by 扫描（Semantic Scholar API 拒绝）；Qwen2 时代的典型攻击基准；NoMaD 放弃图像子目标生成的理由；视觉提示综述 [arXiv 2409.15310 recalled]；"Bridging the 2D-3D Gap"（CVPR 2026）内容未取到；VerNav、GroundingVLN、LookStep、WeaveTime、SparseNav、LG-VLN、DGNav、TagaVLM、HSAN、ETP-R1、VLNCL、TuKA、Robo-Cortex、EvolveNav、RPMS、MPR 仅 [abstract only]；X-Fly、VLN-NF、SE-VLN、SpaceVLN、Fast-SmartWay、Dispider、PACT-VLA 仅 [title only]；Keyframe-focused IL 与 "Shaking the foundations" 仅 [recalled]；Dropout-induced modality bias（CVPR 2024）见于搜索未读 [unverified]；2026-10-16 之后的论文未能检索。

**已覆盖而未重读的论文。** HarnessVLN、C2Nav（仅就触发/闸门细节深读）、LiveVLN、ReflectVLN、AgentVLN、Dual-Anchoring（部分）、AwareVLN、BudVLN 等在早期综述清单内的论文未逐篇重读，因此本文所有"没有任何论文报告超时/STOP 准确率"的陈述以本轮实际阅读范围为界；写论文前应对 Dual-Anchoring、AwareVLN、BudVLN、InternVLA-N1 附录做一次定向核查。

**估计与未实测项。** 第 6–8 节的墙钟小时、GPU-h、片段/s、显存共驻可行性全部为推算，4090 上的检测器延迟与 LoRA 峰值显存没有任何公开数字（Gap 17）；Navigation Heads 的基座 VLA 在一份笔记的摘录中未被捕获；GroundControl 的距离到目标是否特权未知；JanusVLN 与 NaVILA 的记忆窗口扫描是否固定检查点未知；InternVLA-N1 System-2 是否沿用 8 槽 / 32 动作的记忆格式未确认 [unverified]。

**项目侧前置条件。** B2 的训练集自标注与 HPC 阶段的训练片段都需要训练场景数据，而项目记录目前只核验了 11 个 val_unseen 场景及其标注，训练场景与轨迹是否已在本地待确认；任何微调都会破坏与发布检查点的前 32 动作一致性，三臂设计中的对照臂因此不可省略。

**本综述自身的局限。** 未运行任何新实验；对十篇论文的核实除 MemoryVLN 外都基于主页面（arXiv 摘要/HTML、CVF、ACL Anthology、Springer、BMVC、PMLR），但 CVF PDF 多未直接打开；对"新颖性"的判断以本轮检索到的文献为界，2026 年 10 月中旬后的预印本可能已有重叠工作（尤其是 ReInsVLN 之后的冻结 StreamVLN 包装）。

## 10. 参考文献（按六条线分组；标题保留原文；venue 仅列已确认者）

### 线 1：智能体式外部记忆与解耦纠错
- VISTA: A Visual Harness for Reasoning in an Interactive World — arXiv 2610.02200 — [abs](https://arxiv.org/abs/2610.02200), [HTML](https://arxiv.org/html/2610.02200v1)
- Agentic Learner with Grow-and-Refine Multimodal Semantic Memory (ViLoMem) — arXiv 2511.21678, CVPR 2026 — [abs](https://arxiv.org/abs/2511.21678), [HTML v2](https://arxiv.org/html/2511.21678v2), [CVPR 页](https://cvpr.thecvf.com/virtual/2026/poster/36737)
- Agentic Context Engineering (ACE) — arXiv 2510.04618 — [abs](https://arxiv.org/abs/2510.04618)
- DecoVLN: Decoupling Observation, Reasoning, and Correction for VLN — arXiv 2603.13133, CVPR 2026 — [abs](https://arxiv.org/abs/2603.13133), [HTML v3](https://arxiv.org/html/2603.13133v3), [CVPR 页](https://cvpr.thecvf.com/virtual/2026/poster/40151)
- DART-VLN: Test-Time Memory Decay and Anti-Loop Regularization — arXiv 2607.01043 — [HTML v4](https://arxiv.org/html/2607.01043v4), [HTML v1](https://arxiv.org/html/2607.01043v1)
- Your VLA Model Already Has Attention Heads For Path Deviation Detection (Navigation Heads) — arXiv 2603.13782 — [HTML](https://arxiv.org/html/2603.13782v1), [PDF](https://arxiv.org/pdf/2603.13782)
- ATENA: Active Test-time VLN — arXiv 2506.06630, NeurIPS 2025 — [HTML](https://arxiv.org/html/2506.06630v1), [NeurIPS 页](https://neurips.cc/virtual/2025/poster/119128)
- SC²-WM — arXiv 2608.07548, ICML 2026 — [PDF](https://arxiv.org/pdf/2608.07548v1), [PMLR](https://proceedings.mlr.press/v306/yao26u.html)
- R3: Run, Ruminate, and Regulate — arXiv 2511.14131 — [HTML](https://arxiv.org/html/2511.14131v1)
- AdaNav: Adaptive Reasoning with Uncertainty for VLN — arXiv 2509.24387 — [HTML](https://arxiv.org/html/2509.24387v1)
- NavProbe — arXiv 2609.27526 — [HTML v2](https://arxiv.org/html/2609.27526v2)
- VerNav — arXiv 2609.00920 — [abs](https://arxiv.org/abs/2609.00920)
- EVE — arXiv 2512.21430 — [HTML](https://arxiv.org/html/2512.21430v1)
- VLA-Corrector (latent vision monitor) — arXiv 2607.01804 — [abs](https://arxiv.org/abs/2607.01804)
- GroundControl — arXiv 2606.20479 — [PDF](https://arxiv.org/pdf/2606.20479)
- MetaNav: Stop Wandering — arXiv 2604.02318 — [HTML](https://arxiv.org/html/2604.02318v1)
- BrainMem — arXiv 2604.16331 — [HTML](https://arxiv.org/html/2604.16331v1)
- RPMS — arXiv 2603.17831 — [abs](https://arxiv.org/abs/2603.17831)
- Honest Lying — arXiv 2605.29463, ICML 2026 workshop — [abs](https://arxiv.org/abs/2605.29463)
- When Memory Lies — arXiv 2608.04574 — [abs](https://arxiv.org/abs/2608.04574)
- Naive Visual Memory is Not Enough (GUI agents) — arXiv 2606.14106 — [abs](https://arxiv.org/abs/2606.14106)

### 线 2：空间 / 拓扑 / 地图记忆
- MemoryVLN: From Ego-Aware Memory Representation to Cross-Context Memory Reuse in VLN — arXiv 2610.18478 — [abs](https://arxiv.org/abs/2610.18478), [alphaXiv](https://www.alphaxiv.org/abs/2610.18478)
- MemVLN: Episodic and Procedural Memory for VLN — arXiv 2607.23504 — [abs](https://arxiv.org/abs/2607.23504), [HTML](https://arxiv.org/html/2607.23504)
- MapNav — arXiv 2502.13451, ACL 2025 — [abs](https://arxiv.org/abs/2502.13451), [HTML v5](https://arxiv.org/html/2502.13451v5), [ACL Anthology](https://aclanthology.org/2025.acl-long.638)
- OVER-NAV — arXiv 2403.17334, CVPR 2024 — [abs](https://arxiv.org/abs/2403.17334), [HTML](https://arxiv.org/html/2403.17334v1), [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_OVER-NAV_Elevating_Iterative_Vision-and-Language_Navigation_with_Open-Vocabulary_Detection_and_StructurEd_CVPR_2024_paper.html)
- Iterative VLN (IVLN) — arXiv 2210.03087 — [alphaXiv](https://www.alphaxiv.org/abs/2210.03087), [IVLN-CE GitHub](https://github.com/jacobkrantz/IVLN-CE)
- MapGPT — ACL 2024 — [PDF](https://aclanthology.org/2024.acl-long.529.pdf), [arXiv 2401.07314](https://arxiv.org/html/2401.07314v3)
- GTA: One Agent to Guide Them All — arXiv 2602.15400 — [HTML](https://arxiv.org/html/2602.15400v1)
- SpatialNav — arXiv 2601.06806 — [HTML](https://arxiv.org/html/2601.06806v1)
- TopoGraph-and-VisitInfo-aware prompting — arXiv 2509.20499 — [alphaXiv](https://www.alphaxiv.org/abs/2509.20499)
- SpatialAnt — arXiv 2603.26837 — [alphaXiv](https://www.alphaxiv.org/abs/2603.26837)
- GC-VLN — arXiv 2509.10454, CoRL 2025 — [HTML](https://arxiv.org/html/2509.10454v1), [PMLR](https://proceedings.mlr.press/v305/yin25a.html)
- LG-VLN — arXiv 2609.15098 — [alphaXiv](https://www.alphaxiv.org/abs/2609.15098)
- STAMP — Sensors 2026, 26(12), 3698 — [MDPI](https://www.mdpi.com/1424-8220/26/12/3698)
- FloorPlan-VLN — arXiv 2603.17437 — [alphaXiv](https://www.alphaxiv.org/abs/2603.17437)
- BSG: Bird's-Eye-View Scene Graph for VLN — arXiv 2308.04758 — [alphaXiv](https://www.alphaxiv.org/abs/2308.04758)
- ETP-R1 — arXiv 2512.20940 — [alphaXiv](https://www.alphaxiv.org/abs/2512.20940)
- DGNav — arXiv 2601.21751 — [alphaXiv](https://www.alphaxiv.org/abs/2601.21751)
- TagaVLM — arXiv 2603.02972 — [alphaXiv](https://www.alphaxiv.org/abs/2603.02972)
- HSAN — arXiv 2606.01565 — [alphaXiv](https://www.alphaxiv.org/abs/2606.01565)
- 3D Gaussian Map with Open-Set Semantic Grouping — arXiv 2605.26500 — [alphaXiv](https://www.alphaxiv.org/abs/2605.26500)；Uncertainty-Aware Gaussian Map — arXiv 2605.26503 — [alphaXiv](https://www.alphaxiv.org/abs/2605.26503)
- CGFM-Nav — arXiv 2608.29114 — [alphaXiv](https://www.alphaxiv.org/abs/2608.29114)
- NavNuances — arXiv 2409.17313 — [HTML](https://arxiv.org/html/2409.17313v1)
- OrdinalBench — arXiv 2603.07786 — [Emergent Mind](https://www.emergentmind.com/papers/2603.07786)
- YOLO-World — CVPR 2024 — [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_YOLO-World_Real-Time_Open-Vocabulary_Object_Detection_CVPR_2024_paper.html)
- Open-vocabulary detector latencies（供应商博客，[secondary]）— [Forasoft](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/open-vocabulary-detection-grounding-dino-florence-2-rtdetr-rfdetr)

### 线 3：长程、情景、持续、想象与进度跟踪
- Towards Long-Horizon VLN: Platform, Benchmark and Method (LH-VLN / MGDM) — arXiv 2412.09082, CVPR 2025 — [abs](https://arxiv.org/abs/2412.09082), [HTML v3](https://arxiv.org/html/2412.09082v3), [PDF v3](https://arxiv.org/pdf/2412.09082v3), [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Song_Towards_Long-Horizon_Vision-Language_Navigation_Platform_Benchmark_and_Method_CVPR_2025_paper.html)
- ESceme: VLN with Episodic Scene Memory — arXiv 2303.01032, IJCV 2025 — [abs v1](https://arxiv.org/abs/2303.01032v1), [HTML v3](https://arxiv.org/html/2303.01032v3), [PDF v3](https://arxiv.org/pdf/2303.01032v3), [Springer](https://link.springer.com/article/10.1007/s11263-024-02159-8)
- Continual VLN (CVLN) — arXiv 2403.15049, BMVC 2025 — [abs](https://arxiv.org/abs/2403.15049), [HTML v3](https://arxiv.org/html/2403.15049v3), [BMVC 2025](https://bmvc2025.bmva.org/proceedings/84)
- VLN with Continual Learning (VLNCL) — arXiv 2409.02561 — [abs](https://arxiv.org/abs/2409.02561)
- M³E: Continual VLN via Mixture of Macro and Micro Experts — ICLR 2026 — [ICLR 页](https://iclr.cc/virtual/2026/poster/10007347)
- All-day Multi-scenes Lifelong VLN with Tucker Adaptation — arXiv 2603.14276 — [abs](https://arxiv.org/abs/2603.14276)
- Do Visual Imaginations Improve VLN Agents? — arXiv 2503.16394, CVPR 2025 — [abs](https://arxiv.org/abs/2503.16394), [HTML](https://arxiv.org/html/2503.16394v1), [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Perincherry_Do_Visual_Imaginations_Improve_Vision-and-Language_Navigation_Agents_CVPR_2025_paper.html)
- Progress-Think — arXiv 2511.17097, CVPR 2026 — [HTML](https://arxiv.org/html/2511.17097v1), [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Progress-Think_Semantic_Progress_Reasoning_for_Vision-and-Language_Navigation_CVPR_2026_paper.html)
- From Routes to Steps (Route2Step) — arXiv 2608.03143 — [abs](https://arxiv.org/abs/2608.03143), [HTML](https://arxiv.org/html/2608.03143v1)
- VLN-AIEP — arXiv 2610.13104 — [HTML](https://arxiv.org/html/2610.13104)
- EmergeNav — arXiv 2603.16947 — [abs](https://arxiv.org/abs/2603.16947), [HTML](https://arxiv.org/html/2603.16947)
- SparseNav — arXiv 2609.26408 — [abs](https://arxiv.org/abs/2609.26408)
- SkillNav — arXiv 2508.07642 — [abs](https://arxiv.org/abs/2508.07642)
- NavGPT-3 — arXiv 2610.10787 — [alphaXiv](https://alphaxiv.org/abs/2610.10787v1)
- VISTA: Generative Visual Imagination for VLN — arXiv 2505.07868 — [abs](https://arxiv.org/abs/2505.07868), [HTML v2](https://arxiv.org/html/2505.07868v2)
- SALI: Planning from Imagination — arXiv 2412.01857 — [HTML v2](https://arxiv.org/html/2412.01857v2)
- Memoir: Dream to Recall — arXiv 2510.08553 — [HTML](https://arxiv.org/html/2510.08553)
- MonoDream — arXiv 2508.02549 — [abs](https://arxiv.org/abs/2508.02549v4)
- LCVN: Language-Conditioned World Modeling — arXiv 2603.26741 — [abs](https://arxiv.org/abs/2603.26741)
- Navigation World Models — arXiv 2412.03572 — [abs](https://arxiv.org/abs/2412.03572)
- ImagineNav — arXiv 2410.09874 — [HTML](https://arxiv.org/html/2410.09874v1)
- SDXL 消费级 GPU 生成速度（[secondary]）— [Jarvislabs](https://jarvislabs.ai/ai-faqs/best-gpu-for-stable-diffusion), [SaladCloud](https://blog.salad.com/sdxl-benchmark/)

### 线 4：冻结策略上的训练无关推理时干预
- ReInsVLN: Revisiting Historical Evidence for Training-Free VLN — arXiv 2610.26545 — [HTML](https://arxiv.org/html/2610.26545)
- To Ask or Not to Ask? — arXiv 2411.05831, WACV 2025 — [HTML](https://arxiv.org/html/2411.05831v1), [CVF](https://openaccess.thecvf.com/content/WACV2025/html/Abraham_To_Ask_or_Not_to_Ask_Detecting_Absence_of_Information_WACV_2025_paper.html)
- ENCP: Episode-Normalized Conformal Prediction for VLN — arXiv 2609.17499 — [PDF](https://arxiv.org/pdf/2609.17499)
- CheckVLA — arXiv 2607.26789 — [PDF](https://arxiv.org/pdf/2607.26789)
- VLA-Corrector (GRU verifier) — arXiv 2609.06508 — [Pith](https://pith.science/paper/2609.06508)
- StopLoss — arXiv 2610.25525 — [HTML](https://arxiv.org/html/2610.25525)
- DiVeR — arXiv 2610.04933 — [HTML](https://arxiv.org/html/2610.04933v1)
- VLA-FAIL — arXiv 2606.21386 — [HTML](https://arxiv.org/html/2606.21386)
- MG-Select: Verifier-free Test-Time Sampling for VLA — arXiv 2510.05681 — [HTML v2](https://arxiv.org/html/2510.05681v2)
- E-TTS — arXiv 2606.27268 — [HTML](https://arxiv.org/html/2606.27268v1)
- What Frozen VLAs Already Know About Success — arXiv 2605.28527 — [alphaXiv](https://www.alphaxiv.org/abs/2605.28527)
- Embodied Agents Take Control — arXiv 2607.26148 — [HTML v3](https://arxiv.org/html/2607.26148v3), [PDF](https://arxiv.org/pdf/2607.26148)
- C2Nav — arXiv 2609.15142 — [HTML](https://arxiv.org/html/2609.15142)
- HarnessVLN — arXiv 2609.15195 — [HTML](https://arxiv.org/html/2609.15195)
- NavHarness — arXiv 2609.34276 — [alphaXiv](https://www.alphaxiv.org/abs/2609.34276)
- AgenticNav — arXiv 2606.10577 — [HTML](https://arxiv.org/html/2606.10577v1)
- VideoLLM-online — CVPR 2024, arXiv 2406.11816 — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_VideoLLM-online_Online_Video_Large_Language_Model_for_Streaming_Video_CVPR_2024_paper.pdf), [HTML](https://arxiv.org/html/2406.11816v1)
- CoDE-Stop — arXiv 2604.04930 — [HTML](https://arxiv.org/html/2604.04930v1)
- Stable Answers, Unfinished Reasoning — arXiv 2609.09989 — [HTML](https://arxiv.org/html/2609.09989v1)
- When Attention Sink Emerges in Language Models — ICLR 2025 — [PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/f1b04face60081b689ba740d39ea8f37-Paper-Conference.pdf)
- Why do LLMs attend to the first token? — COLM 2025（[secondary]）— [Lacuna](https://lacuna.tiptreesystems.com/work/why-do-llms-attend-to-the-first-token/wrk_f20fd055d7a106e70db22309b9a2d71a)
- Reading Between the Dots (filler tokens) — arXiv 2607.03502 — [HTML](https://arxiv.org/html/2607.03502)
- DATE: Dynamic Absolute Time Enhancement — arXiv 2509.09263 — [HTML](https://arxiv.org/html/2509.09263v1)
- StreamingVLM — arXiv 2510.09608, ICLR 2026 — [HTML v2](https://arxiv.org/html/2510.09608v2), [ICLR PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/6445dd88ebb9a6a3afa0b126ad87fe41-Paper-Conference.pdf)
- Don't Pause: Streaming Video-Language Synchrony — arXiv 2606.06991 — [HTML](https://arxiv.org/html/2606.06991)
- SimpleStream — arXiv 2604.02317 — [alphaXiv](https://www.alphaxiv.org/abs/2604.02317)
- PINA: Prompt Injection Attack Against Navigation Agents — arXiv 2601.13612 — [HTML](https://arxiv.org/html/2601.13612v1)
- StreamVLN — arXiv 2507.05240 — [HTML v2](https://arxiv.org/html/2507.05240v2), [GitHub](https://github.com/InternRobotics/StreamVLN)

### 线 5：向冻结模型的视觉输入注入非原生内容
- Set-of-Mark Prompting — arXiv 2310.11441 — [HTML](https://arxiv.org/html/2310.11441)
- List Items One by One (SoM-LLaVA) — arXiv 2404.16375 — [GitHub](https://github.com/zzxslp/SoM-LLaVA)
- ViP-LLaVA — arXiv 2312.00784 — [HTML](https://arxiv.org/html/2312.00784)
- Scaffold prompting — arXiv 2402.12058 — [PDF](https://arxiv.org/pdf/2402.12058)
- VLMnav — arXiv 2411.05755 — [HTML](https://arxiv.org/html/2411.05755v1)
- PIGEON — arXiv 2511.13207 — [PDF](https://arxiv.org/pdf/2511.13207)
- EgoPathBench — arXiv 2609.16610 — [alphaXiv](https://www.alphaxiv.org/abs/2609.16610)
- Same Answer, Different Representations — arXiv 2602.06652 — [PDF](https://arxiv.org/pdf/2602.06652)
- TraceVLA — arXiv 2412.10345 — [PDF](https://arxiv.org/pdf/2412.10345)
- Magma — arXiv 2502.13130 — [HTML](https://arxiv.org/html/2502.13130v1)
- Vision-LLMs Can Fool Themselves with Self-Generated Typographic Attacks — arXiv 2402.00626 — [HTML v3](https://arxiv.org/html/2402.00626v3)
- SCAM — arXiv 2504.04893 — [HTML v7](https://arxiv.org/html/2504.04893v7)
- CHAI: Command Hijacking against embodied AI — arXiv 2510.00181 — [HTML v2](https://arxiv.org/html/2510.00181v2)
- VisualTextTrap — arXiv 2604.17375 — [alphaXiv](https://www.alphaxiv.org/abs/2604.17375.md)
- When Prompts Become Pixels — arXiv 2608.04726 — [alphaXiv](https://www.alphaxiv.org/abs/2608.04726.md)
- SimpleOCR — arXiv 2602.22426 — [HTML](https://arxiv.org/html/2602.22426)
- ViNT — arXiv 2306.14846 — [ar5iv](https://ar5iv.labs.arxiv.org/html/2306.14846)
- SuSIE — arXiv 2310.10639 — [PDF](https://arxiv.org/pdf/2310.10639)
- VISTAv2: World Imagination for Indoor VLN — arXiv 2512.00041 — [abs](https://arxiv.org/abs/2512.00041), [HTML](https://arxiv.org/html/2512.00041v1)
- AstraNav-World — arXiv 2512.21714 — [PDF](https://www.arxiv.org/pdf/2512.21714)
- Schrödinger's Navigator — arXiv 2512.21201 — [PDF](https://arxiv.org/pdf/2512.21201v1)
- TopV-Nav — arXiv 2411.16425 — [HTML v2](https://arxiv.org/html/2411.16425v2)
- MapBench — arXiv 2503.14607 — [HTML](https://arxiv.org/html/2503.14607v1)
- Accuracy Without Grounding — arXiv 2607.13305 — [PDF](https://arxiv.org/pdf/2607.13305)
- TemRobBench — arXiv 2505.14405, ACL 2025 — [HTML](https://arxiv.org/html/2505.14405v1)
- What Happens When / VECTOR — arXiv 2512.08979 — [PDF](https://arxiv.org/pdf/2512.08979)
- Causality Matters — arXiv 2508.11576 — [HTML v2](https://arxiv.org/html/2508.11576v2)
- Anchor-frame dominance / DTR — arXiv 2604.12582 — [PDF](https://arxiv.org/pdf/2604.12582)
- Pop-Up Distractions — arXiv 2605.27101 — [PDF](https://arxiv.org/pdf/2605.27101)
- In-context collapse — arXiv 2608.02830 — [PDF](https://arxiv.org/pdf/2608.02830)
- Mobility VLA — arXiv 2407.07775, CoRL 2024 — [PDF](https://arxiv.org/pdf/2407.07775)

### 线 6：SOTA 版图、报告规范与微调阶段
- NaVid — arXiv 2402.15852, RSS 2024 — [HTML v5](https://arxiv.org/html/2402.15852v5), [RSS](https://roboticsproceedings.org/rss20/p079.html)
- Uni-NaVid — arXiv 2412.06224, RSS 2025 — [PDF](https://arxiv.org/pdf/2412.06224), [RSS](https://www.roboticsproceedings.org/rss21/p013.html)
- NaVILA — arXiv 2412.04453, RSS 2025 — [PDF](https://arxiv.org/pdf/2412.04453), [RSS](https://roboticsproceedings.org/rss21/p018.html), [GitHub](https://github.com/AnjieCheng/NaVILA)
- JanusVLN — arXiv 2509.22548, ICLR 2026 — [HTML v2](https://arxiv.org/html/2509.22548v2), [ICLR 页](https://iclr.cc/virtual/2026/poster/10009466), [evaluation.py](https://github.com/MIV-XJTU/JanusVLN/blob/main/src/evaluation.py)
- NavFoM — arXiv 2509.12129, ICLR 2026 — [HTML v2](https://arxiv.org/html/2509.12129v2), [ICLR 页](https://iclr.cc/virtual/2026/poster/10007754)
- InternVLA-N1 / DualVLN — arXiv 2512.08186, ICLR 2026 — [HTML](https://arxiv.org/html/2512.08186v1), [ICLR 页](https://iclr.cc/virtual/2026/poster/10010507), [Hugging Face](https://huggingface.co/InternRobotics/InternVLA-N1/tree/main)
- NavForesee — arXiv 2512.01550, CVPR 2026 — [HTML v2](https://arxiv.org/html/2512.01550v2), [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_NavForesee_A_Unified_Vision-Language_World_Model_for_Hierarchical_Planning_and_CVPR_2026_paper.html)
- Efficient-VLN v1 / v2 — arXiv 2512.10310 — [HTML v1](https://arxiv.org/html/2512.10310v1), [HTML v2](https://arxiv.org/html/2512.10310v2)
- Dual-Anchoring — arXiv 2604.17473 — [HTML v4](https://arxiv.org/html/2604.17473v4)
- AwareVLN — arXiv 2605.22816, CVPR 2026 — [HTML](https://arxiv.org/html/2605.22816), [CVPR 页](https://cvpr.thecvf.com/virtual/2026/poster/38378)
- SimpleVLN — arXiv 2610.23203 — [alphaXiv](https://www.alphaxiv.org/abs/2610.23203)
- Goal2Pixel — arXiv 2606.01621 — [HTML](https://arxiv.org/html/2606.01621)
- BudVLN — arXiv 2602.06356 — [HTML](https://arxiv.org/html/2602.06356)
- VLN-R1 — arXiv 2506.17221 — [HTML v2](https://arxiv.org/html/2506.17221v2)
- VLN-CE 任务配置（500 步上限）— [NaVid-VLN-CE GitHub](https://github.com/jzhzhang/NaVid-VLN-CE)
- Variable History Training — arXiv 2606.16447 — [HTML](https://arxiv.org/html/2606.16447)
- MEMBOT — arXiv 2509.11225 — [HTML](https://arxiv.org/html/2509.11225v1)
- MAMMOTH — arXiv 2607.12965 — [PDF](https://arxiv.org/pdf/2607.12965)
- BPP — arXiv 2602.15010 — [HTML](https://arxiv.org/html/2602.15010v1)
- Past-Token Prediction — arXiv 2505.09561 — [HTML](https://arxiv.org/html/2505.09561v1)
- Sequence Model Imitation Learning with Unobserved Contexts — arXiv 2208.02225, NeurIPS 2022 — [HTML v3](https://arxiv.org/html/2208.02225v3)
- Fighting Copycat Agents — NeurIPS 2020 — [NeurIPS 页](https://proceedings.neurips.cc/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html)
- Causal Confusion in Imitation Learning — arXiv 1905.11979, NeurIPS 2019 — [alphaXiv](https://alphaxiv.org/abs/1905.11979)
- VTG-LLM — arXiv 2405.13382, AAAI 2025 — [HTML v3](https://arxiv.org/html/2405.13382v3)
- ProgressVLA — arXiv 2603.27670 — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/progressvla-progress-guided-diffusion-policy-for-vision-language-robotic-manipulation/)
- LLaMA-Factory 硬件需求 — [GitHub](https://github.com/hiyouga/LLaMA-Factory)
- ms-swift LLaVA-Video 最佳实践 — [文档](https://swift2x-en.readthedocs.io/en/latest/Multi-Modal/llava-video-best-practice.html)
- Qwen2-VL-7B QLoRA 显存（[secondary]）— [Kaitchup](https://kaitchup.substack.com/p/fine-tune-llama-32-vision-pixtral-qwen2-vl)
- CorrectNav — arXiv 2508.10416（已覆盖，[secondary]）— [abs](https://arxiv.org/abs/2508.10416)
