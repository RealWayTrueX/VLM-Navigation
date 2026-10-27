# 选错记忆帧、停错位置：VLN 四条脉络与五个可做的 gap

**BLUF。** 文献支持原假设的弱形式——"均匀采样留下的 8 帧记忆不是最有用的那 8 帧"——但没有任何论文直接测过强形式"帧在记忆里却没被策略用上"。弱形式的证据有三条：StreamVLN 自己的消融里"存全部帧"(SR 40.0) 反而低于"均匀采 8 帧"(45.5)；DecoVLN 只改"选哪 8 帧"（不改架构）就在同预算下 +3.6 SR；ImagineNav++ 里 122 帧全历史与无记忆的 SR 完全相同 (56.0)，而精选 22 帧达到 67.0 ([StreamVLN](https://arxiv.org/html/2507.05240v1); [DecoVLN](https://arxiv.org/html/2603.13133v3); [ImagineNav++](https://arxiv.org/html/2512.17435))。我们的 804 个失败里有 **586 个 (72.9%) 从未进入 3 m 成功圈就停下**、**341 个 (42.4%) 无法用任何运动代理解释**，这与"路线/房间级错误"而非"停止错误"为主的文献结论一致；而 **136 个入圈后停错 + 4 个入圈后超时**合计 140 个，把停止核验的 SR 上限钉死在 **+7.61 点 (56.28→63.89)**（项目仓库失败分析）。因此最值得做、且双 4090 上以冻结模型可完成的方向是：在冻结 StreamVLN 上做**推理时记忆重选**（文献中无人在冻结 VLN 检查点上做过，这是明确的空位）、做**比较式而非绝对式的停止核验**（C2Nav 证明 VLM 的绝对"我到了吗"判断会把 SR 从 31 砸到 21），以及把**检索条件化到"未解决的指令子句"**上（笔记明确找不到任何先例）。最大的隐藏风险不在算法而在控制器选择：proposal 里"冻结 Qwen2.5-VL-7B 作控制器"在 R2R-CE 上的零样本参考点只有 SR 23 / SPL 12.16（100 集子集），离 56.28 的基线差三十多点；建议把冻结 StreamVLN 当控制器、Qwen2.5-VL-7B 当核验/检索裁判（sidecar），这样所有增益都能和已有 1,839 集配对基线直接比较 ([HiMemVLN](https://arxiv.org/html/2603.14807v1))。

---

## 四条脉络：谁改进了谁、为什么

### 视觉历史记忆：从"全存"到"均匀采样"再到"按指令打分"

端到端 video-LLM VLN 的记忆设计沿着一条清晰的压缩—采样—打分路径演化。NaVid (arXiv 2402.15852, RSS 2024) 把所有历史帧都送进 LLM，当前帧 64 个 token、每个历史帧 4 个 token，外加一个"instruction-queried"token；代价是 300 步时记忆涨到 276 MB、每帧 1.2–1.5 s ([NaVid](https://arxiv.org/html/2402.15852); [MapNav](https://arxiv.org/html/2502.13451))。Uni-NaVid (2412.06224) 把它改成 64/4/1 的三级层次，并在长期记忆里合并余弦相似度 >0.95 的相邻 token，理由是"recent observations are more critical" ([Uni-NaVid](https://arxiv.org/html/2412.06224))。NaVILA (2412.04453) 走另一条路：不压缩 token，而是从历史里**均匀采样固定数量的帧（必含第一帧）**，测过 8–64 帧 ([NaVILA](https://arxiv.org/html/2412.04453))。StreamVLN (2507.05240, ICRA 2026) 直接继承 NaVILA 的采样（原文："a simple fixed-number sampling strategy following [5]"），加上 8 轮对话的滑窗 KV cache 和训练无关的体素剪枝；每轮 4 个动作，所以"32"指的是动作数而非帧数 ([StreamVLN v2](https://arxiv.org/html/2507.05240v2); [StreamVLN v1](https://arxiv.org/html/2507.05240v1))。项目仓库里 adapter 的实现——每 32 步重置 KV、以 stride = current_step//8 从全部历史中均匀取 8 帧、与指令无关——和论文描述一致（项目仓库验证）。

StreamVLN 之后分成三支。第一支保留均匀采样但改效率：Efficient-VLN (2512.10310) 缓存未旋转 KV 到 CPU、只重载采样段，并报告"训练均匀/测试均匀"73.2 SR 优于"训练均匀/测试滑窗"72.2——即**推理时换采样器只掉 1.0 SR**；PROSPECT (2603.03739) 把 8 个均匀关键帧各压成 1 个 token ([Efficient-VLN](https://arxiv.org/html/2512.10310); [PROSPECT](https://arxiv.org/html/2603.03739))。第二支改成隐式 KV 记忆：JanusVLN (2509.22548) 用前 8 帧作 attention sink + 48 帧 FIFO 的双 KV（语义 + VGGT 几何），去掉两种记忆 SR 从 52.8 跌到 24.8 ([JanusVLN](https://arxiv.org/html/2509.22548))。第三支才开始质疑"均匀"本身：VLN-R1 (2506.17221) 指出"uniform sampling weights all past frames equally"，用长短双步长；NavFoM (2509.12129) 用遗忘曲线做预算感知采样，在 RxR 上 B=1024 时 SR 62.5 vs 均匀 59.7；DecoVLN (2603.13133, 自称投 CVPR 2026) 第一次点名 StreamVLN "the underlying uniform sampling strategy ignores the relevance of the images to the navigation task"，用指令相关度 − 视觉冗余 − 时间冗余的综合分在线选 K=8 帧，基线均匀 47.3 SR → +AMR 50.9（+3.6）；K 从 8 增到 12 不再有收益 (50.7) ([VLN-R1](https://arxiv.org/html/2506.17221); [NavFoM](https://arxiv.org/html/2509.12129); [DecoVLN](https://arxiv.org/html/2603.13133v3))。AdaGeoVLN (2609.18789) 把同样的思想搬到 VGGT 的 KV 状态层面，去掉指令相关项 SR 从 55.7 降到 54.2 ([AdaGeoVLN](https://arxiv.org/html/2609.18789))。

与上述"训练进策略"的路线平行，还有一条**显式检索记忆**线，面向冻结 VLM：3D-Mem (2411.17735, CVPR 2025) 第一个把挑出的历史 RGB 快照喂给冻结 GPT-4o，但筛选靠文本类别预过滤，且自报"VLM sometimes selects the wrong snapshot"；ImagineNav++ (2512.17435) 用 DINOv2 相邻帧相似度分段取关键帧；CMMR-VLN (2603.07997) 第一次做指令融合的 CLIP+FAISS 嵌入检索，但只取 top-1 并转成文字规则，因为"without explicit rules the LLM largely ignores retrieved experiences"；HAM-VLN (2607.29600) 用子目标条件的 relevance+recency+salience 打分从地点—物体图里检索；EvoMemNav (2606.03509) 保留原始视图作一等记忆，但选择靠房间分桶 + VLM 排序，并把无分桶的变体称作"naive top-K"（57.2 vs 有分桶 60.8，低 3.6 点，GOAT 子集）([3D-Mem](https://arxiv.org/html/2411.17735v2); [ImagineNav++](https://arxiv.org/html/2512.17435); [CMMR-VLN](https://arxiv.org/html/2603.07997v1); [HAM-VLN](https://arxiv.org/html/2607.29600); [EvoMemNav](https://arxiv.org/html/2606.03509v1))。笔记的结论是：**没有任何一篇论文把检索条件化在"指令中尚未解决的那个条件"上**；最接近的是 UniGoal 用未匹配的目标子图驱动探索、Mem2Ego 只在全景图里看不到合适标记时才查地标、CLOSER-VLN（空中导航）在核验失败时才触发检索 ([UniGoal](https://arxiv.org/html/2503.10630v1); [Mem2Ego](https://arxiv.org/abs/2502.14254v2); [CLOSER-VLN](https://arxiv.org/abs/2606.28397))。

更早的离散 VLN 谱系（HAMT 全历史层次 Transformer → DUET 拓扑图 → GridMM 网格记忆 → BEVBert → ETPNav 把拓扑记忆带入 VLN-CE）只在摘要层面被核对；**注意两份笔记给 HAMT 的 arXiv ID 不一致（2110.13309 与 2110.13041），均未在本次核实，引用前需查证** ([DUET](https://arxiv.org/abs/2202.11742); [GridMM](https://arxiv.org/abs/2307.12907); [ETPNav](https://arxiv.org/pdf/2304.03047))。

| 年代 | 节点 (arXiv) | 记忆形式 | 选择规则 | 是否指令感知 | R2R-CE val-unseen SR/SPL |
|---|---|---|---|---|---|
| 2024 | NaVid (2402.15852) | 全部帧, 4 tok/帧 | 无 | 仅 1 个 queried token | 37.4 / 35.9 |
| 2024 | Uni-NaVid (2412.06224) | 64/4/1 层次 | 相似 token 合并 τ=0.95 | 否 | 47.0 / 42.7 (†, 引自 StreamVLN 表) |
| 2024 | NaVILA (2412.04453) | 均匀采样 t 帧含首帧 | 均匀 | 否 | 54.0 / 49.0 (†) |
| 2025 | StreamVLN (2507.05240) | 8 轮滑窗 + 8 均匀记忆帧 ×196 tok | 均匀 + 体素剪枝 | 否 | 56.9 / 51.9 (†); GitHub v1-3 ckpt 56.4 / 50.2 |
| 2025 | NavFoM (2509.12129) | 预算内遗忘曲线 | 近因加权 | 否 | 56.2 / 51.2 (单目) |
| 2025 | JanusVLN (2509.22548) | sink 8 + FIFO 48 的 KV | 时间 | 否 | 60.5 / 56.8 (†) |
| 2025 | Efficient-VLN (2512.10310) | 16 帧均匀, KV 离线缓存 | 均匀 | 否 | 73.2 / 65.0 (Qwen3-VL-8B, H200) |
| 2026 | DecoVLN (2603.13133) | K=8 记忆 + 最近 4 帧 | 指令相关 − 冗余 | 是（全局指令） | 56.3 / 50.5 |
| 2026 | AdaGeoVLN (2609.18789) | VGGT KV 按层 TopK | 指令 + 置信 + 新奇 | 是 | 55.7 / 51.4 |

表中数字均来自各论文 HTML 或 StreamVLN Table I（† = 用了额外数据）([StreamVLN v1 Table I](https://arxiv.org/html/2507.05240v1))。

### 关键帧/查询感知选择：视频 LLM 社区已给出可移植的配方，教训是"只按相关度取 top-k 会输给均匀"

2025–2026 年面向**冻结** 7B 视频 LLM 的训练无关帧选择形成了统一配方：候选帧 ~1 fps，用冻结双编码器（CLIP/SigLIP/BLIP-ITM）对查询打分，再用带覆盖/多样性约束的规则把分数变成子集——AKS 的递归分桶 (2502.21271, CVPR 2025)、BOLT 的逆变换采样 (2503.21483, CVPR 2025)、Q-Frame 的 Gumbel-Max (2506.22139, ICCV 2025)、MDP3 的条件 DPP (2501.02885, ICCV 2025)、VisualRouter 的"一半均匀 + 一半相关"(2607.28463) ([AKS](https://arxiv.org/pdf/2502.21271v1); [BOLT](https://arxiv.org/html/2503.21483v1); [Q-Frame](https://arxiv.org/html/2506.22139v2); [MDP3](https://arxiv.org/html/2501.02885v1); [VisualRouter](https://arxiv.org/pdf/2607.28463))。同预算下对均匀的增益通常 Video-MME +2–6、LongVideoBench +3–8、MLVU +4–12，而且**预算越小增益越大**（BOLT 的 MLVU 增益 8 帧时 +4.5、32 帧时 +3.6；Frame-Voyager 明确说增益随帧数增加而收窄），这对只能喂 8 帧记忆的导航策略是利好 ([BOLT](https://arxiv.org/html/2503.21483v1); [Frame-Voyager](https://proceedings.iclr.cc/paper_files/paper/2025/file/d18d208fa9c333483e5724ade7beff0f-Paper-Conference.pdf))。

最该记住的反面证据是：**纯相关度 top-k 常常不如均匀**。AKS 的 TOP 变体在 VideoMME 上 63.7 < 均匀 64.4；DAFS 的对照里 SigLIP2 top-k 57.0 < 均匀 61.1；"Frame Sampling Strategies Matter"基准发现对 2–3B 模型均匀 FPS 在 VideoMME 上对每个模型都是最好的，自适应采样器慢 3–5 倍 ([AKS](https://arxiv.org/pdf/2502.21271v1); [DAFS](https://arxiv.org/pdf/2607.15689); [arXiv 2509.14769](https://arxiv.org/pdf/2509.14769))。原因是 top-k 挑出近重复帧并漏掉多时刻证据（BOLT 原话 "tends to pick visually similar, redundant frames"）。这与 DecoVLN 在导航里把"视觉冗余 + 时间冗余"作为负项、EvoMemNav 的"naive top-K 低 3.6 点"互相印证。计算上，若每帧嵌入已缓存，BOLT 的 ITS 只需 0.003 s，DAFS 报告 CLIP 选择 0.02 s；真正的开销是每个候选帧一次编码器前向（BOLT：CLIP 1.21 s vs VLM 1.32 s，16 帧，A100）([BOLT](https://arxiv.org/html/2503.21483v1); [DAFS](https://arxiv.org/pdf/2607.15689))。在导航闭环里每帧只需编码一次，所以每步选择是 O(N) 点积加毫秒级子集构造。流式记忆方面只有 ReKV (2503.00540, ICLR 2025) 同时做到训练无关和问答时查询感知（SigLIP 或 LLM 自身注意力键检索 KV），对冻结 LLaVA-OV-7B 在第一人称 RVS-Ego 上 +7.5，代价是 7B 模型 KV 每小时涨 18.8 GB ([ReKV](https://arxiv.org/html/2503.00540v1))。笔记明确指出：**没有任何论文把这类查询感知选择用在冻结 video-LLM 导航策略的每一步决策上**，也没有论文报告闭环机器人策略里查询感知选择的每步开销。

### 停止与目标验证：OSR–SR 差距稳定在 7–12 点，核验器只收回其中三分之一到一半

停止问题的谱系从 2019 年的进度监控开始：Self-Monitoring (1901.03035) 学辅助进度估计 +8% SR，Regretful Agent (1903.01602) 用进度差决定回滚，FAST (1903.02547) 发现扩展 40 个节点后智能体 >90% 的时候到过真目标却"cannot recognize it as the final destination" ([Self-Monitoring](https://ar5iv.labs.arxiv.org/html/1901.03035); [Regretful](https://ar5iv.labs.arxiv.org/html/1903.01602); [FAST](https://ar5iv.labs.arxiv.org/html/1903.02547))。Learning to Stop (2009.13112) 第一次把 STOP 拆成独立策略模块 ([L2Stop](https://arxiv.org/abs/2009.13112))。Mind the Gap (2308.03244, ACM MM 2023) 是唯一在**冻结**预训练策略上加事后目标选择器的工作，离散 R2R 上 +2–4 SR，但自认"the destination may not appear in the given trajectories. In this case, our model fails as well" ([Mind the Gap](https://ar5iv.labs.arxiv.org/html/2308.03244))。

VLN-CE 上没有任何论文发布完整 val-unseen 的"x% 失败是停止错误"分类；通行代理是 OSR–SR 差距：ETPNav 7.5 点、StreamVLN 型 BudVLN 基线 7.3 点、HarnessVLN 11.9 点，约占失败的 1/6 到 1/3 ([ETPNav](https://arxiv.org/pdf/2304.03047); [BudVLN](https://arxiv.org/html/2602.06356v1); [HarnessVLN](https://arxiv.org/html/2609.15195))。**我们的 140/1,839 = 7.61 点与此完全吻合**，说明基线复现没有系统偏差。2026 年的训练无关 LLM 框架把核验做成了显式闸门：HarnessVLN 要求语义 ∧ 几何 ∧ 进度三个条件同时满足，R2R-CE-100 上 +4.0 SR 但 HM3D-OVON 上 SPL −1.2；C2Nav (2609.15142) 的"look-back"把当前视图和一张先前访问过的帧做交换顺序的比较，不一致就弃权，去掉它 −2 SR；**把角色反转成让 VLM 直接给绝对"到达"判断，SR 从 31.0 崩到 21.0、SPL 从 16.7 到 9.7**；Three-Step Nav 用文本回放做 look-backward 审计，去掉 −6 SR ([HarnessVLN](https://arxiv.org/html/2609.15195); [C2Nav](https://arxiv.org/html/2609.15142v1); [Three-Step Nav](https://arxiv.org/html/2604.26946v1))。训练式方法的信号更强但不可迁移：AwareVLN (2605.22816, CVPR 2026) 去掉"stopping-error"推理数据 SR −5.4，但 SPL 反而更高 (57.5 vs 55.1)；去掉"subtask-completion"数据 −13.1，是最大的消融；Dual-Anchoring (2604.17473) 命名了"Progress Drift"和"Memory Drift"，在 StreamVLN 上 +8.7 SR ([AwareVLN](https://en.papernotes.org/CVPR2026/robotics/awarevln_reasoning_with_self-awareness_for_vision-language_navigation/) — 第三方页面; [Dual-Anchoring](https://www.alphaxiv.org/abs/2604.17473) — 第三方页面)。两条跨论文的规律值得写进设计：子目标跟踪消融一致大于停止核验消融（支持"多数失败是路线/进度失败"）；核验器加上去后 SPL 下降或 OSR–SR 差距上升是过保守停止的签名（HarnessVLN、Safe-VLN 的 SPL −1.2、AwareVLN），但没有论文把它标为"false STOP"。笔记的空位陈述很明确：**没有工作把停止核验器栓在冻结的训练式 VLN-CE 策略（ETPNav/NaVid/StreamVLN）上并报告完整 R2R-CE val-unseen 的 SR/SPL，也没有论文报告加核验器前后的 false-STOP 率**。最接近的 REALM (2607.03792) 在上游策略 STOP 之后接管，但只报告 REVERIE-AIM 的定位指标；LiveVLN (2604.19536) 是冻结 StreamVLN 上的运行时包装器，但不做停止核验（StreamVLN† 56.4→57.2）([REALM](https://arxiv.org/html/2607.03792); [LiveVLN](https://arxiv.org/html/2604.19536))。

### JEPA/世界模型：用于规划和写入门控，从未用于 VLN-CE 的记忆检索或停止核验

世界模型在 VLN-CE 的作用一直是"给候选路点打分"，STOP 只是又一个被打分的节点：HNR (2404.01943, CVPR 2024) 用 NeRF 前瞻把 ETPNav 从 57 提到 61 SR，"a learned 'stop' node connects to all other nodes"；NavMorph (2506.23468, ICCV 2025) 用 RSSM 在 CLIP 特征上前滚，"does not describe any stop or termination decision"；NavForesee (2512.01550, CVPR 2026) 让 Qwen2.5-VL-3B 预测 depth/DINOv2/SAM 潜变量，R2R-CE 66.2/59.7，但要 64 张 H20 训练 ([HNR](https://arxiv.org/html/2404.01943v1); [NavMorph](https://arxiv.org/html/2506.23468v2); [NavForesee](https://arxiv.org/pdf/2512.01550))。JEPA 家族本身：V-JEPA 2 (2506.09985) 提供 ViT-L 300M / ViT-H 600M / ViT-g 1B 编码器（tubelet 2×16×16），V-JEPA 2-AC 的 CEM 规划在单张 RTX 4090 上**每个动作 16 s**；V-JEPA 2.1 (2603.14482) 改为稠密预测损失，发布 384 px 的 ViT-B 80M / ViT-L 300M / ViT-g 1B / ViT-G 2B，并报告 TartanDrive 导航 5.687 ATE、规划比 NWM 快 10×；**两者都没有官方推理 VRAM 数字** ([V-JEPA 2](https://arxiv.org/pdf/2506.09985); [V-JEPA 2.1](https://arxiv.org/html/2603.14482); [vjepa2 README](https://cdn.jsdelivr.net/gh/facebookresearch/vjepa2@main/README.md))。

把 JEPA 用于导航的只有两处，且都是户外目标条件规划而非 R2R-CE：PiJEPA (2603.25981) 用 JEPA 式潜变量世界模型做 MPPI 代价，发现冻结 V-JEPA 2 ViT-L 比 DINOv2 ViT-S 强（尺寸不对等）；V-JEPA 2.1 的 TartanDrive 结果 ([PiJEPA](https://arxiv.org/html/2603.25981))。唯一把 V-JEPA 2 放进机器人记忆流水线的是 "Worth Remembering" (2606.03787)，但它**只用 V-JEPA 2 潜空间算 surprise 决定存不存**，检索索引用的是 PE-Core-L14 文本—图像嵌入，而且"contains no comparison of V-JEPA-2 against DINOv2, CLIP, SigLIP" ([Worth Remembering](https://arxiv.org/html/2606.03787v3))。笔记的推断：V-JEPA 是纯视觉、预测式而非对比式，文本查询无法直接嵌入其空间，这可能就是没人拿它做目标条件索引的原因——这是推断，不是报告的发现。关于"检索这个房间更早的视图"，有证据的基线是 DINOv2：AnyLoc 在室内 Baidu Mall 上 DINOv2-VLAD R@1 75.2 vs CLIP-CLS 56.0，且中间层优于末层；SelaVPR 用 53M 适配器参数在单张 RTX 3090 上 0.3 h/epoch 适配冻结 DINOv2 ViT-L ([AnyLoc](https://arxiv.org/pdf/2308.00688); [SelaVPR](https://arxiv.org/pdf/2402.14505))。导航内部唯一的编码器消融是 JanusVLN：加 DINOv2 (47.5) 或 SigLIP 2 (47.9) 都不如预训练 VGGT (52.8)，JEPA 未测 ([JanusVLN](https://arxiv.org/html/2509.22548v1))。结论：**没有任何来源在 VPR、MP3D/HM3D 视图重识别或回环上评测过 V-JEPA 2/2.1**，这个空位小而干净。

---

## 原假设核验：文献支持"选错帧"，但没人直接测过"帧在却没用"

把原假设拆成两层。第一层"均匀选出来的记忆帧不是最有用的"在文献中成立且证据来自三个独立角度：(i) StreamVLN 自己的 Table 4，记忆 2→4→8 帧 SR 37.3→38.9→45.5 单调上升，但"all frames"反而掉到 40.0——更多历史不但没用还有害 ([StreamVLN v1](https://arxiv.org/html/2507.05240v1))；(ii) DecoVLN 不改架构只改选帧规则 +3.6 SR，且 K=12 不优于 K=8，说明瓶颈在"哪 8 帧"不在"多少帧" ([DecoVLN](https://arxiv.org/html/2603.13133v3))；(iii) ImagineNav++ 的 122 帧全历史 = 无记忆 (56.0)，22 帧精选 = 67.0 ([ImagineNav++](https://arxiv.org/html/2512.17435))。反面证据是 Efficient-VLN：全历史均匀覆盖 (73.2) 优于仅近期滑窗 (72.2)，所以"近因"不是答案，"覆盖"仍然必要 ([Efficient-VLN](https://arxiv.org/html/2512.10310))。

第二层"帧在队列里但策略没用上"在文献中**没有被直接测量**。笔记里找不到任何对冻结 VLN 检查点做推理时反事实（记忆置零、打乱、换成别的 episode 的帧）的工作；所有记忆消融（StreamVLN、JanusVLN、DecoVLN）都是重训变体。间接证据指向"用不上"确实发生：CMMR-VLN 发现不转成显式规则时"the LLM largely ignores retrieved experiences"；3D-Mem 报告"VLM sometimes selects the wrong snapshot"；Dual-Anchoring 把它命名为 Memory Drift ([CMMR-VLN](https://arxiv.org/html/2603.07997v1); [3D-Mem](https://arxiv.org/html/2411.17735v2); [Dual-Anchoring](https://www.alphaxiv.org/abs/2604.17473))。所以**原假设的具体表现在文献里是"选择与指令无关 + 模型对塞进来的记忆不敏感"两件事叠加，而不是单一的"没利用"**。

把这个结论对到我们的 804 个失败上。失败结构是 586 个从未入圈就 STOP（48 个停在 [3,4) m，538 个 ≥4 m）、78 个从未入圈超时、140 个入圈后失败；标志位显示失败集里"晚期距离回退"(≥50 步后终距差 ≥2 m) 21.0% vs 成功集 0.0%、"重访旧位置"18.2% vs 9.1%、"入圈后离开"17.2% vs 0.9%（项目仓库失败分析）。按 804 换算约 169、146、138 个（由百分比推算）。这些是 Dual-Anchoring 所谓 Progress Drift 的运动学签名，与"记忆/进度没被用上"相容，但**同样与"指令理解错误"相容**——341 个无标志失败的案例（ep 730 健身房 vs 厨房的错层分支、ep 1121 多段楼梯从未上行、ep 47 在镜子前 12 m 处停止）既可能是没检索到正确记忆，也可能是根本没正确解析指令。因此我们的数据**支持把记忆当作一等嫌疑，但不足以定罪**；定罪需要下面 Gap 1 的反事实实验，而且它便宜。

---

## 五个 gap：每个都在双 4090 上以冻结模型为主可做前期可行性实验

### Gap 1 ｜ 冻结 StreamVLN 的记忆利用度反事实诊断

**(a) 最接近的工作与没做的那一步。** StreamVLN Table 4（记忆 2/4/8/all，训练变体）、JanusVLN 的"w/o semantic / w/o spatial / w/o both"（训练变体）、DecoVLN 的 K 消融（训练变体）([StreamVLN v1](https://arxiv.org/html/2507.05240v1); [JanusVLN](https://arxiv.org/html/2509.22548); [DecoVLN](https://arxiv.org/html/2603.13133v3))。没做的一步：在**同一个冻结检查点**上做推理时反事实——记忆置空、记忆替换为同场景其他 episode 的 8 帧、记忆替换为"oracle 关键帧"（参考路径各段中点附近的帧）——测策略对记忆内容的敏感度。这是对原假设最直接的检验，文献空白（video 笔记 KQ4 明确："No source reports a training-free frame re-selection result on a frozen NaVid/NaVILA/StreamVLN checkpoint"）。

**(b) 804 分析的支持。** 若记忆置空后 SR 几乎不变（StreamVLN 自己的"all frames"只比 8 帧低 5.5 点、比 2 帧高 2.7 点，暗示敏感度不高），则"帧在却没用"成立，Gap 2/4 的上限会被这个数字直接给出；若 oracle 关键帧能把 586 个从未入圈的失败显著转成入圈，则说明记忆内容是瓶颈而非指令解析。两种结果都有信息量。该实验不直接针对 136 个停止错误。

**(c) 最小可行实验。** 四个配置共用冻结 StreamVLN v1-3 检查点、相同种子、相同 32 步会话边界：A 复现基线（均匀 stride）、B 记忆置空、C 记忆打乱（跨 episode 同场景帧）、D oracle 关键帧（用 R2R-CE 参考路径的几何分段挑帧，仅作上限，需明确标注为 oracle）。按 1,839 集配对比较，报告 SR/SPL/OSR、804 失败的五类迁移矩阵（never-entered → entered 等）、以及按 11 个场景的 bootstrap 区间。先在开发子集（如 3 个场景）上跑 A/B/D，确认差异方向后再全集。

**(d) 计算与风险。** 基线全集 6.54 h（2 GPU，已验证）；B/C 不增加任何计算，D 多一次离线几何挑帧。四个配置 ≈ 26 h 墙钟（推算）。风险：StreamVLN 的 `num_history` 曾在官方评测里被漏传且"significantly affected performance"，所以 adapter 对记忆接口的任何改动都要先用 A 复现 56.28 再动 ([StreamVLN GitHub](https://github.com/InternRobotics/StreamVLN))。显存无新增。

**(e) 新颖性与投稿风险。** 单独不够 CVPR 主会——它是分析，不是方法；但它是所有后续方法论文里审稿人会要的"motivation table"，并且可作为"Diagnosing memory use in video-LLM VLN"的 workshop 稿。最大风险是结果平淡（B≈A），但那恰好会把项目从"记忆检索"转向"停止核验"，省掉数月。

### Gap 2 ｜ 推理时指令/进度感知的记忆重选（替换 stride 均匀采样）

**(a) 最接近的工作与没做的那一步。** DecoVLN 已证明指令相关 + 多样性选 8 帧能 +3.6 SR，但**重训了** LLaVA-Video-7B（600 GPU-h），且查询是全局指令嵌入而非当前子指令；AdaGeoVLN 同理（8×H100 100 h）；Efficient-VLN 证明推理时换采样器只损 1.0 SR 但没报告任何采样器带来增益；AKS/BOLT/MDP3/VisualRouter 提供了冻结 VLM 上的训练无关配方但从未进导航闭环 ([DecoVLN](https://arxiv.org/html/2603.13133v3); [AdaGeoVLN](https://arxiv.org/html/2609.18789); [Efficient-VLN](https://arxiv.org/html/2512.10310); [AKS](https://arxiv.org/pdf/2502.21271v1); [VisualRouter](https://arxiv.org/pdf/2607.28463))。没做的两步：训练无关地插到冻结 VLN 策略上；查询条件化到"当前进度/未解决子指令"而非全局指令（video 笔记 KQ3 gap："No paper was found that proposes selecting history frames conditioned on navigation progress / current sub-instruction inside an end-to-end video-LLM policy"）。

**(b) 804 分析的支持。** 这是针对失败主体的 gap：586 个从未入圈 + 78 个超时 = 664 个 (82.6%) 发生在到达之前，停止核验帮不了它们；"重访"18.2% vs 9.1% 和"晚期回退"21.0% vs 0.0% 是记忆/进度失效的签名；ep 730（错层/错分支）和 ep 1121（多段楼梯）是"该回看早期帧却没回看"的典型。不支持的一面：StreamVLN 训练时见到的就是均匀采样，推理时换分布可能让它更糟（Efficient-VLN 的 −1.0 是在"训练均匀"上测的，和我们情况一致，所以代价大概率可控但不为零）；341 个无标志失败里有多少是指令解析而非记忆问题，Gap 1 之前不知道。

**(c) 最小可行实验。** 同预算 8 帧、同冻结策略、只改会话边界处的选帧函数：U 均匀（基线）、R 仅近因、T 指令相关度 top-8（预期失败，作为对照，因为 AKS/DAFS 都显示它会输给均匀）、H 半均匀 + 半相关（VisualRouter 配方，最简单的覆盖保全）、P 进度条件：把指令拆成子句，用当前子句（由 Qwen2.5-VL-7B 在 GPU1 上每 32 步判定一次）作查询，再加近重复抑制（StreamVLN 已有体素剪枝，或 TimeChat-Online 式相邻帧余弦）。打分编码器先用 SigLIP（文本查询能直接嵌入），DINOv2/V-JEPA 留给 Gap 5。指标：SR/SPL/OSR、按失败类迁移、每会话选帧与参考路径段的重合率（离线可算）、每步延迟。配对比较，11 场景级不确定度。

**(d) 计算与风险。** 每帧一次 SigLIP 前向（毫秒级，可在 GPU1 上与 Habitat 共存）、每 32 步一次 O(N) 打分 + 子集构造（BOLT ITS 0.003 s）；预计全集时长 ≈ 6.54 h × (1 + <5%)，五个配置 ≈ 35 h（推算）。P 配置多一次 7B VLM 调用/32 步，按 Dynam3D 级 4090 延迟 0.65 s/步估计每集 +1–3 s，可忽略 ([Dynam3D](https://arxiv.org/html/2505.11383v1))。显存：StreamVLN 的 KV "2K tokens ≈ 5 GB"是唯一公开数字，我们的基线已证明 8 帧 ×196 token 在 24 GB 内可跑，只要不增加帧数就不会触顶。风险：训练/推理分布错配、T 配置几乎必然为负、增益可能小于场景级噪声（11 个场景）。

**(e) 新颖性与投稿风险。** 中等。DecoVLN（自称投 CVPR 2026）已占"指令感知选帧"的方法名分，审稿人会问"为何不重训"。能区分的点是：训练无关 + 可插拔 + 进度条件 + 在 ≥2 个冻结检查点上复现（InternVLA-N1 在 4090 上占 20 GB，是现成的第二个检查点）([InternVLA-N1](https://arxiv.org/html/2512.08186v1))，以及用 804 失败分类做细粒度归因。若只在 StreamVLN 上 +1–2 点，CVPR 主会风险高；若配合 Gap 4 成为系统的一部分则安全。

### Gap 3 ｜ 冻结策略上的比较式停止核验与 false-STOP 核算

**(a) 最接近的工作与没做的那一步。** Mind the Gap（冻结策略 +2–4 SR，但离散 R2R，且目标必须在已走轨迹里）；HarnessVLN（三合一闸门，+4.0，100 集，GPT-5.5）；C2Nav（look-back 比较 + 弃权，Qwen3-VL-8B，100 集；绝对判断 31→21 的崩溃）；REALM（上游 STOP 后接管，仅定位指标）；LiveVLN（冻结 StreamVLN 包装器，不做核验）；BudVLN 定义了"premature stop"(>3 m) 与"forced stop"两类但要 LoRA ([Mind the Gap](https://ar5iv.labs.arxiv.org/html/2308.03244); [HarnessVLN](https://arxiv.org/html/2609.15195); [C2Nav](https://arxiv.org/html/2609.15142v1); [REALM](https://arxiv.org/html/2607.03792); [LiveVLN](https://arxiv.org/html/2604.19536); [BudVLN](https://arxiv.org/html/2602.06356v1))。没做的一步（stopping 笔记 KQ2 gap 原文）："No work found that bolts a stop verifier onto a frozen trained VLN-CE policy and reports SR/SPL on full R2R-CE val-unseen"，也"No paper reports a false-STOP rate before/after adding a checker"。

**(b) 804 分析的支持。** 最硬的支持：136 个入圈后停错（16.9%）+ 4 个入圈后超时，hindsight oracle 上限 +7.61 点；ep 211 在第 43–52 步处于圈内却输出 forward, forward, STOP 离开。最硬的不支持：这个上限是硬天花板，文献里核验器只收回 OSR–SR 差距的 1/3–1/2，折算到我们约 +2.5 到 +4 点；另外 538 个在 ≥4 m 处 STOP 的失败，核验器若拒绝它们只会把"停错"换成"游荡/超时"，SPL 会掉（HarnessVLN HM3D SPL −1.2、Safe-VLN SPL −1.2）。还要注意 48 个停在 [3,4) m 的近失，核验器若能输出"再靠近"而非"拒绝"，这部分可能可救，但文献无先例。

**(c) 最小可行实验。** 核验器 = 冻结 Qwen2.5-VL-7B 放在 GPU1，仅在 StreamVLN 输出 STOP 时被调用（稀疏调用）。四个配置：N 无核验（基线）、A 绝对判断（"你到目标了吗？"，预期按 C2Nav 会有害，作对照）、C 比较式：把当前帧与记忆中 2 帧（先用最近 2 帧）并列、交换顺序两次问"哪张更像指令的终点"，不一致则弃权、L 检查表式：先把指令拆为条件 (Supported/Contradicted/Unknown)，仅当所有必需条件 Supported 且当前视图支持到达才接受。拒绝后的策略固定为"继续执行 k 个动作后再允许 STOP"（k 作为超参，先取 8）。指标：SR、SPL、incorrect-STOP 率（>3 m 处的 STOP 数）、入圈后离开数、136 类的转化数、以及**在 1,035 个成功 episode 上的误拒率**（配对，这是文献从未报告的数字）。

**(d) 计算与风险。** 每集核验调用约 1–3 次，每次 3 张图 ≈ 0.8–4k 视觉 token（Qwen2.5-VL 推荐 256–1,280 token/图），按 4090 上 7B 级 0.7–1.5 s/次估计每集 +2–5 s，全集 ≈ 7–8 h（推算，含 1,839 × 平均 2 次）。显存：Qwen2.5-VL-7B bf16 权重约 17 GB（第三方估计，非实测），加 3 图 KV 按 GQA 推算 <1 GB，24 GB 内可行但需实测；需开 flash_attention_2 并限制 max_pixels ([HF Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct); [llmrun.dev 估计](https://llmrun.dev/model/qwen-qwen2-5-vl-7b-instruct))。风险：StreamVLN 的 KV 在 GPU0 上不能被核验器打断（两卡分工正好规避）；核验器只看单目 RGB，"入圈"对它不可见，所以误拒率可能高；若 A 配置真的有害，整个方向成败取决于比较式/检查表式设计。

**(e) 新颖性与投稿风险。** 方法新颖性中等，但**实验空位是实的**：完整 1,839 集、冻结训练式策略、false-STOP 与误拒率同时核算，这在文献里没有。投稿风险在于增益封顶：若最终只有 +2–3 点，单独投 CVPR 主会偏弱，但作为 Gap 4 系统里"核验"组件的消融则刚好。

### Gap 4 ｜ 以"未解决的指令条件"为查询的证据检索 + 核验（proposal 的核心）

**(a) 最接近的工作与没做的那一步。** C2Nav 的 look-back 只对比**一张**先前帧；EvoMemNav 保留多视图做 STOP 核验但在 GOAT/HM3D 做物体/图像目标而非指令跟随，且视图数与准则未公开；HAM-VLN 的检索分数是子目标条件的但是零样本智能体且"verified stop"机制未说明；Three-Step Nav 回放的是文本不是图像；UniGoal 用"未匹配子图"驱动探索；CLOSER-VLN 只在核验失败时才检索但是空中任务 ([C2Nav](https://arxiv.org/html/2609.15142v1); [EvoMemNav](https://arxiv.org/html/2606.03509v1); [HAM-VLN](https://arxiv.org/html/2607.29600); [Three-Step Nav](https://arxiv.org/html/2604.26946v1); [UniGoal](https://arxiv.org/html/2503.10630v1); [CLOSER-VLN](https://arxiv.org/abs/2606.28397))。两份笔记各自独立地得出同一结论（retrieval 笔记 KQ2："none of the fetched papers conditions retrieval explicitly on unresolved instruction conditions"；stopping 笔记 KQ6："No paper retrieves past views to resolve a specific unresolved instruction condition at stop time on VLN-CE with a frozen trained policy"）。这是五个 gap 里最干净的空位。

**(b) 804 分析的支持。** 它同时覆盖两类：136 个停错（"我经过了'第二扇门'吗？"需要回看）和 341 个无标志失败里的房间/实例级错误（ep 730、ep 47 镜子）。不支持的一面：对 538 个 ≥4 m 停止的失败，检索只有在"关键帧曾被看到"时才有用——Mind the Gap 的那句限制（目标不在已走轨迹里就没救）同样适用；我们没有统计 804 个失败里有多少 episode 的轨迹曾经看到过指令地标，这是一个应补的离线统计（用参考路径几何可近似）。

**(c) 最小可行实验。** 沿用 proposal 的 2×2：{最近 2 帧, 检索 2 帧} × {无核验, 有核验}，等图像预算（当前 + 2 历史），控制器为冻结 StreamVLN，裁判为冻结 Qwen2.5-VL-7B；检索查询 = 状态为 Unknown 的条件文本（SigLIP 文本塔），候选 = 记忆库（RGB + 嵌入 + 时间戳），近重复抑制。在跑闭环之前先做**离线检索命中率**：用已有 1,839 集基线日志（若帧已落盘），以参考路径分段为地标帧代理，报告 Recall@2，这步不需要模拟器且可一天内完成。闭环指标与 Gap 3 相同，再加"检索帧被裁判引用的比例"。

**(d) 计算与风险。** 嵌入每帧一次（毫秒）；裁判调用仍稀疏（仅在 STOP 或子条件状态变更时），全集估计 8–10 h（推算）；若每步都调用裁判（0.7–1.5 s/步 × 40–80 步 × 1,839），会变成 10–30 GPU-h 即 0.5–1.5 天（jepa 笔记推算），因此**必须稀疏触发**。显存同 Gap 3。风险：文本→视觉的检索需要对比式编码器；V-JEPA 不能直接嵌入文本查询，若坚持用 JEPA 需要"以图搜图"（用当前帧或 oracle 帧作查询）或加桥接；裁判对多图输入的误判（3D-Mem 的"选错快照"）会被核验环节放大。

**(e) 新颖性与投稿风险。** 新颖性最高，CVPR 叙事最完整（诊断 → 条件化检索 → 核验 → 全集配对结果）。投稿风险：要同时击败"最近 2 帧"和"均匀 8 帧"两个便宜基线，并要证明每一环的消融都非零；若 Gap 1 显示冻结 StreamVLN 对记忆不敏感，检索到的帧只能靠裁判而非策略利用，故事要改写成"外部核验器"而非"记忆增强"。

### Gap 5 ｜ 室内视图重识别编码器基准：V-JEPA 2.1 vs DINOv2 vs SigLIP

**(a) 最接近的工作与没做的那一步。** AnyLoc（DINOv2 > CLIP，含室内，中间层最优）；SelaVPR（冻结 DINOv2 + 适配器，单 3090）；JanusVLN 的 DINOv2/SigLIP 2/VGGT 消融；PiJEPA 的 V-JEPA 2 ViT-L > DINOv2 ViT-S（尺寸不对等）；"Worth Remembering"只用 V-JEPA 2 做写入门控 ([AnyLoc](https://arxiv.org/pdf/2308.00688); [SelaVPR](https://arxiv.org/pdf/2402.14505); [JanusVLN](https://arxiv.org/html/2509.22548v1); [PiJEPA](https://arxiv.org/html/2603.25981); [Worth Remembering](https://arxiv.org/html/2606.03787v3))。没做的一步（jepa 笔记 KQ3 gap 原文）："No benchmark of V-JEPA 2 or 2.1 on any VPR dataset, on MP3D/HM3D view re-identification, or on loop-closure found"。

**(b) 804 分析的支持。** 间接：重访 18.2% vs 9.1%、入圈后离开 17.2% vs 0.9% 说明"认出这是来过的地方/这是目标附近"的能力缺失；ep 47 的镜子停止是视图相似性误判的极端案例。但这个 gap 本质是为 proposal 的 JEPA 选型提供依据，不直接减少失败数。

**(c) 最小可行实验。** 完全离线：从 11 个 val_unseen 场景的基线轨迹（或用 Habitat 额外采样）构造带位姿的帧对，正样本 = 距离 <d 且朝向差 <θ（d、θ 按 R2R-CE 成功半径 3 m 的子倍数扫描）；比较 V-JEPA 2.1 ViT-L-384 / V-JEPA 2 ViT-L-256 / DINOv2 ViT-L / SigLIP，每个编码器测末层与中间层、CLS/GeM/VLAD 聚合，报告 Recall@1/5 与跨视点鲁棒性；同时测 SigLIP 文本→图像 Recall（只有它能做）。补一个"镜面/重复纹理"难例子集。

**(d) 计算与风险。** 只要前向：V-JEPA ViT-L bf16 权重约 0.6 GB（推算），单图输入需沿时间轴重复 16 帧，16 帧 @256 为 2,048 token（推算），2.1 的 384 px 检查点更重但仍远小于 7B VLM；几万帧的嵌入在单张 4090 上是小时级（推算，无官方 VRAM 数字）([HF vjepa2 卡](https://huggingface.co/facebook/vjepa2-vitg-fpc64-384))。风险：V-JEPA 2.1 README 未列 HF 仓库，需走 torch.hub；若 JEPA 输给 DINOv2，proposal 的"JEPA 视觉记忆"标题需要改。

**(e) 新颖性与投稿风险。** 作为独立结果适合 workshop 或作为主论文的一节；它的价值在于把"为什么用 JEPA"从信念变成数据。负结果同样可发（"DINOv2 仍是室内重识别的默认选择"），但不能撑起 CVPR 主会。

---

## 推荐排序与理由（不替你做决定）

| 顺序 | Gap | 直接针对的失败 | 预计全集时长（推算） | 新颖性 | 主要风险 |
|---|---|---|---|---|---|
| 1 | G1 诊断 | 验证假设本身 | ~26 h（4 配置） | 低（分析） | 结果平淡 |
| 2 | G5 编码器基准 | 间接 | 离线，小时级 | 中 | JEPA 落败 |
| 3 | G2 记忆重选 | 664 个到达前失败 | ~35 h（5 配置） | 中 | DecoVLN 占位、分布错配 |
| 3 | G3 停止核验 | 140 个入圈后失败（上限 +7.61） | ~7–8 h/配置 | 中 | 上限硬、误拒 |
| 4 | G4 条件化检索 + 核验 | 两类兼顾 | ~8–10 h/配置 | 高 | 依赖 G2/G3 组件 |

排序理由：G1 最便宜且决定后面所有故事的走向——它是唯一能把"帧在却没用"从假设变成测量的实验；G5 可与 G1 并行在另一张卡上跑，并在动手写检索之前解决编码器选型。G2 和 G3 针对的是互不重叠的两块失败（到达前 82.6% vs 到达后 17.4%），可以在不同开发子集上并行、互不污染，这也是仓库自己建议的"一次只改一处、配对比较、场景级不确定度"的做法。G4 是 CVPR 的主叙事，但它的每个组件（选帧、裁判、检查表）都应先在 G2/G3 里单独证明非零，否则消融表撑不住。

两点与 proposal 直接冲突的建议值得你定夺。第一，控制器：零样本 Qwen2.5-VL-7B 在 R2R-CE 的已知参考点是 SR 23 / SPL 12.16（HiMemVLN，100 集），同级别 Qwen3-VL-8B 在 C2Nav 里是 31.0，CA-Nav 用 GPT-4 也只有 25.3；若 proposal 坚持它作控制器，所有增益将在 25–35 的基线上度量，无法和现有 56.28 的 1,839 集基线配对，也会让"入圈后停错 136 个"的分析失效（新控制器会有完全不同的失败分布）([HiMemVLN](https://arxiv.org/html/2603.14807v1); [C2Nav](https://arxiv.org/html/2609.15142v1); [CA-Nav](https://arxiv.org/html/2412.10137v4))。第二，JEPA 的角色：现有证据只支持它做写入门控（surprise）或世界模型代价，不支持它做文本条件检索索引；V-JEPA 2-AC 的 16 s/动作 CEM 规划在全集上意味着约 20 天（jepa 笔记推算），任何 JEPA"预测结果"检查都必须是单次前向而非采样规划。

---

## 结论

这份梳理改变了一件事：原假设应该从"记忆帧没被利用"改写成两个可测的子命题——"均匀采样选错了帧"（文献三重证据支持，且 DecoVLN 已经把方法名分占了一半）和"冻结策略对记忆内容不敏感"（文献从未测量，是我们可以用一张卡、一天时间填上的空白）。哪一个成立决定了项目是"记忆增强"还是"外部核验器"的故事，而我们的 804 失败分类恰好把两种故事各自的天花板都算出来了：到达前失败 664 个，到达后 140 个、上限 +7.61 点。

另一个隐含结论是，2026 年的 VLN 文献正在从"训练更大的记忆"转向"在冻结模型外面做选择与核验"（HarnessVLN、C2Nav、EvoMemNav、HAM-VLN 全是训练无关），但它们几乎全在 100 集子集或非 VLN-CE 基准上报告，而且控制器是 API 模型或 8B 零样本 VLM。一个在冻结**训练式**策略上、完整 1,839 集、带 false-STOP 和误拒率核算、按失败类归因的结果，本身就是这条新路线缺的那块实证基石——这比任何单一模块的 +2 点更可能成为审稿人记住的东西。
