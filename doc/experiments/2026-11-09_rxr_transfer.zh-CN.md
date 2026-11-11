# 实验：微调后的导航器及其模块在 RxR-CE 上的表现（未动用过的第二个基准）

[English](2026-11-09_rxr_transfer.md) | 简体中文

## 身份与状态

- 作者：fangming（执行与记录：Claude）
- 日期：2026-11-09 起（Asia/Dubai）
- 实验编号：`RX-B`（原版 StreamVLN）、`RX-N`（单独的 DL5 导航器，即课程报告的最终系统）、`RX-F`（DL5 导航器加三个模块，设置同 DL5-F）
- 类别：`comparison`（在 R2R-CE 上开发的方法的泛化）
- 评审状态：草稿
- 背景：本项目的每个模块和每个微调变体都是在 R2R-CE val-unseen 上选出来的，所以那里的提升偏乐观（各记录的注意事项）。RxR-CE val-unseen 用的是同样 11 个未见过的房子，但指令和路线不同、长得多，而且至今没有任何决定用到它。StreamVLN 的 README 报告原版检查点在 RxR-CE 上 SR 54.4，但没写明具体设置，所以本记录只比较在这里、同一批 episode 上跑的系统。
- 维护：方案写于 2026-11-09，早于任何 RxR 运行。每完成一步，在运行日志里加一行。中英文版本保持同步。
- 状态：方案已确定并修订（排除 99 个不可达 episode，2026-11-11）；三个系统正在运行 3,570 个有效英文 episode（第 5 版串联脚本）

## 事先确定的问题与方案

**问题。** (1) 只在 R2R-CE 训练集上做了三轮 DAgger 微调的导航器，在 RxR-CE val-unseen 上还有提升吗？(2) 三个模块在那里还能带来额外提升吗？

**Episode。** VLN-CE `RxR_VLNCE_v0` val-unseen 的 guide 标注（StreamVLN README 链接的数据包），只取英文指令（en-US 和 en-IN）：11,006 个 episode 中的 3,669 个，分布在 11 个 val-unseen 房子里。只取英文，是因为微调用的是英文 R2R 指令，镜像集成交换的也是英文的 left 和 right。`integrations/streamvln/scripts/prepare_rxr.py` 把它们转成 StreamVLN 的 Habitat 读取器能读的 R2R 格式（只保留指令文本），并从 R2R 配置派生 `configs/vln_rxr_en.yaml`，只改数据路径：传感器（640 × 480，视场角 79°）、动作（前进 0.25 m，转 15°）、500 步上限和 3 m 成功半径都不变。StreamVLN 自己的 RxR 训练轨迹就是用这套配置采集的。

**系统。** `RX-B`：原版检查点。`RX-N`：合并后的 DL5 模型。`RX-F`：DL5 模型加探针停止门（探针只在 R2R val-seen 上拟合，`probe_gate_l28_dl5_seen.npz` 及其 τ；N 16、R 1、高阈值 0.9）、碰撞恢复（escape，K 4）和镜像集成，与 DL5-F 完全相同。三者都从一个新检出（`VLM-Navigation-rxr`，补丁 v15；它与 v14 的唯一区别是一个这些运行用不到的记忆分支）和它自己的运行根目录运行；episode 种子照旧由 episode 编号决定；每个分片一块 H200、三个进程，排除故障节点。

**终点。** 主要：`RX-N` 对 `RX-B`，以及 `RX-F` 对 `RX-N`，各自在全部 3,669 个 episode 上的 ΔSR。次要：`RX-F` 对 `RX-B`；SPL、OSR、终点距离、从不停止的比例；停止门的拒绝次数和碰撞恢复的脱困次数。按 episode 配对；bootstrap 重采样 2,000 次（种子 20261028），分别按 episode 和按 11 个房子；精确 McNemar 检验；以模型输出格式错误结束的 episode 算失败。

**规则。** episode 置信区间下界大于 0 且 p < 0.05 为提升；上界小于 0 且 p < 0.05 为下降；否则为无明显差别。

**事先的预期。** `RX-N` 对 `RX-B`：不确定。DAgger 的纠正教会的是通用的纠错能力，可能迁移过去（0 到 +5 个点）；但只用短的 R2R 指令训练，也可能削弱原版模型从 RxR 学到的东西，所以也可能下降。`RX-F` 对 `RX-N`：0 到 +3 个点；RxR 路线更长，碰撞恢复可能更重要。

**注意事项。** 只有英文指令；每个系统只跑一次；RxR 官方的 nDTW 不作为终点；500 步上限可能截断长路线，对每个系统都一样。

**流程。** 先做文件预检，再用 `RX-B` 的第一个分片做试跑，测每个 episode 的耗时；试跑只用来确定分片大小，它的结果算作 `RX-B` 的一部分。然后把三个系统的所有分片作为一小时的作业提交，作业提前结束就续跑。

**事先估计的开销。** 试跑后再估计；RxR 路线约为 R2R 的两倍长，所以每个导航器的完整运行大约 15 到 20 GPU 小时，`RX-F` 再多三分之一（每次决策调用两次模型）。

**2026-11-09 16:10 修订，早于任何运行。** 上面的开销估计偏低：R2R 的分片在一块 H200、三个进程上每小时约跑 110 个 episode（记忆记录的第 9b 步：1,839 个 episode 用了 17.0 GPU 小时），而 RxR 的路线约长一倍。现在确定的规则：试跑用 1,223 个 en-US episode 分成 31 片后的第一片，跑 `RX-B`。如果按试跑的速度，全部 3,669 个英文 episode 跑完三个系统不超过 130 GPU 小时（`RX-F` 按 4/3 计），就全部运行；否则每个系统都只跑 1,223 个 en-US episode，终点也只在它们上计算。两种情况下试跑的 episode 都算作 `RX-B` 的一部分。`prepare_rxr.py` 也会写出 en-US 和 en-IN 的清单。

**演示视频，2026-11-10 在任何结果之前加入（只作展示，不是终点）。** 比较完成后，挑 6 个 en-US episode，每个系统用 `--save-video` 再跑一遍（运行 `rxdemo_b`、`rxdemo_n`、`rxdemo_f`），用 `scripts/compose_probe_videos.py` 拼成左中右三栏（`RX-B` | `RX-N` | `RX-F`），放进 `doc/demos/`，附中英文 README 和记录大小与 SHA-256 的清单；每个视频入库前完整解码一遍，并用缩略图逐个检查。按主运行的配对结果挑选：`RX-B` 失败而 `RX-N` 成功的 3 个，`RX-N` 失败而 `RX-F` 成功的 1 个，`RX-B` 成功而 `RX-N` 失败的 1 个，三者都失败的 1 个；每组里取两个被比较系统的动作最早出现分歧的 episode（最后一组比较 `RX-B` 和 `RX-N`），相同时取 episode 编号较小者。再跑一遍是新的运行：如果结果和主运行不同，视频展示的是新运行，README 会写明。

**2026-11-11 11:15 修订，早于任何比较。** 3,669 个英文 episode 中有 99 个无法评分，都在房子 oLBMNvg9in8 里：它们的终点和起点位于导航网格上不连通的两块区域，所以从重置开始，评测器算出的到终点的测地距离就是无穷大。任何系统都到不了终点，SPL 和最终距离没有定义，而且评测器遇到这样的 episode 会让该进程停止。它们是用评测器自己的指标在重置时找出来的，没有用到任何系统的输出（`rxr_reachability.py`），对所有系统一律排除。终点指标改在其余 3,570 个 episode 上计算（`rxr_en_valid.json`：en-US 1,190 个，en-IN 2,380 个）。各系统之前分片里已完成的 episode 保留；剩下的有效 episode 放进新分片运行。StreamVLN 的 README 没有说明它的 RxR 成绩怎样处理这类 episode，所以和它的 SR 54.4 的比较只是近似的。

## 可复现的设置

代码：`integrations/streamvln/scripts/prepare_rxr.py`（转换、配置、各清单；`tests/test_rxr_support.py`）和 `eval_support.py`，后者接受数据集 `RxR_VLNCE_v0_en`，有它自己的标注目录和配置。评测器使用补丁 v16（`integrations/streamvln/patches/streamvln.patch`），它按清单的数据集确定启动时要求的标注文件。运行根目录 `vln-runtime-rxr`（环境、权重、数据和 Hugging Face 缓存与其他运行根目录共享）。

## 运行日志

| 时间（2026-11-09） | 步骤 | 记录 |
| --- | --- | --- |
| 15:45 | 下载 `RxR_VLNCE_v0.zip`（363,554,335 字节）并解压 val-seen 和 val-unseen 文件；val-unseen 共 11,006 个 episode（hi-IN 3,669、te-IN 3,668、en-IN 2,446、en-US 1,223），分布在 11 个 val-unseen 房子里 | 集群文件夹 `rxr/` |
| 15:56 | 建好检出 `VLM-Navigation-rxr`（现为 b1a349c）和运行根目录 `vln-runtime-rxr`：数据、环境和权重链接到共享运行根目录；StreamVLN 从干净的 e48f6ff 克隆复制并打上补丁 v15，`bootstrap_legacy.py --check-only` 通过。`prepare_rxr.py` 写出 3,669 个英文 episode（en-US 1,223、en-IN 2,446；标注 sha256 `24e925a8…`）和 `configs/vln_rxr_en.yaml`，后者与 R2R 配置只差数据路径 | 运行根目录 `vln-runtime-rxr` |
| 16:01 | 清单加上 selection 字段后重写（b1a349c）；en-US 切成 31 个分片，每片 39–40 个 episode（`rxr_us_p01`–`p31`，共 1,223 个不重复）；第 1 片的文件预检通过（39 个 episode）；提交试跑 `rxb_us01`（作业 1563887：一块 H200、3 个 CPU、1 小时） | `rxr/preflight_rxb_us01.log` |
| 16:09 | 用 nohup 启动串联脚本 `rxr/tmp/rx_chain.sh`。RX-N 和 RX-F 的预检通过（RX-F 带模块但不带停止门，停止门在登录节点上无法检查，与 DL5-F 相同）；探针 sha256 前缀 `68353e6b692702c7`。又提交 92 个 en-US 分片（RX-B 30 个、RX-N 31 个、RX-F 31 个；RX-F 时限 1 小时 20 分）：无论子集规则走哪一支，en-US 分片每个系统都要跑，所以不等试跑。若任一系统第一个结束的分片没有完成任何 episode，脚本取消全部 RxR 作业；试跑结束后按子集规则决定；未完成的分片续跑（最多两轮）；最后做三组比较 | `rxr/logs/rx_chain.log` |
| 11-10 13:26–13:29 | 试跑 `rxb_us01`（作业 1563887）和另外 3 个 `RX-B` 分片启动后一分钟内停止，没有跑任何 episode：每个进程都报 "Derived config points to unexpected annotations"，因为评测器补丁（v15）在启动时要求 R2R 的标注文件，而文件预检不执行这项检查。串联脚本按设计取消了尚未启动的 89 个作业 | `rxr/logs/rx_chain.log`；输出移到 `outputs/failed_v15_1110` |
| 11-10 22:20–22:31 | 补丁 v16（e3f4c56）：要求的文件改为按清单的数据集确定；对 R2R 仍是原来的文件。使用前的检查：v16 能打到上游 e48f6ff 上，与 v15 只差这一处；在登录节点上，启动检查对 RxR 配置通过，对 R2R 也照旧通过；Habitat 能读入全部 3,669 个转换后的 episode，清单里的 episode 都能找到，按脚本走几步能渲染并给出全部指标（Mesa llvmpipe，不加载模型）。运行根目录从 v15 升级到 v16（`bootstrap_legacy.py --check-only` 通过）；启动第 2 版串联脚本 | `rxr/tmp/v16/`；`rxr/logs/rx_chain2.log` |
| 11-10 22:31–22:35 | 第 2 版的前 12 个 `RX-B` 分片在加载模型时停止：运行根目录的 Hugging Face 缓存里没有视觉编码器（SigLIP），因为新运行根目录的 `cache/huggingface` 是个空文件夹，而不是其他运行根目录那样指向共享缓存的链接（计算节点不能联网）。手动停止脚本并取消全部 RxR 作业；缓存改为链接；两个导航器的分词器、配置和视觉编码器在登录节点上都能离线读取 | 输出移到 `outputs/failed_cache_1110` |
| 11-10 22:35 | 第 3 版串联脚本（`rx_chain3.sh`，提交前还会离线检查模型文件）提交了全部 93 个 en-US 分片（试跑 `rxb_us01`：作业 1568697）。几分钟内就有 RxR episode 完成（前 3 个 `RX-B` 分片共 18 个，没有非法回复） | `rxr/logs/rx_chain3.log` |
| 11-10 22:35 – 11-11 01:30 | 第 3 版跑了 `RX-B` 和 `RX-N`：试跑（作业 1568697）用 470 秒完成 39/39 个 episode；到 01:30，`RX-B` 有 10 片完成、21 片进行中（1,223 个中完成 1,136 个），`RX-N` 有 9 片完成、22 片进行中（1,099 个）。最后开始的 `RX-F` 分片在启动时停止："the probe gate needs its layer in VLN_HIDDEN_STATE_LAYERS"。DL5-F 运行时设置了 `VLN_HIDDEN_STATE_LAYERS=28`（用前向钩子记录这一层，解码不变），RxR 的脚本没有设置。脚本按设计取消了全部 RxR 作业；已完成的 episode 保留在各自分片里 | `rxr/logs/rx_chain3.log` |
| 11-11 01:38 | 第 4 版串联脚本（`rx_chain4.sh`）：`RX-F` 加上 `VLN_HIDDEN_STATE_LAYERS=28`，提交前先在登录节点上用评测器的探针加载函数检查（第 28 层；11 个场景都有探针）；`RX-F` 失败的输出移到 `outputs/failed_hidden_1111`。`RX-N` 继续不记录隐藏状态，这不改变它的动作。按子集规则：试跑速度为每 GPU 小时 298.7 个 episode，不低于 94，所以运行全部 3,669 个英文 episode；写出 62 个 en-IN 分片（2,446 个 episode）。已提交：`RX-F` 93 片，`RX-B` 83 片、`RX-N` 84 片（进行中的 en-US 分片续跑，已完成的跳过，en-IN 分片新提交）。第一批 `RX-F` episode 已完成，停止门、碰撞恢复和镜像集成都在起作用。之后脚本会续跑未完成的分片、比较各系统并启动演示视频的运行 | `rxr/logs/rx_chain4.log` |
| 11-11 01:38–11:06 | 第 4 版：`RX-F` 第一片完成 39/39 个 episode（01:59）；总计 `RX-F` 有 10 个 en-US 分片完成、20 个中途停止，21 个续跑的 `RX-B` 分片都在两分钟内停止，`RX-B` 有 1 个 en-IN 分片完成；其余 208 个作业在排队（调度器估计 11-12 才开始）。每次停止都是同一个技术错误 "Episode ended but required metrics/trace are incomplete or non-finite"（`RX-F` 还有 "Out of range float values are not JSON compliant"），三个系统停在同一批 episode 上；该错误会结束所在进程，于是这个进程后面的 episode 都不会运行，续跑的分片也会再次遇到同一个 episode。第 3 版里很多分片其实在取消之前就已这样停止。手动停止脚本并取消排队的作业 | `rxr/logs/rx_chain4.log` |
| 11-11 11:06–11:12 | 原因：这些 episode 在重置时评测器算出的到终点距离就是无穷大，因为起点和终点位于导航网格上不连通的两块区域（详细检查了 episode 741、1209、1575）。`rxr_reachability.py` 用评测器自己的指标、不加载模型，测了全部 3,669 个英文 episode 在重置时的距离：99 个不可达，都在房子 oLBMNvg9in8 里（每条路线有三条英文指令）。到目前为止所有技术错误都在其中，已完成的 episode 没有一个在其中。写出清单 `rxr_en_valid.json`（3,570 个 episode）和 `rxr_en-US_valid.json`（1,190 个）；方案已修订（见上） | `rxr/analysis/rxr_reachability.json` |
| 11-11 11:13 | 第 5 版串联脚本（`rx_chain5.sh`）：各系统保留之前分片已完成的有效 episode（3,570 个中 `RX-B` 1,175 个、`RX-N` 1,099 个、`RX-F` 1,099 个）；其余放进每片 40 个的新分片（`RX-B` 60 片、`RX-N` 62 片、`RX-F` 62 片；作业时限 30 分钟，`RX-F` 45 分钟，因为一片约需 8 分钟和 22 分钟）。调度器估计 11-12 19:54 开始。之后脚本会续跑未完成的分片，检查每个系统的每个有效 episode 都有结果，再比较各系统并启动演示视频的运行 | `rxr/logs/rx_chain5.log` |
