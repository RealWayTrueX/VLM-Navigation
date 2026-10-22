# 项目记忆（多 agent 交接用）

[English](PROJECT_MEMORY.md) | 简体中文

- 最后更新：2026-10-22
- 用途：任何新接手的 agent 或成员先读这一页，再按链接进入详细记录。这里只放结论与入口；数值以链接的实验记录为准。
- 维护规则：每次阶段性工作结束，在文末“交接日志”追加一条（日期、分支、做了什么、证据在哪、下一步）。中英两版同步更新。

## 1. 项目是什么

- 课程项目，计划扩展为 CVPR 投稿。proposal：《Fine-Grained Language Navigation with JEPA-Based Visual Memory and Goal Verification》（2026-09-18）：冻结 VLM 控制器 + 冻结 V-JEPA 2.1 记忆 + 指令 checklist + STOP 闸门。
- 任务：VLN-CE（连续环境视觉语言导航）。主基准 R2R-CE `R2R_VLNCE_v1-3 / val_unseen`（1,839 回合、11 个 MP3D 场景）；第二个基准 LangMap（HM3D，细粒度目标）正在接入。
- 基线模型：StreamVLN（上游提交 `e48f6ff`，checkpoint v1-3），在 Habitat 中冻结推理。
- 硬件：部署服务器 2 × RTX 4090（24 GB）；LangMap 运行在 Madar HPC（Slurm）。
- 仓库：`RealWayTrueX/VLM-Navigation`。负责人 Xin（GitHub `RealWayTrueX`）；LangMap 分支由另一位成员 Boyce Yi 提交。文档默认中英双语。

## 2. 代码结构

| 位置 | 内容 |
| --- | --- |
| `src/vln_robot/` | 通用框架：`contracts.py`（Dataset / Backend / Policy 接口）、`registry.py`、`runner.py`、`cli.py`；backends `grid`、`habitat`（LangMap 分支另有 `langmap_habitat`）；datasets `json`、`r2r`（另有 `langmap`）；policies `scripted`、`streamvln` |
| `integrations/streamvln/` | 固定版本的正式 R2R 评测入口：`upstream.lock.json`、`patches/streamvln.patch`（online-debug 上为 v2，含 `--memory-mode`）、`scripts/run_eval.sh`、`eval_support.py`、`memory_probe.py` |
| `scripts/` | `run_legacy.sh`（分阶段正式评测 one/20/200/full）、`bootstrap_legacy.py`、`analyze_r2r_failures.py`、`analyze_memory_probe.py`、`check_publication.py`、`build_research_dashboard.py` 等 |
| `doc/` | 架构、研究状态、实验记录、ADR、论文综述、演示视频、交互看板 |
| `tests/`、`.github/workflows/checks.yml` | unittest + 发布检查（Python 3.9 / 3.12） |

关键设计（ADR 0001）：运行器不依赖具体模拟器或模型；策略只接收 `Task`（回合 ID + 指令）与 `Observation`，答案留在评估侧；通用 runner 结果一律 `benchmark: false`，正式数字只来自 legacy 入口。

## 3. 分支与状态（截至 2026-10-22）

| 分支 | 最新提交 | 内容 | 状态 |
| --- | --- | --- | --- |
| `main` | `80227d8`（09-17） | 框架、正式 R2R 基线、804 失败分析、双语看板 | 稳定 |
| `online-debug` | `c312f83`（10-14） | 记忆综述与 gap、G1 记忆反事实诊断代码与全量结果、10-12 总览 | G1 未完成，**全部 8 个模式完成前不合并 main** |
| `LangMap-Integration` | `eddfd3d`（10-15） | LangMap 读取器、原生 backend、公开场景 GPU 验收 | 草稿；基于 main，与 online-debug 独立 |

共享文件夹 VLM_Robot（项目共享盘）是 `online-debug@c312f83` 的工作副本，另有**未提交**内容：`doc/overview/2026-10-14_project_overview.html`、`doc/overview/2026-10-14_shuffle_s0_paired.{json,md}`，以及本地专用的 `doc/internal/`、`StreamVLN_Ubuntu_Dual4090_Agent_Prompt.md`（服务器部署提示词，按 `.gitignore` 不入库）。

## 4. 已确立的结果

- **正式基线**（09-16）：全部 1,839 回合，SR 56.28%、SPL 0.5005、OSR 63.89%，覆盖率 100%，0 技术错误，双卡 6.54 h，独立 CPU 复核通过。见[基线记录](experiments/2026-09-16_r2r_baseline.zh-CN.md)。
- **失败分析**（09-17）：804 个失败：入圈后停错 136、入圈后超时 4、未入圈近停 48、未入圈远停 538、未入圈超时 78；hindsight 停止上限 +7.61 pp。见[失败分析](experiments/2026-09-17_failure_analysis.zh-CN.md)。
- **StreamVLN 记忆机制**（源码核实）：每 32 个动作重置 KV cache；新会话第一次生成拿 8 帧记忆（步长 `session_start // 8` 均匀抽取，每帧 196 token，仅 RGB）；只在第 32、64…… 步进入模型。训练中“非起始窗口没有记忆”从未出现。
- **G1 记忆诊断**（online-debug，全量 1,839 回合，相对基线配对）：

  | 模式 | SR % | ΔSR pp [95% CI] | 超时率 % |
  | --- | ---: | --- | ---: |
  | uniform（基线） | 56.28 | — | 4.5 |
  | oracle（诊断，用参考路径） | 55.36 | −0.92 [−2.39, +0.65] | 5.2 |
  | shuffle seed 0 | 52.31 | −3.97 [−5.82, −2.17] | 4.4 |
  | foreign（诊断） | 44.43 | −11.85 [−13.92, −9.84] | 3.7 |
  | current | 39.53 | −16.75 [−19.20, −14.30] | 18.6 |
  | none | 12.56 | −43.72 [−46.22, −41.11] | 74.8 |

  结论：(1) 策略确实使用记忆**内容**与**顺序**（R2 成立）；(2) `none` 的崩塌大半是**格式效应**（缺记忆句/槽位导致 STOP 坍塌），`none` 只能作上界（R1 部分成立）；(3) 训练无关的自身帧重选无余量 → **G2 no-go**（R5），RSI 分支 B1 记为预期零结果。所有模式前 32 步 0 不一致、0 技术错误。20 回合结果方向与全量相反，以后只做管线验收。
- **LangMap**（10-15）：9,314 个单目标任务读取与官方一致；公开场景 `00861-GLAQ4DNUx5U` 四任务动作诊断与六任务距离核对完成；正式计分等价性待确认。

## 5. 重要决定与规矩

- 判读规则 R1–R6 与 10-12 修订写在 [G1 实验记录](https://github.com/RealWayTrueX/VLM-Navigation/blob/online-debug/doc/experiments/2026-10-10_g1_memory_probe.zh-CN.md)（online-debug 分支）。`oracle` / `foreign` 永远标为诊断干预，不是方法；`none` 的 ΔSR 不能写成“记忆信息的价值”；SR 必须与超时率、停止者内 SR、强制停止 SR 并列报告。
- `val_unseen` 已被详细查看，方法开发（G3/B2 等）必须用 train split 或独立开发集。
- 任何代码改动都会改变运行指纹，正在跑的实验无法 `--resume`；只在两次运行之间拉取并 `bootstrap_legacy.py --upgrade-patch`。
- 公开边界：根目录默认忽略，只有白名单分区入库；不得提交权重、场景、outputs、私人路径或凭据；推送前运行 `python scripts/check_publication.py --staged`；新视频需固定路径、字节数与 SHA-256。项目许可尚未选定。

## 6. 下一步（按顺序）

1. 发布 `shuffle` seed 0 配对分析（共享盘已有结果，未提交）。
2. 跑完 `black` → `shuffle` seed 1 → `reverse`（各约 6.2 h 双卡；`black` 跑约 2 h 时若超时率 > 30% 先报告）。
3. 分析脚本小改：镜像子集 `memory_critical_successes`（让 R4 有判别力）、`oracle_distinct`（R5 最终确认）。
4. 8 个模式完成 → 合并报告 `g1_memory_probe_full_v3.*` → 实验记录改“完成” → 合并 main。
5. 启动 G3/B2：冻结策略上的 STOP 核验（冻结 Qwen2.5-VL-7B 裁判，仅在 STOP 时调用），预注册 false-STOP 数与 1,035 个基线成功回合的误拒率；先在 `current` 的 416 个停错回合上离线验证。G4（条件化检索 + 核验）按原计划；G5 离线视图重识别基准为低优先级。
6. 论文：按“阶梯 + CI”“结局分类 / 双记分”两张图写 outline；需第二检查点复现。
7. LangMap：在项目脚本入口上完成公开场景验收与正式计分等价性核对，固定开发集/比较集后再接入控制器。

## 7. 怎么跑

```bash
# 无 GPU 快速检查
PYTHONPATH=src python -m vln_robot list-components
PYTHONPATH=src python -m unittest discover -s tests -v
# 服务器：配置 .local/paths.env 后
source scripts/activate.sh
bash scripts/run_legacy.sh --stage full --run-id <id> --gpus 0,1 [--memory-mode <mode>] --foreground
```

详细命令见根 [README](../README.md)、[StreamVLN 接入说明](../integrations/streamvln/README.zh-CN.md)、G1 实验记录的“服务器步骤”。

## 8. 关键入口

[研究状态](research_status.zh-CN.md) · [架构](architecture.zh-CN.md) · [协作边界](collaboration.zh-CN.md) · [ADR 0001](decisions/0001-components-and-publication.zh-CN.md) · online-debug 上的 `doc/papers/memory_retrieval/`（综述、G1 复盘与 RSI 建议）、`doc/overview/2026-10-12_project_overview.html` · LangMap 分支的 `doc/workstreams/langmap_integration/`

## 9. 协作环境备注

- Claude 项目 “vlm” 已绑定本仓库与共享文件夹 VLM_Robot；Xin 用中文沟通，回复用中文。
- 截至 2026-10-22，项目里的数据连接器（BigQuery、Hex、Atlassian、Amplitude、Definite）均连接失败，不依赖它们。

## 交接日志

- 2026-10-22 · Claude（项目线程“项目背景与共享记忆”）· 分支 `claude/project-thread-xlgb2b` · 通读 main / online-debug / LangMap-Integration 与共享盘，新建本文件。项目对话至此只确定了：用户 Xin、绑定仓库 VLM-Navigation、共享文件夹 VLM_Robot、数据连接器连接失败。下一步见第 6 节。
