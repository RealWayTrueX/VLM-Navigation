# 模块化迁移验收

[English](modular_migration.md) | 简体中文

> 历史阶段记录：以下验收发生于 MP3D 场景补齐之前，正文中“缺少场景”“等待访问材料”描述当时状态。
> 后续数据与正式基线进展见[当前研究状态](../research_status.zh-CN.md)；本页保留原验收事实。

- 日期：2026-09-16
- 类型：工程诊断，`benchmark=false`
- 状态：已完成下列检查，待成员审阅
- 关联：[ADR 0001](../decisions/0001-components-and-publication.zh-CN.md)、[架构](../architecture.zh-CN.md)

## 目的

验证数据、环境与策略接口拆分后可运行，已有公共场景导航行为可对照，公开代码与本机资产分区明确。
这次工作不评估新导航方法的优劣。

## 实测结果

| 检查 | 结果 | 内部证据编号 |
| --- | --- | --- |
| Python 3.9 / 3.12 常规测试 | 各 24 项：21 通过、3 项真实 Habitat 测试按设计跳过 | M01 |
| 显式真实 Habitat 测试 | 3 项集成检查通过，包括 STOP、截断、移动与传感器对照 | M02 |
| 独立 Habitat-Lab 观测对照 | 初始及 12 个动作后的 13 份观测；RGB、归一化深度、GPS、compass 最大误差均为 0 | M02 |
| Grid + JSON | 两回合按预设动作在 5 / 4 步 STOP；另一配置在 6 步截断 | M03 |
| R2R 格式读取器 | 人工构造的 JSON / gzip 样例通过读取与 Grid 联合运行；没有使用真实导航成绩 | M01 |
| 新旧入口同种子对照 | 48 个动作、49 帧原始 RGB 哈希完全一致，位置最大误差 0 米 | M04 |
| 最终通用 CLI + StreamVLN | 47 步后模型输出 STOP，12 次推理，约 8.5005 米；第 32 步使用 9 帧输入 | M05 |
| 固定基线工程回归 | 11 项通过；正式 R2R 预检查仍因缺 11 个 MP3D 场景而停止 | M06 |
| 发布检查 | 覆盖公开文件候选、暂存内容、历史文件检查逻辑及私密目录排除；JSON 凭据和强行添加本机配置已有回归测试 | M07 |
| 纯代码导出与安装包 | 从实际暂存区导出，不含本机配置、旧部署入口和内部资料；关闭 Python site-packages 后通过核心测试及两个 Grid 运行，wheel 安装后运行通过 | M08 |

最终 CLI 回合没有非法动作输出或技术异常。同步模型推理累计约 3.06 秒，完整脚本约 18.39 秒。
这些是一次公共场景短回合的运行记录，不能用于估算完整 R2R 评估时长或 SR/SPL。

## 随机性与对照范围

同种子迁移对照使用原诊断种子 `20260915`，48 步上限时没有 STOP，与原记录相同。
最终通用运行器按 `[base_seed, episode_id]` 的 SHA256 派生种子，本次为 `3215963261`；
去掉绝对场景路径后，同一回合搬迁存储目录也不会改变种子。

迁移过程中曾使用包含绝对场景路径的种子协议，已有一次 47 步 STOP 记录。
该中间记录与最终运行均完整保留。种子不同，因此 STOP 变化不能解释成迁移提升了模型性能。

单个公共短回合一致性尚不能证明所有场景、长历史、多卡恢复或真实 R2R 轨迹均等价。
新 Habitat 后端不计算 R2R 成功率；正式实验继续使用固定基线入口，等待 MP3D 访问材料。

## 复查入口

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
source scripts/activate.sh
VLN_RUN_HABITAT_TESTS=1 CUDA_VISIBLE_DEVICES=1 \
  python -m unittest discover -s tests -p 'test_habitat_adapter.py' -v
python -m unittest discover -s integrations/streamvln/tests -p 'test_*.py' -v
python scripts/check_publication.py
```

显式 Habitat 测试还需要初始部署保存的原始观测文件；普通成员克隆后的核心测试不依赖这些文件。
真实模型重跑命令见[仓库 README](../../README.md)。更换输出目录，避免覆盖已有运行。
内部证据编号由本机内部索引对应原始日志和产物，公开仓库只收录本页摘要。
