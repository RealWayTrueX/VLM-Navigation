# VLM Robot

面向团队协作的视觉语言导航研究代码。数据集、环境和策略通过独立接口组合，
核心运行器不依赖 GPU、Habitat 或特定数据集。

当前提供 JSON / R2R 标注读取器、二维 Grid / Habitat 环境、Scripted / StreamVLN 策略，
也可通过 `module:Class` 接入团队自己的实现。真实机器人、Isaac Sim 等后端需要另写适配器，尚未实现。

**团队文档入口：[doc/README.md](doc/README.md)** · [研究状态](doc/research_status.md) · [实验汇报](doc/experiments/2026-09-16_r2r_baseline.md) · [演示视频](doc/demos/2026-09-16/README.md) · [贡献方式](CONTRIBUTING.md)

本次已完成核心测试、纯代码导出运行，以及公共场景新旧入口的同种子动作/观测对照。
完整证据范围见[模块化迁移验收](doc/experiments/modular_migration.md)。

## 文件分区

| 目录 | 用途 | 是否提交 |
| --- | --- | --- |
| `src/vln_robot/` | 契约、组件注册、运行器、环境/数据/策略适配 | 是 |
| `configs/examples/`、`examples/` | 可移植配置与自建诊断样例 | 是 |
| `integrations/streamvln/` | 固定基线脚本、依赖约束、上游版本和补丁 | 是 |
| `scripts/`、`tests/`、`.github/` | 运行工具、测试和 CI | 是 |
| `doc/` | 设计、成员工作、实验摘要、会议、论文写作 | 是，提交前审阅 |
| `doc/demos/` | 已审阅的研究演示视频、来源说明与校验清单 | 是，仅精确允许的文件 |
| `doc/internal/` | 本机内部笔记与受限证据索引 | 否；成员共享需受控存储 |
| `.local/`、`configs/local/` | 本机配置与临时工作文件 | 否 |
| 外部运行目录 | 模型、场景、环境、缓存、原始日志和全部录制 | 否；选定视频另行审阅复制 |

现有部署可从本机忽略的 `baseline` 快捷入口访问。原始主机部署 prompt 也留在本机，
不进入公开仓库。所有公开配置通过环境变量引用运行资产。

## 快速运行：不需要 GPU 或下载数据

在仓库根目录使用 Python 3.9 或更新版本：

```bash
PYTHONPATH=src python -m vln_robot list-components
PYTHONPATH=src python -m vln_robot validate --config configs/examples/grid_routes.json
PYTHONPATH=src python -m vln_robot run \
  --config configs/examples/grid_routes.json --output-dir .local/runs/grid_routes
PYTHONPATH=src python -m vln_robot run \
  --config configs/examples/grid_limit.json --output-dir .local/runs/grid_limit
PYTHONPATH=src python -m unittest discover -s tests -v
```

Grid 是执行转向、前进、碰撞与 STOP 的二维合成诊断环境。
Scripted 策略执行预设动作，不代表模型理解指令。所有通用运行器结果都带 `benchmark: false`。
重复运行请换新的输出目录；运行器拒绝覆盖已有证据。
也可在自己的虚拟环境中 `python -m pip install --no-deps -e .`，使用 `vln-robot` 命令。

## 使用本机 Habitat 和 StreamVLN

首次在新机器上复制并填写本机配置，配置外部大容量磁盘上的运行目录：

```bash
mkdir -p .local
test -e .local/paths.env || cp configs/paths.env.example .local/paths.env
# 编辑 .local/paths.env 后，再加载配置。
source scripts/activate.sh
```

已有本机配置时直接 `source scripts/activate.sh`。完整依赖、模型和场景准备步骤见
[固定基线接入说明](integrations/streamvln/README.md)。运行公共场景诊断：

```bash
CUDA_VISIBLE_DEVICES=1 python -m vln_robot run \
  --config configs/examples/habitat_public_scripted.json \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/modular_scripted_repeat"
CUDA_VISIBLE_DEVICES=1 python -m vln_robot run \
  --config configs/examples/habitat_public_streamvln.json \
  --output-dir "$VLN_RUNTIME_ROOT/outputs/modular_streamvln_repeat"
```

GPU 编号按本机可用设备调整；示例使用可见设备 `cuda:0` / simulator GPU 0。
公共场景无 R2R 目标计分。MP3D 所需 11 个场景已就绪，真实 R2R 单回合、20、200 与完整
1,839 回合评估均已完成。全量 SR 为 **56.28%**、SPL 为 **0.5005**，覆盖率 100%，
技术异常为 0，独立 CPU 计分与轨迹复核通过；详见[基线实测报告](doc/experiments/2026-09-16_r2r_baseline.md)。
仓库收录的 [8 段研究演示](doc/demos/2026-09-16/README.md)来自 20 回合验收阶段，
展示成功、区域外停止和步数上限案例。案例经过选择，其成功比例不代表全量成绩。
使用 [scripts/run_legacy.sh](scripts/run_legacy.sh) 执行固定基线分阶段评估。

通用接口的真实 Habitat GPU 复测也已通过，另完成真实 R2R 单回合模型闭环诊断。
这些检查仍标为 `benchmark: false`，尚未证明通用入口与正式 R2R 全协议等价；
详见[通用接口补充验收](doc/experiments/2026-09-16_generic_runtime_hardening.md)。

## 接入其他环境或数据集

参照 [contracts.py](src/vln_robot/contracts.py) 和 [架构说明](doc/architecture.md)：

- 数据读取器：`load()` 返回 `Episode` 列表。
- 环境：`reset()`、`step()`、`metrics()`、`close()`。
- 策略：`reset(Task, seed)`、`act(Observation)`、`close()`。

在配置中用 `{"classpath": "team_package.simulator:TeamBackend", "options": {...}}`
替换相应组件即可，无须改运行器。策略只接收指令和传感器观测；目标位置、参考轨迹保留在评估侧。
自定义插件是本机可信 Python 代码，应先审阅再运行。
不同策略有各自的传感器和动作尺度要求，见架构说明。

## GitHub 提交与保密

```bash
bash scripts/install_hooks.sh
python scripts/check_publication.py
git add .
python scripts/check_publication.py --staged
python scripts/check_publication.py --history
git diff --cached --stat
```

检查覆盖目录边界、大文件、符号链接、常见令牌、私钥、个人目录和非公开网络地址，
只报告文件名及命中规则。提交钩子检查整个暂存区，推送钩子还检查可达历史。
新克隆需运行安装钩子的命令；自动扫描不能保证识别所有秘密，文档仍需成员审阅。
视频仅对已审阅的路径、字节数和 SHA-256 开放例外；新增或替换视频需重新审阅并更新检查器，
不能仅修改视频清单来放行其他二进制文件。

`doc/internal/` 不会随 Git 同步，也没有因忽略规则而加密。
机密成员协作方式见 [公开与内部协作边界](doc/collaboration.md)。
项目许可尚待团队确定；第三方代码和补丁范围见 [THIRD_PARTY.md](THIRD_PARTY.md)。

### 仓库独立身份

Git 作者名与邮箱用 `git config --local user.name` / `user.email` 配置，
只写入当前仓库 `.git/config`。本项目可以使用与其他仓库不同的身份。
提交作者配置不等同于 GitHub 登录。当前远程为 `git@github.com:RealWayTrueX/VLM-Navigation.git`；
部署机器使用仓库本地 `core.sshCommand` 选择专用 SSH 密钥，并禁用其他密钥及 agent 的继承。
密钥保存在忽略的本机目录，GitHub 侧需添加为单仓库 Deploy key 并配置写权限；新克隆需自行配置认证。
本机已隔离 HTTPS credential helper 继承，并启用按仓库路径区分凭据；
后续认证不得把令牌写入远程 URL、脚本或公开文档。
