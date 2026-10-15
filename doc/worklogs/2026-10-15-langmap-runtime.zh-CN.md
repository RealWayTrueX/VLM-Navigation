# 工作日志：LangMap 接入共享项目 runner

[English](2026-10-15-langmap-runtime.md) | 简体中文

- 日期：2026-10-15，Asia/Dubai。
- 作者：Codex 实现；团队审阅者待填。
- 分支：`LangMap-Integration`。
- 状态：实现与 CPU 验证；新项目 GPU 入口待验收。
- 范围：先接入数据集和模拟器，再添加模型策略。

## 已有证据

用户的独立 HPC 场景验收在官方公开场景 `00861-GLAQ4DNUx5U` 上通过：
226/226 个原始起点可导航、任务目标可达，四个固定代表任务完成 30 度转向和有约束的前进。
代表任务原始位姿位置误差小于 4e-7 m。已视觉复核用户提供的两张 instance 图像，
其他代表图像未复核。原 navmesh 文件字节未变化。这不是新注册 backend 已运行的证据。

旧独立 summary 的 navmesh bounds 无效，且六个任务的多终点距离与标注预存值不同，
尚未确定原因。新 backend 不记录 bounds；规范距离跟随固定 evaluator 对每个目标
分别调用 Habitat-Lab 0.1.7 路径查询的口径，多终点查询保留为核对列。六任务 GPU 核对待运行。

## 实现

- 新增 `backend=langmap_habitat`，把现有 CLI/runner/policy 接口连接到 Python 3.8
  原生 worker，核心 Python 保持 3.9+。
- 保留原始 RGB PNG 观测、逐回合日志/指标和原生资产身份。目标数据和 backend 指标
  不进入策略观测。
- 纳入已验证的公开示例下载器、四任务脚本配置、六任务距离配置、离线核对工具和通用 Slurm 模板。
- 保留既有 StreamVLN 与 R2R 运行代码。

## 验证与交接

CPU 测试使用真实子进程和合成 worker，覆盖错误/超时、STOP 和截断、观测隐私、
完整共享 runner 流程、计分边界、下载验证及选择性解包。
原生 worker 按 Python 3.8 做语法检查。这些检查不执行 Habitat，也不证明正式计分等价。

实际本地检查：LangMap 读取器/运行/工具共 20 项、既有核心回归 13 项、可选依赖导入
边界 1 项均通过，共 34 项；3 项真实 Habitat 测试因本机未启用运行环境而跳过。
Slurm/Python 3.8 语法和文档链接检查通过，工作树公开检查扫描 180 个候选文件通过。
因 Windows 沙箱临时目录限制，测试在宿主环境运行。

运行命令和输出契约见[运行说明](../../integrations/langmap/RUNTIME.zh-CN.md)。
下一步在已准备好的 GPU 环境执行新四任务配置，再运行六任务距离核对。
Qwen、JEPA、训练和方法收益均不属于本阶段。
