# 通过项目 runner 运行 LangMap

[English](RUNTIME.md) | 简体中文

当前流程为 `LangMapDataset` → `LangMapHabitatBackend` → 现有 runner 和
`ScriptedPolicy`，不需要导航模型。项目入口已在 H200 上完成四任务动作诊断和六任务
距离核对，均无技术错误；完整官方评分等价性仍待确认。
CPU 接入测试使用明确标注的合成 worker；此前独立场景脚本的证据单独记录。

## 架构与观测

核心解释器保持 Python 3.9+。可选 backend 用显式配置的 Python 3.8 可执行文件启动
持久子进程，运行 Habitat-Sim 0.1.7。本地逐行 JSON 通道传输 reset、动作、终止及指标请求，
渲染器日志写入单独文件。核心进程不导入原生库；worker 清除继承的 Python 模块和
home 覆盖变量，避免混用解释器安装目录。

策略收到标准 `Task`（ID、指令）及 `Observation.sensors['rgb_path']`（原始 RGB PNG 路径）。
目标位置、参考距离与指标响应不进入观测。需要数组的策略可自行解码 PNG。
现有 StreamVLN RGB-D 策略需要自己的适配，不能直接使用此传感器接口。

backend 在内存中重建 Stretch navmesh，保留原始起点姿态，采用前进 0.25 m / 转向 30 度。
STOP 消耗一个项目动作，但不额外移动模拟器；runner 的独立步数上限经 `end_episode`
传入，也不会额外执行动作。

## 公开数据准备

官方示例包含 `00861-GLAQ4DNUx5U` 及其几何、原 navmesh 和语义资产。
它对应 226 个 LangMap 任务：object 40、room 58、region 71、instance 57。
此公开发布的试验场景不以前置获得完整数据权限为条件，仍遵守官方学术用途条款。
该场景属于开发/验收数据，调参后不作为独立留出集比较。

```bash
python scripts/prepare_langmap_example.py --runtime-root /path/to/external/runtime
```

该标准库脚本支持 Python 3.8+，固定官方示例提交和 LangMap 标注版本，验证校验和，
只提取目标场景，保留冲突的既有文件。运行数据位于代码仓库之外，已准备的数据可复用。

## 验证与运行

核心解释器使用 Python 3.9+，可以使用用户自己安装的 Miniconda。
Slurm 模板通过绝对路径调用解释器，不需要加载学校的 Miniconda 模块。
原生环境默认位于运行根目录的 `envs/langmap-sim/bin/python`；不同 prefix 修改
`backend.options.python_path`。

```bash
export VLN_CORE_PYTHON="$(command -v python)"
export VLN_LANGMAP_RUNTIME_ROOT=/path/to/external/runtime
export VLN_LANGMAP_GL_PRELOAD="/lib64/libGLdispatch.so.0 /lib64/libGLX.so.0 /lib64/libOpenGL.so.0 /lib64/libEGL.so.1 /lib64/libGL.so.1 /lib64/libEGL_nvidia.so.0"
export VLN_LANGMAP_EGL_VENDOR_JSON=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export VLN_LANGMAP_RUN_ID=validate_only
PYTHONPATH=src "$VLN_CORE_PYTHON" -m vln_robot validate --config configs/examples/langmap_public_scripted.json
sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm
```

如要明确使用个人 Miniconda 的 base Python，可设
`export VLN_CORE_PYTHON="$(conda info --base)/bin/python"`，并确认其版本为 3.9+。
原生 Python 3.8 环境保持独立。

请在仓库根目录提交。Slurm 模板使用 `--gres=gpu:1`，按作业号设置新 run ID。
显式 `/lib64` 路径对应已验证的 Linux 试验布局，其他驱动安装位置需按实际调整；
它们只应用于原生 worker，并保留调度器分配的 GPU 可见性。

示例在四个固定代表任务上依次左转、前进、右转、前进、STOP。
backend 上限为 500，而此诊断的 runner 预算为五步；这些脚本动作不证明语言理解或模型成功率。

`outputs/public_scripted_JOBID` 中沿用项目的 `config.json`、`provenance.json`、
`events.jsonl`、`episodes.jsonl`、`summary.json`，并保存 `observations/runtime.log`
和逐回合原始 PNG。拒绝既有输出或观测目录；重跑应使用新 run ID。

## 指标与距离核对

backend 按固定版本的单目标终点规则计分：测地距离严格小于 0.25 m 即成功，
不依赖 STOP、提前停止或步数上限，另列 `success_with_policy_stop`。
SPL 使用重新计算的初始距离和实测三维轨迹长度。初始距离不可达时 SPL 为 0；
成功且初始距离与轨迹长度均为 0 时 SPL 为 1。不使用标注 `min_dist` 作分母。

距离实现跟随 Habitat-Lab 0.1.7：每个目标分别用只有一个终点的
`MultiGoalShortestPath` 查询，取有限距离的最小值；初始多终点查询也记录为核对列。
所有记录保持 `benchmark=false`，完整官方协议等价性仍未建立。

此前独立场景检查中，有六个任务的多终点距离与标注预存值不一致。
可用附带的立即 STOP 配置，通过新 backend 核对：

```bash
sbatch --account=YOUR_PROJECT_CODE integrations/langmap/slurm/public_scripted.slurm configs/examples/langmap_public_distance_audit.json
python scripts/audit_langmap_distances.py --annotation "$VLN_LANGMAP_RUNTIME_ROOT/data/LangMap/annotations/00861-GLAQ4DNUx5U.json.gz" --episodes /path/to/run/episodes.jsonl --output /path/to/new/distance_audit.json
```

离线报告保留技术错误，分别列出逐目标、多终点与标注值，不由此推断差异原因。
先等待 GPU 作业结束并确认 `summary.json` 已完成，再生成离线报告；生成过程中读取
尚在追加的 `episodes.jsonl` 会得到不完整的核对结果。六任务配置同样输出到
`outputs/public_scripted_JOBID`，目录在作业开始执行后生成，离线输出文件需使用新名称。

2026-10-15 的完整六任务核对中，逐目标与多终点查询距离全部相同；运行距离比标注
预存值短 0.143580–10.358922 m。此结果排除了这六例中查询分组方式造成差异，
但尚未确定预存值差异的来源。具体距离见[运行记录](../../doc/worklogs/2026-10-15-langmap-runtime.zh-CN.md)。

旧独立脚本中异常的 `get_bounds()` 遥测不参与新 backend 的计算，也不再记录。
语义类别转换、语义传感器、多目标序列及模型策略尚不属于此次验收。
