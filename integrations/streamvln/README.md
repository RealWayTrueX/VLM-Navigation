# StreamVLN 固定基线接入

此目录保存可移植的安装、数据准备、模型检查、评估工程脚本和上游补丁。
源码版本见 [upstream.lock.json](upstream.lock.json)，依赖见 [configs](configs/)。
上游完整仓库、数据、权重和运行证据保存在外部运行目录；不会随本代码库发布。

## 已有部署

在仓库根目录配置 `.local/paths.env`，然后：

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py --check-only
bash scripts/run_legacy.sh --stage one --run-id r2r_one --gpus 1 --preflight-only
```

桥接入口执行本仓库中的脚本，并复用运行目录的模型、数据和受控配置。
代码移动会改变运行指纹，请使用新的 run ID；历史运行应继续使用对应历史代码恢复。

## 新成员首次建立完整环境

核心接口和 Grid 测试不需要以下环境。这套固定安装方案用于 Linux/CUDA 11.8 的 StreamVLN 适配。
在有足够空间的外部磁盘配置运行目录，并在 `.local/paths.env` 中设置已有 Conda 的
`VLN_CONDA_SH` 后执行。首次安装需要 Conda 初始化脚本；仅复用已有环境时可以省略。

```bash
source scripts/activate.sh
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
python scripts/prepare_public_scene.py
```

`bootstrap_legacy.py` 获取锁定提交、应用评估补丁，并保留已经存在的不同配置或冲突源码。
安装脚本运行在子 shell，安装后再次激活才能让父 shell 的 `python` 使用刚建立的项目环境。
安装脚本在独立 prefix 中安装；模型下载按官方仓库 revision 和哈希校验。
`prepare_data.py` 生成固定 R2R 清单与运行目录内的绝对路径配置，**不会下载 MP3D 场景**。
MP3D 场景需团队取得官方访问材料后存入运行目录的 `data/scene_datasets/mp3d/`。

## 正式基线顺序

```bash
bash scripts/run_legacy.sh --stage one --run-id r2r_one --gpus 1 --save-video
bash scripts/run_legacy.sh --stage 20 --run-id r2r_smoke20 --gpus 1
bash scripts/run_legacy.sh --stage 200 --run-id r2r_pilot200 --gpus 0,1
bash scripts/run_legacy.sh --stage full --run-id r2r_full --gpus 0,1
```

逐阶段验收，完成后再启动下一条。缺失场景时预检查以非零退出码停止。
恢复使用原配置、代码和设备分工，加 `--resume`；汇总要求完整覆盖：

```bash
python integrations/streamvln/scripts/summarize_results.py \
  --run-dir "$VLN_RUNTIME_ROOT/outputs/r2r_full" --require-complete
python -m unittest discover -s integrations/streamvln/tests -p 'test_*.py' -v
```

当前通用运行器均标为诊断实验。正式 R2R 成绩仍来自此固定入口，新适配器尚未完成真实 R2R 逐回合等价验证。
公共场景闭环、核心单元测试或多 GPU 合成记录测试都不能充当 SR/SPL 复现结果。
