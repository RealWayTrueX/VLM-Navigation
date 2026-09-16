# 双语研究全景 HTML

[English](README.md) | 简体中文

用浏览器打开 [index.html](index.html)，系统查看项目任务、已部署环境与模型、完整基准结果、带版本标注的主流方法比较及失败分析。

- 点击右上角按钮切换英文与简体中文。
- 按结果、场景、行为或回合编号筛选全部 804 个失败，并导出筛选后的 CSV。
- 查看已复核视频及其目标距离曲线。视频来自轨迹一致的 20 回合试运行，没有重新运行模型。
- 使用 **打印 / PDF** 保存当前显示的报告。

HTML 内嵌图表、文字和数值数据，不依赖服务器或外部库。播放视频需保留与 dashboard 目录相邻的 `doc/demos/2026-09-16/`；补充 Markdown 报告与来源链接也仍是独立文件。在 GitHub 上查看时，点击 **Download raw file** 下载后本地打开：GitHub 文件预览只显示源码，不执行 HTML。

## 重新构建

在仓库根目录执行：

```bash
python3 scripts/build_research_dashboard.py
python3 scripts/build_research_dashboard.py --check
```

构建器读取 `doc/analysis/` 下三份经审阅 JSON 摘要及 [template.html](template.html)，核对固定运行与演示文件哈希后嵌入单页。它不读取私有运行资产、不联网。更新内容时应同步模板中的两种语言，以及补充报告的中英文版本。

完整数值规则和证据范围见[失败分析](../experiments/2026-09-17_failure_analysis.zh-CN.md)、[案例复核](../experiments/2026-09-17_failure_case_review.zh-CN.md)及[基线比较](../experiments/2026-09-17_baseline_context.zh-CN.md)。观察指标和抽样语义解释不能直接视为因果标签。
