# Research surveys

English | [简体中文](README.zh-CN.md)

Literature surveys that feed the project's research direction. They review published work and position the project's own measurements against it; they do not run or report new experiments. Numbers quoted from papers are author-reported values under each paper's own protocol and are never comparable with this project's formal baseline (SR 56.28 / SPL 0.5005 on all 1,839 `R2R_VLNCE_v1-3 / val_unseen` episodes; see the [baseline record](../experiments/2026-09-16_r2r_baseline.md)).

| File | Content | Status |
| --- | --- | --- |
| [memory_survey.zh-CN.md](memory_survey.zh-CN.md) | Memory optimization for frozen VLN policies (2023–2026): verification of the ten reference papers proposed by the project lead, citation chase along six lines (agentic external memory and correction; spatial and topological memory; long-horizon, episodic and imagination memory with progress tracking; training-free inference-time interventions on frozen policies; non-native content injection into frozen models; SOTA landscape and reporting practice), comparison with the G1 memory counterfactual findings, a gap list, a ranked set of training-free interventions feasible on the dual-RTX-4090 server with frozen StreamVLN, and the plan for the later finetuning stage (memory dropout / progress token) | Survey, Chinese only; no new experiments |
| [notes/](notes/) | Raw research notes behind the survey (English): `00_project_context.md` is the snapshot of project facts the survey was checked against; `01`–`06` are the six research lines, each with cited findings, inferences and explicit gaps; every number carries an arXiv ID or URL | Evidence for the survey |

## How to read the numbers

- Author-reported values, this project's diagnostics (e.g., the G1 memory modes) and this project's formal benchmark are stated separately throughout; the survey labels them 文献报告值 / 项目记录 / 推算.
- Reliability markers from the notes are preserved: `[secondary]` (read from a summary page), `[abstract only]`, `[unverified]`, `[recalled]`, `[title only]`. Venues are given only when confirmed on a conference, journal or OpenReview page; otherwise the survey says "venue 未确认".
- Full-set wall-clock estimates are derived from the measured 6.5 h dual-GPU baseline and are marked as estimates.
- The survey proposes experiments and ranks directions; it claims no navigation gain. Gains are only reported through an [experiment record](../experiments/TEMPLATE.md) under the baseline protocol.

Earlier surveys (2026-10-10 literature survey and 2026-10-12 G1 review) live on the `online-debug` branch under `doc/papers/memory_retrieval/`; this survey builds on them and does not repeat their content.
