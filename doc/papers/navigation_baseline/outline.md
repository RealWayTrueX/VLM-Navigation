# Navigation Baseline Report: Example Outline

English | [简体中文](outline.zh-CN.md)

> Status note: This plan retains wording from before the baseline was completed. The full 1,839-episode evaluation is now complete; see the [baseline report](../../experiments/2026-09-16_r2r_baseline.md) and [research status](../../research_status.md) for current results.

- Status: example writing structure, not a completed paper.
- Authors and reviewers: to be filled in.
- Source of result status: [Research status](../../research_status.md).

## 1. Research question

Describe instruction-following navigation with continuous observations and the need for a trustworthy, reproducible baseline. Distinguish platform setup, engineering diagnostics, and method research.

## 2. Related work

Introduce the roles and sources of StreamVLN, Habitat, and R2R-CE. Cite author-reported scores only as background, not as measurements from this project.

## 3. System design

Describe the relationships among dataset, backend, policy, and result recording, with an architecture diagram and an observation–action loop. Explain the boundary between the new interfaces and the legacy evaluation bridge.

## 4. Experiment protocol

State the data version, split, manifest, randomness, sensors, actions, STOP, maximum steps, and scoring. For comparisons, describe each controlled variable.

## 5. Engineering diagnostics

Record the two-dimensional action diagnostic, rendering, model forward pass, and closed-loop operation in a real public scene separately. Historical public-scene closed-loop runs may cite the existing diagnostic summary; measurements through the new interfaces require independent records.

## 6. Formal benchmark results

**To be completed.** After obtaining real R2R results, fill in coverage, technical errors, SR/SPL, and the relevant limitations. Do not insert speculative values or substitute a public scene at this stage.

## 7. Discussion and follow-up experiments

Separate observed phenomena, explanatory hypotheses, and interventions to be tested. Once the baseline is complete, evaluate new modules and ablations under a shared protocol.

## 8. Reproducibility and limitations

State the scope of public code and summaries, and the validation differences associated with unpublished raw data, restricted scenes, the historical entry point, and the new interfaces.
