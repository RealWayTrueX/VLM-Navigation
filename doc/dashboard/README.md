# Bilingual Research Atlas

English | [简体中文](README.zh-CN.md)

Open [index.html](index.html) in a browser to explore the project's task, deployed environment and model, full benchmark results, versioned baseline comparisons, and failure analysis.

- Switch between English and Simplified Chinese using the top-right button.
- Filter all 804 failed episodes by outcome, scene, behavior, or episode ID; export filtered rows as CSV.
- Inspect reviewed video cases and their goal-distance curves. The videos come from the matching 20-episode pilot, not from a new model run.
- Use **Print / PDF** to save the currently displayed report.

The HTML embeds all charts, text and numerical data and works without a server or external libraries. Keep `doc/demos/2026-09-16/` next to the dashboard directory to play the videos; supporting Markdown reports and source links also remain separate. If opened on GitHub, use **Download raw file** and open the downloaded HTML locally: GitHub's file viewer displays source rather than running it.

## Rebuild

From the repository root:

```bash
python3 scripts/build_research_dashboard.py
python3 scripts/build_research_dashboard.py --check
```

The builder reads the three reviewed JSON summaries under `doc/analysis/` and [template.html](template.html), validates the fixed run and demo hashes, and embeds the data into one page. It does not read private runtime assets or query the network. Update both language strings in the template and both versions of supporting reports when changing content.

The full numerical rules and evidence boundaries are documented in [failure analysis](../experiments/2026-09-17_failure_analysis.md), [case reviews](../experiments/2026-09-17_failure_case_review.md), and [baseline comparison](../experiments/2026-09-17_baseline_context.md). Observational flags and sampled semantic interpretations do not establish causal failure labels.
