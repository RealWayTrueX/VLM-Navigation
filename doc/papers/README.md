# Writing Papers and Reports

English | [简体中文](README.zh-CN.md)

Create a directory for each report, containing at least an outline, section drafts, and records of figure and table sources. Start with the [example navigation baseline outline](navigation_baseline/outline.md) to organize the argument. The [memory retrieval survey](memory_retrieval/README.md) records the literature lineage and candidate gaps behind the JEPA visual memory and goal verification proposal.

Suggested structure:

```text
doc/papers/<paper_topic>/
  outline.md
  draft.md
  references.md
  figures/README.md
```

This example structure does not imply that all these files already exist. Keep only shareable drafts in the public directory; use controlled team storage for versions containing unpublished discussions or restricted material.

## Writing conventions

- Link every results table to an experiment record, configuration identifier, and evidence identifier; mark missing experiments as “to be completed.”
- Distinguish background literature, author-reported values, this project's diagnostics, and this project's formal benchmarks.
- In the methods section, describe actual model inputs, task protocols, and modifications; do not omit depth, pose, or changes to diagnostic step limits.
- For figures and tables, record generation scripts, input summaries, units, and selection rules. Label schematic illustrations as such; do not present them as experiment results.
- Before a formal benchmark is complete, do not claim performance improvements or construct SR/SPL from public-scene diagnostics.
- Cite official sources for papers and code; consult the [third-party notice](../../THIRD_PARTY.md) for sharing restrictions on third-party material.
