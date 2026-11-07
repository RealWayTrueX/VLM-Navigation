# CVPR memory study: the follow-up run on our own account

English | [简体中文](README.zh-CN.md)

The follow-up analysis of the CVPR memory study (runbook step 9b; [record](../../../doc/experiments/2026-11-03_streamvln_memory_additions.md), last section) was run on 2026-11-07 under our own cluster account with the scripts in this folder. They are the scripts as run, except that the cluster account, the work folder and the Python of the probe environment became variables and the helpers are read from the code export. The study's other runs were made by a collaborator under his own accounts with the commands of the [runbook](../../../doc/cvpr_memory_runbook.md); their code is in `scripts/` and `integrations/`.

| File | What it does |
| --- | --- |
| `step9b_chain.sh` | The whole run, under `nohup` on the login node: 27 manifests of about 68 episodes that cover the 1,839 val-unseen episodes exactly once; a preflight; 27 one-hour jobs of the removed-memory condition (`--memory-mode none`) with layer-28 hidden states (released checkpoint, checkout at patch v14); up to two `--resume` rounds; the per-episode check against HPC-M3; the probe geometry; one CPU job that fits the per-house probes on both conditions and scores each set under both. It stops with a log line at the first unexpected state. |
| `check_part.py` | Completed episodes of one part against its manifest; exit 0 when the part is complete. |
| `compare_episodes.py` | Counts the episodes whose success, SPL, final distance, steps and action sequence equal those of a reference run. |

Settings: `VLN_WORK_ROOT` (your own work folder; the checkouts and runtime roots named in the script lie under it), `VLN_SLURM_ACCOUNT`, `VLN_SLURM_EXCLUDE` (optional: faulty nodes, comma-separated), `VLN_PROBE_PYTHON` (a Python with NumPy and scikit-learn); `VLN_STEP9B_ROOT`, `VLN_EVAL_CHECKOUT`, `VLN_CODE_EXPORT` and `VLN_STANDARD_GEOMETRY` override the folder names of our layout. Start it from a `git archive` export of the commit you run, with that commit's sha in the export's `COMMIT` file:

```bash
nohup bash "$VLN_CODE_EXPORT/integrations/streamvln/cvpr/step9b_chain.sh" > step9b_chain.log 2>&1 &
```

Results of the run of 2026-11-07 (27 jobs, 17.0 GPU-hours; every part complete in the first round): the rerun equals HPC-M3 in all 1,839 episodes, and the probe fitted under the removed memory reads "within 3 m" with AUROC 0.627 against 0.901 under the standard memory. Files: `doc/analysis/cvpr_none_rerun_vs_m3.json`, `cvpr_probe_none_l28.json`, `cvpr_probe_none_transfer.json`, `cvpr_probe_uniform_refit_transfer.json`.
