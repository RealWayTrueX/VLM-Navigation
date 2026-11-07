# CVPR memory study: cluster runbook

English | [简体中文](cvpr_memory_runbook.zh-CN.md)

This runbook is for a team member who runs the cluster jobs of the CVPR 2027 memory study ("What Does a Video-LLM Navigator Read from Its Memory?") under their own accounts. Part A (steps 3–6) runs the second navigator, LightNav-0; part B (steps 7–9b) runs StreamVLN. Everything is downloaded and built in your own folders; nothing is read from other members' folders. Work on branch `hpc-madar` and pull before every step; new steps are added here as their code lands. Results go back to Fangming, who records them. The paper deadline is 16 November (AoE), so the full runs of steps 5 and 8 should finish by about 8 November.

What the paper still needs, and the state of each part:

| Part | Runs | State |
| --- | --- | --- |
| StreamVLN memory ladder, all nine conditions on the H200 | done (HPC record, M1–M3) | summary in `doc/analysis/g1_h200_ladder.json` |
| Second navigator: LightNav-0 under seven memory conditions | steps 1–6 below | done on 7 November ([record](experiments/2026-11-03_lightnav_memory.md)) |
| StreamVLN: True-route pick that must choose different frames | steps 7–9 (part B) | done on 7 November ([record](experiments/2026-11-03_streamvln_memory_additions.md)) |
| StreamVLN: hidden-state probe under Removed | steps 7–9 (part B), same runs | done on 7 November |
| StreamVLN: a probe fitted under Removed itself | step 9b | done under Fangming's account on 7 November (AUROC 0.627; [record](experiments/2026-11-03_streamvln_memory_additions.md), last section); **nothing to do for you** |
| StreamVLN: training with the memory block randomly removed | two LoRA trainings and their tests | not run before the deadline (future work) |

## 1. What you need

- Your own cluster account that can submit to the `gpu` partition, and your project account name for `--account`.
- Access to this private GitHub repository (team members have it; anyone else asks its owner for an invitation), and a way to clone it on the cluster's login node: an SSH key added to your GitHub account, or `gh auth login` or a personal access token for HTTPS.
- The Matterport3D scenes for Habitat, under your own licence: sign the Matterport3D Terms of Use to receive `download_mp.py`, then `python download_mp.py --task habitat -o SCENES` and unzip, so that `SCENES/mp3d/<house>/<house>.glb` exists. Only the 11 val-unseen houses are used: 2azQ1b91cZZ, 8194nk5LbLH, EU6Fwq7SyZv, QUCTc6BB5sX, TbHJrupSAjP, X7HyMhZNoso, Z6MFQCViBuw, oLBMNvg9in8, pLe4wQe7qrG, x8F5xyUWy9e, zsNo4HB9uLZ.
- A micromamba binary (one file; see the micromamba documentation), and about 40 GB of disk for the environments, the 9 GB checkpoint and the outputs.

## 2. Code and variables

```bash
cd /path/to/a/folder/of/yours      # on the cluster's login node
git clone -b hpc-madar git@github.com:RealWayTrueX/VLM-Navigation.git   # private repository; or https://github.com/RealWayTrueX/VLM-Navigation.git
cd VLM-Navigation && git pull     # pull again before every step of this runbook
python3 -m unittest tests.test_lightnav_memory_conditions tests.test_analyze_lightnav_memory   # 11 tests, OK
```

Put the values in a file outside the repository, for example `~/cvpr.env`, and source it in every shell:

```bash
export ACCOUNT=...                         # your project account
export WORK=/path/to/a/folder/of/yours     # everything below lives here
export VLN_SCENES_DIR=/path/to/SCENES      # holds mp3d/<house>/<house>.glb
export MICROMAMBA=/path/to/micromamba
export LIGHTNAV_ROOT=$WORK/lightnav
export LIGHTNAV_OUTPUTS=$WORK/lightnav_memory
export LOGS=$WORK/logs
export EXCLUDE=gpu-0912-03,gpu-0912-04,gpu-0913-01   # nodes with GPU faults in October; drop those that work again
mkdir -p "$LIGHTNAV_OUTPUTS" "$LOGS"
# One shard of one condition: MODE SHARD SHARDS RUN EPISODES TIME
sub() { sbatch --account=$ACCOUNT --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=96G --time=$6 --exclude=$EXCLUDE \
  --job-name=lnm-$4-$2 --output=$LOGS/lnm-$4-$2-%j.out --export=ALL integrations/lightnav/slurm/memory_part.sbatch $1 $2 $3 $4 $5; }
```

Submit every job from the root of this clone: the job script finds the memory code there. Do not commit or push from the cluster unless agreed with Fangming.

## 3. Part A: build the LightNav-0 runtime (once, about an hour)

```bash
bash integrations/lightnav/setup_runtime.sh 2>&1 | tee $LOGS/setup_runtime.log
```

On the login node, with internet access. It checks that the 11 houses are in `VLN_SCENES_DIR`, clones LightNav-0 at the pinned commit and makes the patched copy `repo-mem`, builds both environments, downloads the checkpoint at the pinned revision, and fetches the official R2R-CE v1-3 episodes, which must match this project's by SHA-256. It succeeds when the log ends with `1839 episodes` and `done`. If Google Drive refuses the automatic download, put `R2R_VLNCE_v1-3.zip` from the VLN-CE data page into `$LIGHTNAV_ROOT/data/archives/` by hand and run the script again.

## 4. Part A: smoke test (about 30 minutes)

Every condition on the first 10 episodes of shard 0:

```bash
for m in standard nocache removed current black shuffle reverse; do sub $m 0 9 smoke_$m 10 00:30:00; done
```

Pass when, for all seven jobs, the log (`$LOGS/lnm-smoke_*.out`) ends with `client exit 0` and `10 .../results.jsonl`. A job that prints `the client would not import the patched samples.py` stopped before running anything: send its log. Then:

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/smoke_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/smoke_nocache "${runs[@]}" \
  --reference standard=$LIGHTNAV_OUTPUTS/smoke_standard --expected-episodes 10 --output $LIGHTNAV_OUTPUTS/smoke_report.json
```

Send the printed table and each job's run time (`sacct -j JOBID -o JobID,Elapsed,NodeList`). Ten episodes say nothing about the conditions; the smoke test only shows that every path runs and how long an episode takes without the cache.

## 5. Part A: full runs

Seven conditions, nine shards each (63 jobs). `standard` is LightNav-0 unchanged, with its cache: it shows that your runtime reproduces the LN-R record, and what dropping the cache changes.

```bash
for m in standard nocache removed current black shuffle reverse; do
  case $m in standard) t=01:00:00 ;; removed|current|black) t=03:00:00 ;; *) t=01:30:00 ;; esac   # adjust after the smoke test
  for s in 0 1 2 3 4 5 6 7 8; do sub $m $s 9 full_$m -1 $t; done
done
```

When a shard fails (node fault, time limit), delete only its folder and submit that shard again, and note the job ID and the reason:

```bash
rm -r $LIGHTNAV_OUTPUTS/full_removed/shard_3 && sub removed 3 9 full_removed -1 04:00:00
```

Never repeat a shard because of its result. Each condition is complete when its nine shards hold 1,839 episodes:

```bash
for m in standard nocache removed current black shuffle reverse; do printf '%-8s ' $m; cat $LIGHTNAV_OUTPUTS/full_$m/shard_*/results.jsonl | wc -l; done
```

## 6. Part A: analysis, and what to send back

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/full_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/full_nocache "${runs[@]}" \
  --reference standard=$LIGHTNAV_OUTPUTS/full_standard --expected-episodes 1839 \
  --output $LIGHTNAV_OUTPUTS/lightnav_memory_report.json | tee $LIGHTNAV_OUTPUTS/lightnav_memory_table.md
```

Send `lightnav_memory_report.json`, `lightnav_memory_table.md` and the job list (`sacct -u $USER -S 2026-11-03 -o JobID,JobName%30,State,Elapsed,NodeList`). Both files hold aggregates only. Keep the outputs themselves on the cluster; do not commit them.

## 7. Part B: build the StreamVLN runtime (once, a few hours)

Part B runs the paper's main navigator, StreamVLN ([protocol](experiments/2026-11-03_streamvln_memory_additions.md)); it can run in parallel with part A. In your clone, create `.local/paths.env` (git-ignored) and replace the placeholders:

```bash
export VLN_RUNTIME_ROOT=/your/folder/vln-runtime
export VLN_ENV_PREFIX="$VLN_RUNTIME_ROOT/envs/streamvln"
export VLN_STREAMVLN_ROOT="$VLN_RUNTIME_ROOT/src/StreamVLN"
export VLN_MAMBA_EXE=/path/to/micromamba
export MAMBA_ROOT_PREFIX=/your/folder/micromamba
export VLN_SLURM_ACCOUNT=your-project-account
export VLN_SLURM_EXCLUDE=gpu-0912-03,gpu-0912-04,gpu-0913-01
# The system libstdc++ is older than the environment's; without this, Habitat fails with "GLIBCXX_3.4.30 not found".
case ":${LD_PRELOAD:-}:" in
  *":$VLN_ENV_PREFIX/lib/libstdc++.so.6:"*) ;;
  *) export LD_PRELOAD="$VLN_ENV_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" ;;
esac
```

Then, on the login node, as the [reproduction guide](reproduce_final_system.md) (step 1) and `integrations/streamvln/README.md` describe:

```bash
source scripts/activate.sh
mkdir -p "$VLN_RUNTIME_ROOT/data" && ln -s "$VLN_SCENES_DIR" "$VLN_RUNTIME_ROOT/data/scene_datasets"   # your Matterport3D copy
python scripts/bootstrap_legacy.py
bash integrations/streamvln/scripts/setup_env.sh
source scripts/activate.sh
python integrations/streamvln/scripts/prepare_data.py
python integrations/streamvln/scripts/prepare_weights.py
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 01:00:00 -- --stage 20 --run-id check20 --procs-per-gpu 3
```

The last line is a check: 20 episodes must complete without a technical error (`cat $VLN_RUNTIME_ROOT/outputs/check20/rank_*.jsonl | grep -c '"completed"'` gives 20). Its scores mean nothing.

## 8. Part B: full runs

```bash
export VLN_HIDDEN_STATE_LAYERS=28   # records the hidden state the probe reads; decoding is unchanged
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- --stage full --run-id cvpr_uniform --procs-per-gpu 3
bash scripts/submit_legacy_slurm.sh --gpus-per-job 2 --cpus-per-gpu 12 --time 12:00:00 -- --stage full --run-id cvpr_none --procs-per-gpu 3 --memory-mode none
unset VLN_HIDDEN_STATE_LAYERS
bash scripts/submit_legacy_slurm.sh --cpus-per-gpu 12 --time 06:00:00 -- --stage full --run-id cvpr_oracle_distinct --procs-per-gpu 3 --memory-mode oracle_distinct
```

`cvpr_none` needs the launcher fix of 6 November, by which every rank renders on device 0, the only GPU it sees; with an older checkout the three ranks on its second GPU fail at their first episode (`unable to find CUDA device 1`) and the run stops at 920 episodes. A run started with `--sim-gpu-ids 0,0` resumes with or without that flag.

`cvpr_uniform` and `cvpr_oracle_distinct` take about 4 hours on one H200, `cvpr_none` about 8 hours on two (most of its episodes walk to the step limit). A job that ends before its episodes are done is submitted again with the same command and `--resume` added after `--` (for `cvpr_uniform` and `cvpr_none`, export `VLN_HIDDEN_STATE_LAYERS=28` first). Never repeat a run because of its result. Each run is complete when it holds 1,839 completed episodes:

```bash
for r in cvpr_uniform cvpr_none cvpr_oracle_distinct; do printf '%-22s ' $r; cat $VLN_RUNTIME_ROOT/outputs/$r/rank_*.jsonl | grep -c '"completed"'; done
```

## 9. Part B: analyses, and what to send back

On the login node, in the activated environment; `export_probe_gate.py` needs scikit-learn (`pip install scikit-learn` into the environment if it is missing).

```bash
source scripts/activate.sh
O=$VLN_RUNTIME_ROOT/outputs; A=$WORK/cvpr_analysis; mkdir -p $A
python scripts/analyze_memory_probe.py --baseline-run $O/cvpr_uniform --probe-run $O/cvpr_oracle_distinct --output-dir $A/oracle_distinct
python scripts/analyze_memory_probe.py --baseline-run $O/cvpr_uniform --probe-run $O/cvpr_none --output-dir $A/none
python scripts/summarize_memory_ladder.py $A/oracle_distinct/report.json $A/none/report.json --output $A/streamvln_additions.json | tee $A/streamvln_additions.md
python scripts/probe_geometry.py --own-outcomes --probe-run $O/cvpr_uniform --data-root $VLN_RUNTIME_ROOT/data --output $A/geometry_uniform.json
python scripts/probe_geometry.py --own-outcomes --probe-run $O/cvpr_none --data-root $VLN_RUNTIME_ROOT/data --output $A/geometry_none.json
python scripts/export_probe_gate.py --geometry $A/geometry_uniform.json --output $A/probe_uniform_l28.npz
python scripts/probe_memory_transfer.py --probe $A/probe_uniform_l28.npz --condition standard=$A/geometry_uniform.json \
  --condition removed=$A/geometry_none.json --output $A/probe_memory_transfer.json
```

Send `streamvln_additions.json`, `streamvln_additions.md`, `probe_memory_transfer.json`, `probe_uniform_l28.json` (the per-house probe report), the job list, and the per-episode results of `cvpr_uniform` (`$O/cvpr_uniform/rank_*.jsonl`), so that its episodes can be checked against the earlier H200 baseline. Keep everything else on the cluster.

## 9b. Part B: one more analysis (added 7 November)

**Update, 7 November:** this step was run under Fangming's account (a new removed-memory run with hidden states and the analysis below) and is complete; you need not run it. The commands stay here for reference.

The probes of step 9 were fitted on `cvpr_uniform` and find almost no arrival signal under `cvpr_none` (AUROC 0.54). This step asks whether the hidden state under `cvpr_none` still encodes arrival in another direction: it fits the same probes on the calls of `cvpr_none` itself, each house's probe on the other ten houses ([protocol](experiments/2026-11-03_streamvln_memory_additions.md#follow-up-analysis-specified-on-2026-11-07), last section). It needs no GPU and no new run, only the files that step 9 wrote. `export_probe_gate.py` holds all hidden states of `cvpr_none` in memory, about five times those of `cvpr_uniform`, so it runs as a CPU job instead of on the login node:

```bash
cd VLM-Navigation && git pull
source scripts/activate.sh
A=$WORK/cvpr_analysis
sbatch --account=$VLN_SLURM_ACCOUNT --partition=prod --cpus-per-task=32 --mem=128G --time=02:00:00 \
  --job-name=probe-none --output=$A/probe_none_%j.log --wrap "
python scripts/export_probe_gate.py --geometry $A/geometry_none.json --output $A/probe_none_l28.npz &&
python scripts/probe_memory_transfer.py --probe $A/probe_none_l28.npz --condition removed=$A/geometry_none.json \
  --condition standard=$A/geometry_uniform.json --output $A/probe_none_transfer.json"
```

The job should take well under an hour; its log is `$A/probe_none_<job id>.log`. Send `probe_none_transfer.json` and `probe_none_l28.json` (the per-house report); both hold aggregates only.

## 10. Rules

- Do not change code on the cluster; changes go through this repository.
- The protocol is fixed in the record: no condition is added, dropped or repeated because of its results.
- Exclude the faulty nodes; there is no need to report them to the HPC support.
- Write only into your own folders.
