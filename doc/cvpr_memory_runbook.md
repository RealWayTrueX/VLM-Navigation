# CVPR memory study: cluster runbook

English | [简体中文](cvpr_memory_runbook.zh-CN.md)

This runbook is for a team member who runs the cluster jobs of the CVPR 2027 memory study ("What Does a Video-LLM Navigator Read from Its Memory?") under their own accounts. Everything is downloaded and built in your own folders; nothing is read from other members' folders. Work on branch `hpc-madar` and pull before every step; new steps are added here as their code lands. Results go back to Fangming, who records them. The paper deadline is 16 November (AoE), so the full runs of step 5 should finish by about 8 November.

What the paper still needs, and the state of each part:

| Part | Runs | State |
| --- | --- | --- |
| StreamVLN memory ladder, all nine conditions on the H200 | done (HPC record, M1–M3) | summary in `doc/analysis/g1_h200_ladder.json` |
| Second navigator: LightNav-0 under seven memory conditions | steps 1–6 below | **ready to run** ([protocol](experiments/2026-11-03_lightnav_memory.md)) |
| StreamVLN: True-route pick that must choose different frames | one full run | code to come |
| StreamVLN: hidden-state probe under Removed | one run with state dumps | code to come |
| StreamVLN: training with the memory block randomly removed | two LoRA trainings, tests on one third | code to come |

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

## 3. Build the runtime (once, about an hour)

```bash
bash integrations/lightnav/setup_runtime.sh 2>&1 | tee $LOGS/setup_runtime.log
```

On the login node, with internet access. It checks that the 11 houses are in `VLN_SCENES_DIR`, clones LightNav-0 at the pinned commit and makes the patched copy `repo-mem`, builds both environments, downloads the checkpoint at the pinned revision, and fetches the official R2R-CE v1-3 episodes, which must match this project's by SHA-256. It succeeds when the log ends with `1839 episodes` and `done`. If Google Drive refuses the automatic download, put `R2R_VLNCE_v1-3.zip` from the VLN-CE data page into `$LIGHTNAV_ROOT/data/archives/` by hand and run the script again.

## 4. Smoke test (about 30 minutes)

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

## 5. Full runs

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

## 6. Analysis, and what to send back

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/full_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/full_nocache "${runs[@]}" \
  --reference standard=$LIGHTNAV_OUTPUTS/full_standard --expected-episodes 1839 \
  --output $LIGHTNAV_OUTPUTS/lightnav_memory_report.json | tee $LIGHTNAV_OUTPUTS/lightnav_memory_table.md
```

Send `lightnav_memory_report.json`, `lightnav_memory_table.md` and the job list (`sacct -u $USER -S 2026-11-03 -o JobID,JobName%30,State,Elapsed,NodeList`). Both files hold aggregates only. Keep the outputs themselves on the cluster; do not commit them.

## 7. Rules

- Do not change code on the cluster; changes go through this repository.
- The protocol is fixed in the record: no condition is added, dropped or repeated because of its results.
- Exclude the faulty nodes; there is no need to report them to the HPC support.
- Write only into your own folders.
