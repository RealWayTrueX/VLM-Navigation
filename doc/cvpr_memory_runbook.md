# CVPR memory study: cluster runbook

English | [简体中文](cvpr_memory_runbook.zh-CN.md)

This runbook is for a team member who submits the cluster jobs of the CVPR 2027 memory study ("What Does a Video-LLM Navigator Read from Its Memory?"). Work on branch `hpc-madar` and pull before every step; new steps are added here as their code lands. Results go back to Fangming, who records them. The paper deadline is 16 November (AoE), so the full runs of step 4 should finish by about 8 November.

What the paper still needs, and the state of each part:

| Part | Runs | State |
| --- | --- | --- |
| StreamVLN memory ladder, all nine conditions on the H200 | done (HPC record, M1–M3) | summary in `doc/analysis/g1_h200_ladder.json` |
| Second navigator: LightNav-0 under six memory conditions | steps 1–5 below | **ready to run** ([protocol](experiments/2026-11-03_lightnav_memory.md)) |
| StreamVLN: True-route pick that must choose different frames | one full run | code to come |
| StreamVLN: hidden-state probe under Removed | one run with state dumps | code to come |
| StreamVLN: training with the memory block randomly removed | two LoRA trainings, tests on one third | code to come |

## 1. What you need

You work under your own cluster account and your own GitHub account throughout: your own `--account`, and your own
folders for the clone, the outputs and the logs. The shared runtime is only read, never written.

- A cluster account that can submit to the `gpu` partition, and your project account name for `--account`.
- Access to this private GitHub repository (team members have it; anyone else asks its owner for an invitation), and a way to
  clone it on the cluster's login node: an SSH key added to your GitHub account, or `gh auth login` or a personal access
  token for HTTPS.
- Four values that Fangming sends separately (they are not written in this repository): `LIGHTNAV_ROOT`, the LightNav-0 runtime of the LN-R record (the pinned repository, the patched copy `repo-mem`, two environments, the checkpoint, the data folder); `VLN_SCENES_DIR`, the scene datasets; `LNR_OUTPUTS`, the outputs of the LN-R run; and the faulty GPU nodes to exclude.
- Read access to the first three. Check it with:

```bash
ls "$LIGHTNAV_ROOT"/repo-mem/src/lightnav/inference/samples.py "$LIGHTNAV_ROOT"/env_client/bin/python \
   "$LIGHTNAV_ROOT"/checkpoints/LightNav-0/eval_config.json "$VLN_SCENES_DIR"/mp3d "$LNR_OUTPUTS"/shard_0/results.jsonl
```

If any of them cannot be read, ask Fangming to give your cluster user read access to those folders; this is the fastest
way, and the scenes cannot be rebuilt without the Matterport3D licence. Only if that is not possible, build your own
runtime (section 7).

## 2. Code and variables

```bash
cd /path/to/a/folder/of/yours      # on the cluster's login node; never inside LIGHTNAV_ROOT
git clone -b hpc-madar git@github.com:RealWayTrueX/VLM-Navigation.git   # private repository; or https://github.com/RealWayTrueX/VLM-Navigation.git
cd VLM-Navigation && git pull     # pull again before every step of this runbook
python3 -m unittest tests.test_lightnav_memory_conditions tests.test_analyze_lightnav_memory   # 11 tests, OK
```

Put the values in a file outside the repository, for example `~/cvpr.env`, and source it in every shell:

```bash
export ACCOUNT=...                 # your project account
export LIGHTNAV_ROOT=...           # from Fangming
export VLN_SCENES_DIR=...          # from Fangming
export LNR_OUTPUTS=...             # from Fangming
export EXCLUDE=...                 # faulty nodes, from Fangming, comma-separated
export LIGHTNAV_OUTPUTS=$HOME/cvpr/lightnav_memory   # any writable folder of yours
export LOGS=$HOME/cvpr/logs
mkdir -p "$LIGHTNAV_OUTPUTS" "$LOGS"
# One shard of one condition: MODE SHARD SHARDS RUN EPISODES TIME
sub() { sbatch --account=$ACCOUNT --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=96G --time=$6 --exclude=$EXCLUDE \
  --job-name=lnm-$4-$2 --output=$LOGS/lnm-$4-$2-%j.out --export=ALL integrations/lightnav/slurm/memory_part.sbatch $1 $2 $3 $4 $5; }
```

Submit every job from the root of this clone: the job script finds the memory code there. It never writes into
`LIGHTNAV_ROOT`. Do not commit or push from the cluster unless agreed with Fangming.

## 3. Smoke test (about 30 minutes)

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

## 4. Full runs

Six conditions, nine shards each (54 jobs). `standard` is not run again: the LN-R run is its reference.

```bash
for m in nocache removed current black shuffle reverse; do
  case $m in removed|current|black) t=03:00:00 ;; *) t=01:30:00 ;; esac   # adjust after the smoke test
  for s in 0 1 2 3 4 5 6 7 8; do sub $m $s 9 full_$m -1 $t; done
done
```

When a shard fails (node fault, time limit), delete only its folder and submit that shard again, and note the job ID and the reason:

```bash
rm -r $LIGHTNAV_OUTPUTS/full_removed/shard_3 && sub removed 3 9 full_removed -1 04:00:00
```

Never repeat a shard because of its result. Each condition is complete when its nine shards hold 1,839 episodes:

```bash
for m in nocache removed current black shuffle reverse; do printf '%-8s ' $m; cat $LIGHTNAV_OUTPUTS/full_$m/shard_*/results.jsonl | wc -l; done
```

## 5. Analysis, and what to send back

```bash
runs=(); for m in removed current black shuffle reverse; do runs+=(--run $m=$LIGHTNAV_OUTPUTS/full_$m); done
python3 scripts/analyze_lightnav_memory.py --baseline nocache=$LIGHTNAV_OUTPUTS/full_nocache "${runs[@]}" \
  --reference standard=$LNR_OUTPUTS --expected-episodes 1839 --output $LIGHTNAV_OUTPUTS/lightnav_memory_report.json \
  | tee $LIGHTNAV_OUTPUTS/lightnav_memory_table.md
```

Send `lightnav_memory_report.json`, `lightnav_memory_table.md` and the job list (`sacct -u $USER -S 2026-11-03 -o JobID,JobName%30,State,Elapsed,NodeList`). Both files hold aggregates only. Keep the outputs themselves on the cluster; do not commit them.

## 6. Rules

- Do not change code on the cluster; changes go through this repository.
- The protocol is fixed in the record: no condition is added, dropped or repeated because of its results.
- Exclude the faulty nodes; there is no need to report them to the HPC support.
- Write only into your own folders.

## 7. Building your own runtime (only when section 1's check fails)

```bash
LIGHTNAV_ROOT=$HOME/cvpr/lightnav MICROMAMBA=/path/to/micromamba R2R_VAL_UNSEEN=/path/to/val_unseen.json.gz \
  bash integrations/lightnav/setup_runtime.sh
```

It clones LightNav-0 at the pinned commit, makes the patched copy, builds both environments (about an hour, on a login node with internet), downloads the checkpoint at the pinned revision and prepares the data folder. The R2R-CE episodes and the scenes still need read access. Then set `LIGHTNAV_ROOT` to the new folder and start at section 3.
