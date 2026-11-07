#!/bin/bash
# CVPR memory study, record 2026-11-03_streamvln_memory_additions, follow-up analysis (specified 2026-11-07; runbook step
# 9b), run under our own account: the removed-memory condition again with layer-28 hidden states (released checkpoint,
# checkout VLM-Navigation-v14), in 27 parts of about 68 val-unseen episodes (one H200, three processes, one-hour limit,
# faulty nodes excluded); then a per-episode check against HPC-M3, the probe geometry, the per-house probes fitted on
# these calls and on the standard run's calls (SV2 probe runs probe_m1_a/b/c), and their scores under both conditions.
# Every step checks its outcome; the chain stops with a log line at the first unexpected state. Runs under nohup from a
# `git archive` export of the commit it belongs to (its sha in the export's COMMIT file); see README.md beside it.
# As run on 2026-11-07, except that the site settings below became variables and the helpers are read from the export.
set -uo pipefail
F=${VLN_WORK_ROOT:?set VLN_WORK_ROOT to your own work folder on the cluster}
ACCOUNT=${VLN_SLURM_ACCOUNT:?set VLN_SLURM_ACCOUNT to the Slurm account to charge}
EXCLUDE=${VLN_SLURM_EXCLUDE:-}
PY=${VLN_PROBE_PYTHON:?set VLN_PROBE_PYTHON to a Python with NumPy and scikit-learn}
W=${VLN_STEP9B_ROOT:-$F/cvpr9b}; A=$W/analysis; M=$W/manifests; L=$W/logs
V=${VLN_EVAL_CHECKOUT:-$F/VLM-Navigation-v14}; C=${VLN_CODE_EXPORT:-$F/VLM-Navigation-c9b}; O=$F/vln-runtime-v14/outputs
H=$C/integrations/streamvln/cvpr
MF=$F/vln-runtime-v14/configs/manifests; M3=$F/vln-runtime/outputs/hpc_m3_none_full
UG=${VLN_STANDARD_GEOMETRY:-$F/judge35/analysis/probe_geometry_abc.json}
mkdir -p $A $M $L
me=$(id -un)
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
stop() { log "STOP: $*"; exit 1; }
queued() { squeue -u "$me" -h -o '%j' < /dev/null 2>/dev/null | grep -q -- "$1"; }
wait_name() { while queued "$1"; do sleep 60; done; }
wait_job() { while squeue -j "$1" -h < /dev/null 2>/dev/null | grep -q .; do sleep 60; done; }
evalenv() { cd $V && unset VLN_MODEL_DIR && export VLN_HIDDEN_STATE_LAYERS=28 && source scripts/activate.sh > /dev/null; }
parts() { for t in a b c; do for i in 1 2 3; do for j in 1 2 3; do echo $t$i$j; done; done; done; }
submit() {  # submit one part; extra run_legacy.sh arguments follow the part
  local p=$1; shift
  sbatch --parsable --account=$ACCOUNT --job-name=vln-c9b_none_$p --gres=gpu:1 --cpus-per-task=3 --mem=128G \
    --time=01:00:00 ${EXCLUDE:+--exclude=$EXCLUDE} --output=$F/vln-runtime-v14/logs/slurm/%x-%j.out \
    integrations/streamvln/slurm/eval.sbatch --run-id c9b_none_$p --manifest $M/c9b_$p.json --procs-per-gpu 3 \
    --memory-mode none "$@" < /dev/null
}

log "chain start: code $(cat $C/COMMIT), eval checkout $(git -C $V rev-parse --short HEAD)"
for t in a b c; do for i in 1 2 3; do for j in 1 2 3; do
  m=$M/c9b_$t$i$j.json
  [[ -e $m ]] || python3 $C/scripts/subset_manifest.py --manifest $MF/probe_${t}_p$i.json --part "$j/3" --output $m \
    < /dev/null > /dev/null || stop "manifest $t$i$j"
done; done; done
n=$(python3 - $M/c9b_*.json <<'PY'
import json, sys
keys = [(e['scene_id'], str(e['episode_id'])) for m in sys.argv[1:] for e in json.load(open(m))['episodes']]
print(len(keys), len(set(keys)))
PY
)
log "manifests: 27 parts, episodes and distinct episodes: $n"
[[ $n == "1839 1839" ]] || stop "the 27 manifests do not cover the 1,839 episodes exactly once"
( evalenv
  for p in a11 b11 c11; do
    bash scripts/run_legacy.sh --launcher procs --gpus 0 --run-id preflight_c9b_$p --manifest $M/c9b_$p.json \
      --procs-per-gpu 3 --memory-mode none --preflight-only > $L/preflight_$p.log 2>&1 < /dev/null || { echo "preflight $p"; exit 1; }
  done ) || stop "preflight (see $L/preflight_*.log)"
log "preflight passed (released checkpoint: $(cd $V && source scripts/activate.sh > /dev/null && readlink -f $VLN_MODEL_DIR | sed 's#.*/##'))"
( evalenv
  for p in $(parts); do
    [[ ! -e $O/c9b_none_$p ]] || { echo "outputs/c9b_none_$p exists"; exit 1; }
    submit $p || { echo "submit $p"; exit 1; }
  done ) > $L/jobs_round1.txt 2>&1 || stop "submission ($(tail -1 $L/jobs_round1.txt))"
log "submitted 27 parts: $(tr '\n' ' ' < $L/jobs_round1.txt)"
for round in 1 2 3; do
  sleep 60; wait_name "vln-c9b_none_"
  todo=(); for p in $(parts); do python3 $H/check_part.py $O/c9b_none_$p $M/c9b_$p.json > /dev/null || todo+=($p); done
  log "round $round ended: ${#todo[@]} parts incomplete ${todo[*]:-}"
  ((${#todo[@]} == 0)) && break
  ((round == 3)) && stop "parts still incomplete after two resumes: ${todo[*]}"
  ( evalenv; for p in "${todo[@]}"; do submit $p --resume || { echo "resubmit $p"; exit 1; }; done ) \
    > $L/jobs_round$((round + 1)).txt 2>&1 || stop "resubmission"
  log "resumed: $(tr '\n' ' ' < $L/jobs_round$((round + 1)).txt)"
done
log "all 27 parts complete: $(for p in $(parts); do python3 $H/check_part.py $O/c9b_none_$p $M/c9b_$p.json; done | awk -F/ '{a+=$1; b+=$2} END {print a "/" b}')"
log "against HPC-M3: $(python3 $H/compare_episodes.py $A/c9b_none_vs_m3.json $M3 $(for p in $(parts); do echo $O/c9b_none_$p; done))"
( evalenv
  python $C/scripts/probe_geometry.py --own-outcomes $(for p in $(parts); do echo --probe-run $O/c9b_none_$p; done) \
    --data-root $F/vln-runtime/data --output $A/geometry_none.json < /dev/null > $L/geometry_none.log 2>&1 ) \
  || stop "geometry (see $L/geometry_none.log)"
log "geometry: $(tail -1 $L/geometry_none.log)"
sbatch --parsable --job-name=c9b-probes --partition=prod --account=$ACCOUNT --nodes=1 --ntasks=1 --cpus-per-task=64 \
  --mem=256G --time=03:00:00 --output=$L/%x-%j.out --wrap "set -e; export OMP_NUM_THREADS=64
$PY $C/scripts/export_probe_gate.py --geometry $A/geometry_none.json --output $A/probe_none_l28.npz
$PY $C/scripts/export_probe_gate.py --geometry $UG --output $A/probe_uniform_l28.npz
$PY $C/scripts/probe_memory_transfer.py --probe $A/probe_none_l28.npz --condition removed=$A/geometry_none.json --condition standard=$UG --output $A/probe_none_transfer.json
$PY $C/scripts/probe_memory_transfer.py --probe $A/probe_uniform_l28.npz --condition standard=$UG --condition removed=$A/geometry_none.json --output $A/probe_uniform_transfer.json" \
  < /dev/null > $A/probe_job.txt 2>&1 || stop "probe job submission"
job=$(cat $A/probe_job.txt); log "probe job $job submitted"; sleep 60; wait_job $job
for f in probe_none_l28.npz probe_uniform_l28.npz probe_none_transfer.json probe_uniform_transfer.json; do
  [[ -s $A/$f ]] || stop "missing $f (see $L/c9b-probes-$job.out)"
done
for f in probe_none_transfer probe_uniform_transfer; do
  log "$f: $($PY - $A/$f.json <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for name, c in d['conditions'].items():
    per = [v for v in c['auroc_within_3m_per_house'].values() if v is not None]
    print(f"{name}: AUROC {c['auroc_within_3m']:.3f} (houses {min(per):.2f}-{max(per):.2f}), "
          f"above 0.5 near goal at the limit {c['share_of_those_calls_scored_above_half']}, stop AUROC {c['auroc_correct_vs_wrong_stop']}", end='; ')
PY
)"
done
log "chain done"
