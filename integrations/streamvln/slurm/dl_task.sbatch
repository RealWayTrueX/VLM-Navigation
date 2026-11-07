#!/bin/bash
# Jobs of the DAgger rounds (DL and DL2 records). Submit with scripts/submit_dl.sh.
#   expert K I [I ...]  expert trajectories, parts I of K, one process per part
#   dagger K I [I ...]  DAgger trajectories with the model of VLN_MODEL_DIR (DL: the released checkpoint; DL2: the
#                       round-1 model), parts I of K, one process per part; with VLN_DAGGER_ALPHA set, the changed
#                       collector of adaptive_dagger.py (DL5)
#   train MINUTES KE KD LoRA training with the protocol's settings on the KE expert parts and the KD parts of every
#                       dagger* folder of VLN_DL_ROOT (DAgger parts repeated by mix_folders.py); stops and saves after
#                       MINUTES, resumes in the next job. On G GPUs it runs G processes with gradient accumulation 8/G,
#                       so that 16 sequences make one optimizer step. Once the adapter is COMPLETE, a train job skips
#                       training and merges it into models/streamvln_v1_3_dl
# Paths: VLN_DL_ROOT (data, outputs and the training environment of the record) comes from .local/paths.env;
# VLN_STREAMVLN_ROOT must be the clean upstream checkout of the record's runtime root.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/activate.sh
: "${VLN_DL_ROOT:?Set VLN_DL_ROOT in .local/paths.env}"
vendor=${VLN_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}
[[ -f "$vendor" ]] && export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
echo "host=$(hostname) job=$SLURM_JOB_ID cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-} cpus=$(nproc)"
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version --format=csv,noheader
py=$VLN_DL_ROOT/venv/bin/python
up=$VLN_STREAMVLN_ROOT
code=$VLN_LEGACY_CODE_ROOT/training
( cd "$up" && echo "upstream $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)" )
logs=$VLN_DL_ROOT/logs/$SLURM_JOB_ID
mkdir -p "$logs"
task=${1:?task}; shift
case $task in
  expert|dagger)
    count=${1:?part count}; shift
    (($#)) || { echo 'no parts given' >&2; exit 2; }
    pids=()
    for index in "$@"; do
      if [[ $task == expert ]]; then
        "$py" "$code/generate_expert.py" --upstream "$up" --config "$up/config/vln_r2r.yaml" \
          --scenes-dir "$VLN_RUNTIME_ROOT/data/scene_datasets" --data "$VLN_DL_ROOT/data/train/train.json.gz" \
          --output "$VLN_DL_ROOT/expert" --part "$index/$count" > "$logs/expert_$index.log" 2>&1 < /dev/null &
      else
        "$py" "$code/collect_dagger.py" --upstream "$up" --config "$up/config/vln_dagger.yaml" \
          --scenes-dir "$VLN_RUNTIME_ROOT/data/scene_datasets" --data "$VLN_DL_ROOT/data/train/train.json.gz" \
          --expert "$VLN_DL_ROOT/expert" --model "$VLN_MODEL_DIR" --output "$VLN_DL_ROOT/dagger" \
          --part "$index/$count" ${VLN_DAGGER_ALPHA:+--adaptive-alpha "$VLN_DAGGER_ALPHA"} \
          > "$logs/dagger_$index.log" 2>&1 < /dev/null &
      fi
      pids+=($!)
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    for index in "$@"; do tail -n 1 "$logs/${task}_$index.log"; done
    exit $status
    ;;
  train)
    minutes=${1:?minutes}; expert_parts=${2:?expert parts}; dagger_parts=${3:?dagger parts}; shift 3
    # upstream's train() picks the tokenizer by the checkpoint path, which must contain 'qwen' (as the released name does)
    base=$VLN_DL_ROOT/models/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3
    [[ $(readlink -f "$base") == "$(readlink -f "$VLN_MODEL_DIR")" ]] || { echo "$base must link to $VLN_MODEL_DIR" >&2; exit 2; }
    adapter=$VLN_DL_ROOT/adapter
    merged=$VLN_DL_ROOT/models/streamvln_v1_3_dl
    if [[ -f $adapter/COMPLETE ]]; then
      echo "training complete: $(cat "$adapter/COMPLETE")"
    else
      rounds=(); for d in "$VLN_DL_ROOT"/dagger*; do rounds+=(--dagger "$d"); done
      folders=$("$py" "$code/mix_folders.py" --expert "$VLN_DL_ROOT/expert" "${rounds[@]}" \
        --expert-parts "$expert_parts" --dagger-parts "$dagger_parts" --summary "$VLN_DL_ROOT/mix.json")
      gpus=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES:-0}" | grep -c .)
      (( 8 % gpus == 0 )) || { echo "gradient accumulation 8/$gpus is not whole" >&2; exit 2; }
      launch=("$py"); (( gpus > 1 )) && launch=("$py" -m torch.distributed.run --standalone --nproc_per_node "$gpus")
      # The protocol's settings (DL record, "Training (DL-T)"); extra arguments only for pipeline tests.
      "${launch[@]}" "$code/train_lora.py" --upstream "$up" --budget-minutes "$minutes" \
        --model_name_or_path "$base" --version qwen_1_5 --video_folder "$folders" \
        --group_by_task False --num_history 8 --num_future_steps 4 --num_frames 32 --data_augmentation True \
        --mm_tunable_parts mm_lora_layer --lora_enable True --lora_r 64 --lora_alpha 128 --lora_dropout 0.05 \
        --vision_tower "${VLN_VISION_TOWER:?Set VLN_VISION_TOWER}" --mm_projector_type mlp2x_gelu \
        --mm_vision_select_layer -2 --mm_use_im_start_end False --mm_use_im_patch_token False \
        --image_aspect_ratio anyres_max_9 --image_grid_pinpoints '(1x1),...,(6x6)' --bf16 True --tf32 True \
        --output_dir "$adapter" --num_train_epochs 1 --per_device_train_batch_size 2 \
        --gradient_accumulation_steps $((8 / gpus)) --learning_rate 1e-4 --weight_decay 0. --warmup_ratio 0.03 \
        --lr_scheduler_type cosine --logging_steps 10 --save_strategy steps --save_steps 200 \
        --save_total_limit 2 --model_max_length 32768 --gradient_checkpointing True \
        --dataloader_num_workers 8 --lazy_preprocess True --torch_compile False --dataloader_drop_last True \
        --report_to none --seed 42 "$@" < /dev/null
    fi
    # merged once, after the last step; a folder left without merge.json stops the merge (it refuses to overwrite)
    if [[ -f $adapter/COMPLETE && ! -f $merged/merge.json ]]; then
      "$py" "$code/merge_lora.py" --upstream "$up" --base "$VLN_MODEL_DIR" --adapter "$adapter" --output "$merged" < /dev/null
    fi
    ;;
  *) echo "unknown task $task" >&2; exit 2;;
esac
