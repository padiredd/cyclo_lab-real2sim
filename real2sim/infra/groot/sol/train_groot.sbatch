#!/bin/bash
# Generic GR00T N1.7 fine-tune on one Sol A100 80 GB (2026-10-31), same launch as real2sim/infra/groot/train_groot_topdown.sh.
# usage: sbatch --job-name=<name> train_groot.sbatch <dataset dir name under /scratch/padiredd/groot/data> <run name> <aug: heavy|default> <state noise deg: 0|1> [max_steps] [global_batch]
#   heavy  = colour jitter 0.4/0.4/0.5/0.1 + 5 deg random rotation (the local clean-set run); default = the repo's 0.3/0.4/0.5/0.08 + random crop
#   state noise = our hook in processing_gr00t_n1d7.py (state_noise_hook.patch, env vars), 1 deg on the 7 left-arm joints
# Recipe otherwise = repo default: global batch 32, lr 1e-4 cosine, wd 1e-5, warmup 5 %, projector + action head tuned,
# backbone frozen, state dropout 0.2; 100k steps, checkpoint every 20k (keep 5). Rate on Sol: ~0.68 s/step with 16 CPUs / 8
# loader workers (loader-bound); this script asks for 24 CPUs / 12 workers.
# Account: the class allocation (user 2026-10-31; fair share 0.99 vs 0.83 on grp_ngopala6). QOS class = max 2 running / 10
# submitted jobs per user, public partition only. sacctmgr says 1-day wall limit, but test submissions are refused above
# 16 h (2026-10-31), so 16 h here: a 100k-step GR00T run (~19 h at 0.68 s/step) does NOT fit; use grp_ngopala6 + qos public.
#SBATCH --partition=public
#SBATCH --account=class_cse59818158spring2026
#SBATCH --qos=class
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/groot_%x_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/groot_%x_%j.out
set -euo pipefail
DATASET_NAME=$1; RUN=$2; AUG=${3:-default}; NOISE=${4:-0}; STEPS=${5:-100000}; GBS=${6:-32}
G=/scratch/padiredd/groot
REPO=$G/Isaac-GR00T-n1.7
DATA=$G/data/$DATASET_NAME
OUT=$G/runs/$RUN

module load gcc/12.5.0 cuda-12.8.1-gcc-12.1.0
export LD_LIBRARY_PATH=$G/ffmpeg/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=$G/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
if [ "$NOISE" != "0" ]; then
    export GR00T_STATE_NOISE_RAD=$(python3 -c "import math; print(math.radians($NOISE))") GR00T_STATE_NOISE_KEYS=arm_left GR00T_STATE_NOISE_DIMS=7
fi
AUG_ARGS=""
if [ "$AUG" = "heavy" ]; then
    AUG_ARGS="--color_jitter_params brightness 0.4 contrast 0.4 saturation 0.5 hue 0.1 --random_rotation_angle 5"
fi
cp $G/cyclo/modality.json $DATA/meta/modality.json
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "host $(hostname)  dataset $DATA  run $RUN  aug $AUG  state noise ${NOISE} deg  steps $STEPS  batch $GBS"

cd $REPO
PATH=$REPO/.venv/bin:$PATH .venv/bin/python gr00t/experiment/launch_finetune.py \
  --base_model_path nvidia/GR00T-N1.7-3B \
  --dataset_path $DATA \
  --embodiment_tag NEW_EMBODIMENT \
  --modality_config_path $G/cyclo/ffw_bg2_pick_cube_3cam_config.py \
  --num_gpus 1 \
  --output_dir $OUT \
  --experiment_name $RUN \
  --save_steps 20000 \
  --save_total_limit 5 \
  --max_steps $STEPS \
  --warmup_ratio 0.05 \
  --weight_decay 1e-5 \
  --learning_rate 1e-4 \
  --global_batch_size $GBS \
  $AUG_ARGS \
  --dataloader_num_workers 12 \
  --shard_size 1024 \
  --num_shards_per_epoch 100000 \
  --episode_sampling_rate 0.1
echo "EXIT=$?"
