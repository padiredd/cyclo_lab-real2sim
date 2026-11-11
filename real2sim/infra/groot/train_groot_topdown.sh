#!/usr/bin/env bash
# Fine-tune GR00T N1.7 on the 500-episode top-down block-pick set (user 2026-10-30): 100k steps, checkpoint every 20k,
# all three cameras, heavy image augmentation (strong colour jitter + 5 deg random rotation on top of the repo's random
# crop) and 1 deg Gaussian noise on the left arm's joint state (our hook in processing_gr00t_n1d7.py, env vars).
# Recipe otherwise = Omkar's train_groot.sh / the reference checkpoint: global batch 32, lr 1e-4 cosine, wd 1e-5,
# warmup 5 %, projector + diffusion head tuned, state dropout 0.2 (repo default).
# usage: train_groot_topdown.sh <gpu> [max_steps] [global_batch]      (host, from anywhere)
set -euo pipefail
GPU=$1; STEPS=${2:-100000}; GBS=${3:-32}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)   # repo root
G=$REPO/data_local/groot/Isaac-GR00T-n1.7           # our clone of omkarpatil18/Isaac-GR00T-n1.7 (e81d02b) + state-noise hook
PY=/mount/scratch4/omkar/datasets/envs/groot/bin/python
DATASET=$REPO/data_local/lerobot/pick-cube-topdown-25cm-500-3cam_v21
OUT=$REPO/checkpoints_train/groot-pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg
mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=$GPU TOKENIZERS_PARALLELISM=false
export GR00T_STATE_NOISE_RAD=0.017453 GR00T_STATE_NOISE_KEYS=arm_left GR00T_STATE_NOISE_DIMS=7
cd $G
exec $PY gr00t/experiment/launch_finetune.py \
  --base_model_path nvidia/GR00T-N1.7-3B \
  --dataset_path $DATASET \
  --embodiment_tag NEW_EMBODIMENT \
  --modality_config_path $REPO/real2sim/infra/groot/ffw_bg2_pick_cube_3cam_config.py \
  --num_gpus 1 \
  --output_dir $OUT \
  --experiment_name groot_pick_cube_topdown_25cm_500 \
  --save_steps 20000 \
  --save_total_limit 5 \
  --max_steps $STEPS \
  --warmup_ratio 0.05 \
  --weight_decay 1e-5 \
  --learning_rate 1e-4 \
  --global_batch_size $GBS \
  --color_jitter_params brightness 0.4 contrast 0.4 saturation 0.5 hue 0.1 \
  --random_rotation_angle 5 \
  --dataloader_num_workers 4 \
  --shard_size 1024 \
  --num_shards_per_epoch 100000 \
  --episode_sampling_rate 0.1 > $OUT.log 2>&1
