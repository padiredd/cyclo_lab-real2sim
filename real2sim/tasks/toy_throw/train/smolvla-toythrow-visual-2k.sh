#!/bin/bash
# SmolVLA (10-step flow matching) on the toy-throw visual-DR set, with Omkar's tutorial settings
# (github.com/omkarpatil18/lerobot-ffw-tutorial smolvla_ffw.yaml + train_model.py):
#   fine-tuned from lerobot/smolvla_base, chunk_size 5, n_action_steps 5, batch 16, 20k steps, save every 10k, seed 42,
#   num_workers 8, the policy's training preset (use_policy_training_preset: true), num_steps 10 (SmolVLA default).
# Differences: our dataset; no wandb (his config logs to his account); --rename_map, because LeRobot 0.6.1 checks the
# pretrained camera names (camera1-3; the tutorial's 2025 LeRobot did not check).
# Usage: real2sim/tasks/toy_throw/train/smolvla-toythrow-visual-2k.sh GPU
cd /mount/scratch4/prabhath/cyclo_lab
RUN=smolvla-toythrow-visual-2k
CUDA_VISIBLE_DEVICES=${1:-1} WANDB_MODE=disabled HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_DISABLE_PROGRESS_BARS=1 \
nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/lerobot-train \
  --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --policy.device=cuda \
  --policy.chunk_size=5 --policy.n_action_steps=5 \
  --dataset.repo_id=local/toy-throw-visual-2k-3cam --dataset.root=data_local/lerobot/toy-throw-visual-2k-3cam \
  --rename_map='{"observation.images.rgb.cam_left_head": "observation.images.camera1", "observation.images.rgb.cam_left_wrist": "observation.images.camera2", "observation.images.rgb.cam_right_wrist": "observation.images.camera3"}' \
  --batch_size=16 --steps=20000 --save_freq=10000 --log_freq=50 --num_workers=8 --seed=42 --wandb.enable=false \
  --output_dir=checkpoints_train/$RUN --job_name=smolvla_toythrow_visual_2k > checkpoints_train/$RUN.log 2>&1 < /dev/null &
echo "started $RUN on GPU ${1:-1}, log checkpoints_train/$RUN.log"
