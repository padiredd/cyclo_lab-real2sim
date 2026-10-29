#!/usr/bin/env bash
# DR model under randomization, same protocol as run_evals_rest.sh (50 eps DDPM with video, then DDIM-10 without;
# board, block in the 10x10 cm training box, seed 0) plus --dr:
#   GPU 4: --dr_split train   (textures seen in training)
#   GPU 5: --dr_split heldout (7 textures the policy never saw)
# Progress: dr_train/evals.log
#   setsid nohup data_collection/dr_train/run_evals_dr.sh > /dev/null 2>&1 &
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # repo root, wherever the repo is cloned
LOG=data_collection/dr_train/evals.log
CK=checkpoints_train/pick-cube-lime-sim-250-board-dr-3cam-dp/checkpoints/100000/pretrained_model
say() { echo "$(date '+%F %T %Z') $*" >> $LOG; }

eval_pair() {  # gpu name split
  local a="--checkpoint $CK --episodes 50 --board --centre 0.48 0.19 --jitter 0.05 --dr --dr_split $3"
  say "GPU $1: $2 DDPM"
  docker exec cyclo_lab bash -c "data_collection/run_rollout.sh $1 $2_ddpm50 $a" >> $LOG 2>&1
  say "GPU $1: $2 DDIM-10"
  docker exec cyclo_lab bash -c "data_collection/run_rollout.sh $1 $2_ddim10_50 $a --sampler ddim --no_video" >> $LOG 2>&1
  say "GPU $1: $2 done"
}

say "queued DR-randomized evals"
eval_pair 4 board250_dr_3cam_drtrain train &
eval_pair 5 board250_dr_3cam_drheldout heldout &
wait
say "all DR-randomized evals finished"
