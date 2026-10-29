#!/usr/bin/env bash
# State-noise runs A (GPU 4) and B (GPU 5): 50 episodes DDPM (with video) then DDIM-10 (no video), board scene,
# block in the 10x10 cm training box, seed 0 (same block positions for every model). Log: rollouts/pick_cube/<name>.log
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # repo root, wherever the repo is cloned
C=checkpoints_train
eval_pair() {  # gpu name checkpoint
  docker exec cyclo_lab bash -c "data_collection/run_rollout.sh $1 $2_ddpm50 --checkpoint $3 --episodes 50 --board --centre 0.48 0.19 --jitter 0.05"
  docker exec cyclo_lab bash -c "data_collection/run_rollout.sh $1 $2_ddim10_50 --checkpoint $3 --episodes 50 --board --centre 0.48 0.19 --jitter 0.05 --sampler ddim --no_video"
}
eval_pair 4 board250_3cam_sn1deg $C/pick-cube-lime-sim-250-board-3cam-heavyaug-sn1deg-dp/checkpoints/100000/pretrained_model &
eval_pair 5 board250_3cam_sn1deg_drop10 $C/pick-cube-lime-sim-250-board-3cam-heavyaug-sn1deg-drop10-dp/checkpoints/100000/pretrained_model &
wait
