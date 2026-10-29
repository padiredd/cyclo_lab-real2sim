#!/usr/bin/env bash
# Wrist-only 250-board model on the inner +-3 cm box (centre 0.48, 0.19 = the training centre; x 0.45-0.51,
# y 0.16-0.22), user's request after it got 22/50 on the full +-5 cm box. GPU 5, after its +-5 cm DDIM-10 run.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # repo root, wherever the repo is cloned
LOG=data_collection/dr_train/evals.log
R=rollouts/pick_cube
say() { echo "$(date '+%F %T %Z') $*" >> $LOG; }
until grep -aqE "\[ROLLOUT\] done|Traceback|timed out" $R/board250_wrist_ddim10_50.log 2>/dev/null; do sleep 30; done
CK=checkpoints/pick-cube-lime-sim-250-board-wrist-heavyaug-dp/pretrained_model
say "GPU 5: board250_wrist_box3cm DDPM"
docker exec cyclo_lab bash -c "data_collection/run_rollout.sh 5 board250_wrist_box3cm_ddpm50 --checkpoint $CK --episodes 50 --board --centre 0.48 0.19 --jitter 0.03" >> $LOG 2>&1
say "GPU 5: board250_wrist_box3cm DDIM-10"
docker exec cyclo_lab bash -c "data_collection/run_rollout.sh 5 board250_wrist_box3cm_ddim10_50 --checkpoint $CK --episodes 50 --board --centre 0.48 0.19 --jitter 0.03 --sampler ddim --no_video" >> $LOG 2>&1
say "GPU 5: board250_wrist_box3cm done"
