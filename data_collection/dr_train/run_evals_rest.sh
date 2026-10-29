#!/usr/bin/env bash
# The remaining evals, same protocol as run_evals_AB.sh (50 episodes DDPM with video, then DDIM-10 without; board
# scene, block in the 10x10 cm training box, seed 0):
#   GPU 4: after A's evals -> lab225 3-cam baseline; then, once the DR run has trained, the DR model
#   GPU 5: after B's evals -> lab225 wrist-only
# lab225 final models are copied to checkpoints/<run>/pretrained_model first. Progress: dr_train/evals.log
#   setsid nohup data_collection/dr_train/run_evals_rest.sh > /dev/null 2>&1 &
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # repo root, wherever the repo is cloned
REMOTE=${REMOTE_HOST:-lab225}          # training box (ssh host alias)
RREPO=${REMOTE_REPO:-cyclo_lab}         # repo path on it, relative to its home directory
LOG=data_collection/dr_train/evals.log
R=rollouts/pick_cube
say() { echo "$(date '+%F %T %Z') $*" >> $LOG; }
ended() { grep -aqE "\[ROLLOUT\] done|Traceback|timed out" $R/$1.log 2>/dev/null; }   # rollout log finished
wait_for() { until "$@"; do sleep 30; done; }

copy_lab225() {  # run name
  local n=$1 d=checkpoints/$1
  wait_for ssh -o BatchMode=yes $REMOTE "grep -aq 'End of training' $RREPO/checkpoints_train/$n.log && test -f $RREPO/checkpoints_train/$n/checkpoints/100000/pretrained_model/model.safetensors"
  mkdir -p $d
  scp -q -r $REMOTE:$RREPO/checkpoints_train/$n/checkpoints/100000/pretrained_model $d/ && scp -q $REMOTE:$RREPO/checkpoints_train/$n.log $d/train.log
  say "copied $n ($(du -sh $d/pretrained_model | cut -f1))"
}

eval_pair() {  # gpu name checkpoint
  say "GPU $1: $2 DDPM"
  docker exec cyclo_lab bash -c "data_collection/run_rollout.sh $1 $2_ddpm50 --checkpoint $3 --episodes 50 --board --centre 0.48 0.19 --jitter 0.05" >> $LOG 2>&1
  say "GPU $1: $2 DDIM-10"
  docker exec cyclo_lab bash -c "data_collection/run_rollout.sh $1 $2_ddim10_50 --checkpoint $3 --episodes 50 --board --centre 0.48 0.19 --jitter 0.05 --sampler ddim --no_video" >> $LOG 2>&1
  say "GPU $1: $2 done"
}

gpu4() {
  local n=pick-cube-lime-sim-250-board-3cam-heavyaug-dp
  copy_lab225 $n
  wait_for ended board250_3cam_sn1deg_ddim10_50
  eval_pair 4 board250_3cam_baseline checkpoints/$n/pretrained_model
  local dr=checkpoints_train/pick-cube-lime-sim-250-board-dr-3cam-dp
  wait_for grep -aqE "train exited|FAILED|too few" data_collection/dr_train/pipeline.log
  if [ -f $dr/checkpoints/100000/pretrained_model/model.safetensors ]; then
    eval_pair 4 board250_dr_3cam $dr/checkpoints/100000/pretrained_model
  else
    say "DR model has no 100k checkpoint (see pipeline.log); skipped its evals"
  fi
}

gpu5() {
  local n=pick-cube-lime-sim-250-board-wrist-heavyaug-dp
  copy_lab225 $n
  wait_for ended board250_3cam_sn1deg_drop10_ddim10_50
  eval_pair 5 board250_wrist checkpoints/$n/pretrained_model
}

say "queued"
gpu4 &
gpu5 &
wait
say "all evals finished"
