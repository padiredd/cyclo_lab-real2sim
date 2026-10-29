#!/bin/bash
# run_rollout.sh <gpu> <name> [rollout_policy.py args...]   (inside the container, from the repo root)
# Runs rollout_policy.py in the background, logs to rollouts/pick_cube/<name>.log, and kills Isaac Sim once
# "[ROLLOUT] done" is printed (Isaac Sim hangs on close). Example:
#   docker exec cyclo_lab bash -c 'data_collection/run_rollout.sh 5 leftcam_50 --checkpoint checkpoints/.../pretrained_model'
cd /workspace/cyclo_lab; gpu=$1 name=$2; shift 2
mkdir -p rollouts/pick_cube; log=rollouts/pick_cube/$name.log
CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 /isaac-sim/python.sh data_collection/rollout_policy.py --name $name "$@" > $log 2>&1 &
pid=$! t=0
while kill -0 $pid 2>/dev/null; do
  grep -q "\[ROLLOUT\] done\|Traceback" $log && { sleep 5; break; }
  sleep 5; t=$((t + 5)); [ $t -gt 7200 ] && { echo "$name timed out" >> $log; break; }
done
pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null; pkill -9 -f "name $name " 2>/dev/null
grep -aE "\[ROLLOUT\]|Error|Traceback" $log | tail -8
