#!/bin/bash
# run_collect.sh <gpu> <name> [collect_can_tray.py args...]   (inside the container, from the repo root)
# Runs collect_can_tray.py in the background, logs to data_local/sim_demos/<name>.log, and kills Isaac Sim once
# "[COLLECT] done" is printed (Isaac Sim hangs on close). Example:
#   docker exec cyclo_lab bash -c 'data_collection/can_tray/run_collect.sh 5 can_tray_preview --episodes 8 --num_envs 8 --keep_failed'
cd /workspace/cyclo_lab; gpu=$1 name=$2; shift 2
mkdir -p data_local/sim_demos; log=data_local/sim_demos/$name.log
CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 /isaac-sim/python.sh data_collection/can_tray/collect_can_tray.py --name $name "$@" > $log 2>&1 &
pid=$! t=0
while kill -0 $pid 2>/dev/null; do
  grep -q "\[COLLECT\] done\|Traceback" $log && { sleep 5; break; }
  sleep 5; t=$((t + 5)); [ $t -gt 14400 ] && { echo "$name timed out" >> $log; break; }
done
pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null; pkill -9 -f "name $name " 2>/dev/null
grep -aE "\[COLLECT\]|Error|Traceback" $log | tail -8
