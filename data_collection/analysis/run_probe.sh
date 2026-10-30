#!/bin/bash
# run_probe.sh <gpu> <script.py> <log name> [args...]   (inside the container, from the repo root)
# Runs an analysis probe and kills Isaac Sim once "[PROBE] done" is printed (Isaac Sim hangs on close).
# Gives up after PROBE_TIMEOUT seconds (default 900).
cd /workspace/cyclo_lab; gpu=$1 script=$2 name=$3; shift 3
mkdir -p data_collection/analysis/logs; log=data_collection/analysis/logs/$name.log
CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 /isaac-sim/python.sh $script "$@" > $log 2>&1 &
pid=$! t=0
while kill -0 $pid 2>/dev/null; do
  grep -q "\[PROBE\] done\|\[CMP\] done\|Traceback" $log && { sleep 3; break; }
  sleep 3; t=$((t + 3)); [ $t -gt ${PROBE_TIMEOUT:-900} ] && { echo "$name timed out" >> $log; break; }
done
pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null
grep -aE "\[PROBE\]|\[CMP\]|Error|Traceback" $log | cut -c1-400
