#!/bin/bash
# run_eval_batched.sh <gpu> <ckpt dir name> <poses json> <num_envs> <tag> [extra args]  (inside the container)
# Runs eval_batched.py and kills it once "[EVAL] summary" is written (Isaac Sim hangs on close).
cd /workspace/cyclo_lab; gpu=$1 ckpt=$2 poses=$3 n=$4 tag=$5; shift 5
CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 /isaac-sim/python.sh scripts/scripts/rollout/eval_batched.py --checkpoint checkpoints/$ckpt \
  --poses $poses --num_envs $n --repeats 2 --out rollouts/batched/$tag.json "$@" > rollouts/batched/$tag.log 2>&1 &
pid=$! t=0
while kill -0 $pid 2>/dev/null; do
  grep -q "\[EVAL\] summary\|Traceback" rollouts/batched/$tag.log && { sleep 5; break; }
  sleep 5; t=$((t + 5)); [ $t -gt 1800 ] && { echo "$tag timed out" >> rollouts/batched/$tag.log; break; }
done
pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null; pkill -9 -f "out rollouts/batched/$tag.json" 2>/dev/null
grep -o '\[EVAL\] summary.*' rollouts/batched/$tag.log | cut -c1-160
