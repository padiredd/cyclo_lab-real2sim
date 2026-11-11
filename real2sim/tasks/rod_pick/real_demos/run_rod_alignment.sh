#!/bin/bash
# run_rod_alignment.sh [extra align_rod_to_real.py args] [output suffix]
# Fit the sim rod pose to the first wrist frames of every real demo of both training datasets (one GPU each).
cd "$(dirname "$(readlink -f "$0")")/../../../.."  # repo root
mkdir -p rollouts/rod_alignment
EXTRA=$1; TAG=${2:-}
for d in blue-cylinder-handover:cuda:1 pick-blue-cylinder-left-arm:cuda:2; do
    n=${d%%:*}; dev=${d#*:}
    PYTHONUNBUFFERED=1 nohup timeout 3600 /isaac-sim/python.sh real2sim/tasks/rod_pick/real_demos/align_rod_to_real.py --dataset data_local/$n \
        --out_dir rollouts/rod_alignment/$n$TAG --device $dev --num_envs 16 $EXTRA > rollouts/rod_alignment/$n$TAG.log 2>&1 &
done
