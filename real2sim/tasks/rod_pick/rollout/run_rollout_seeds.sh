#!/bin/bash
# run_rollout_seeds.sh <checkpoint name> <real dataset name> <num seeds> <steps> <gpu list, e.g. "3 4">
#     [extra rollout_diffusion_policy.py args, e.g. "--joint_pos ..."] [output dir name, default <checkpoint name>]
# Rolls out checkpoints/<checkpoint name> once per seed into rollouts/<output dir name>/seed_<NN>, from the yaml start
# pose unless the extra args say otherwise. Seed s puts the rod where it was in real demo (s mod #demos) of data_local/<real dataset name>: the pose fitted
# to that demo's first wrist frames with the arms at the demo's recorded start pose
# (rollouts/rod_alignment/<real dataset name>_real_start_pose/rod_alignment.json, align_rod_to_real.py
# --real_start_pose). One worker per GPU entry.
# Isaac Sim often hangs on close, so a rollout is killed once its videos are saved. Run inside the container.
CKPT=$1; DATASET=$2; SEEDS=$3; STEPS=$4; GPUS=($5); EXTRA=$6
cd "$(dirname "$(readlink -f "$0")")/../../../.."  # repo root
# ALIGN_TAG=yaml_start uses the fit made with the arms at the yaml start pose instead
ALIGN=rollouts/rod_alignment/${DATASET}_${ALIGN_TAG:-real_start_pose}/rod_alignment.json
OUT=rollouts/${7:-$CKPT}
mkdir -p $OUT
NEPS=$(python3 -c "import json;print(len(json.load(open('$ALIGN'))))")

run_one() {  # run_one <seed> <gpu>
    local seed=$1 gpu=$2 dir=$OUT/seed_$(printf %02d $1)
    [ -f $dir/rollout_summary.json ] && [ -f $dir/all_cameras.mp4 ] && return
    local ep=$(python3 -c "import json;print(sorted(json.load(open('$ALIGN')), key=int)[$seed % $NEPS])")
    local pose=$(python3 -c "import json;p=json.load(open('$ALIGN'))['$ep'];print(p['x'],p['y'],p['z'],p['yaw_deg'])")
    set -- $pose
    mkdir -p $dir
    # only this GPU visible: Isaac Sim otherwise also renders / allocates on the other (shared) GPUs
    CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 /isaac-sim/python.sh real2sim/tasks/rod_pick/rollout/rollout_diffusion_policy.py \
        --checkpoint checkpoints/$CKPT --steps $STEPS --seed $seed --rod_pos $1 $2 $3 --rod_yaw $4 \
        --real_episode $DATASET/$ep --gripper_armature 0.01 --video_dir $dir --device cuda:0 $EXTRA > $dir/rollout.log 2>&1 &
    local pid=$! t=0
    while kill -0 $pid 2>/dev/null; do
        grep -q "Saved rollout videos" $dir/rollout.log && { sleep 5; break; }
        grep -q "Traceback" $dir/rollout.log && { sleep 5; break; }
        sleep 5; t=$((t + 5))
        [ $t -gt 2400 ] && { echo "seed $seed timed out" >> $dir/rollout.log; break; }
    done
    pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null
    pkill -9 -f "video_dir $dir " 2>/dev/null
    echo "$(date +%T) $CKPT seed $seed (demo $ep) done: $(grep -o 'picked=.*' $dir/rollout.log)"
}

worker() {  # worker <index> <gpu>
    # up to 3 tries per seed: startup fails now and then when the shared GPUs are out of memory
    for ((s = $1; s < SEEDS; s += ${#GPUS[@]})); do for try in 1 2 3; do run_one $s $2; done; done
}

for i in "${!GPUS[@]}"; do worker $i ${GPUS[$i]} & sleep 20; done
wait
echo "all done"
