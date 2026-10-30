#!/usr/bin/env bash
# GR00T N1.7 fine-tune smoke test on lab225 (RTX 4090 24 GB), using the repo's own launcher (examples/finetune.sh)
# with its default recipe; only MAX_STEPS / SAVE_STEPS are shortened. Logs peak GPU memory alongside the training log.
# Usage (on lab225): bash ~/groot/cyclo/run_smoke.sh [global_batch] [grad_accum] [steps]
set -euo pipefail

GB=${1:-32}
ACC=${2:-1}
STEPS=${3:-30}
REPO=$HOME/groot/Isaac-GR00T-n1.7
DATA=$HOME/groot/data/pick-cube-lime-sim-250-board-3cam
OUT=$HOME/groot/runs/smoke_3cam_gb${GB}_acc${ACC}
LOG=$OUT.log

export LD_LIBRARY_PATH=$HOME/groot/ffmpeg/lib:${LD_LIBRARY_PATH:-}
# Both HF models (GR00T-N1.7-3B, gated Cosmos-Reason2-2B) are pre-cached in ~/.cache/huggingface; no token on lab225
export HF_HUB_OFFLINE=1
# DeepSpeed needs a CUDA toolkit (nvcc); conda-forge cuda-nvcc 12.8 in a user prefix (no sudo on lab225)
export CUDA_HOME=$HOME/groot/cuda PATH=$HOME/groot/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 USE_WANDB=0 MAX_STEPS=$STEPS SAVE_STEPS=$STEPS GLOBAL_BATCH_SIZE=$GB

cp $HOME/groot/cyclo/modality.json $DATA/meta/modality.json
rm -rf $OUT
mkdir -p $(dirname $OUT)

nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -lms 1000 > $OUT.mem.csv &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

cd $REPO
set +e
.venv/bin/python -c 'import sys' && PATH=$REPO/.venv/bin:$PATH bash examples/finetune.sh \
    --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path $DATA \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path $HOME/groot/cyclo/ffw_bg2_pick_cube_3cam_config.py \
    --output-dir $OUT \
    -- --gradient_accumulation_steps $ACC > $LOG 2>&1
RC=$?
set -e
echo "EXIT=$RC" >> $LOG
echo "peak MiB: $(cut -d, -f2 $OUT.mem.csv | tr -dc '0-9\n' | sort -n | tail -1)" >> $LOG
