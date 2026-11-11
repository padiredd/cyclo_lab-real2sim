#!/bin/bash
# GR00T N1.7 fine-tune smoke test on one Sol A100 80 GB: the repo's examples/finetune.sh with its default recipe
# (global batch 32, lr 1e-4, wd 1e-5, warmup 5 %, colour jitter, projector + action head), only MAX_STEPS shortened.
# Usage: sbatch smoke.sbatch [global_batch] [grad_accum] [steps]
#SBATCH --job-name=groot_smoke_3cam
#SBATCH --partition=public
#SBATCH --account=grp_ngopala6
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/groot_smoke_3cam_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/groot_smoke_3cam_%j.out
set -euo pipefail

GB=${1:-32}
ACC=${2:-1}
STEPS=${3:-30}
G=/scratch/padiredd/groot
REPO=$G/Isaac-GR00T-n1.7
DATA=$G/data/pick-cube-lime-sim-250-board-3cam
OUT=$G/runs/smoke_3cam_gb${GB}_acc${ACC}

# gcc 12 runtime (flash-attn was built with it), CUDA 12.8 toolkit (DeepSpeed needs CUDA_HOME)
module load gcc/12.5.0 cuda-12.8.1-gcc-12.1.0
# torchcodec needs FFmpeg shared libs; Sol's ffmpeg module does not expose them, so use conda-forge ffmpeg 7
export LD_LIBRARY_PATH=$G/ffmpeg/lib:${LD_LIBRARY_PATH:-}
# Both HF models are pre-copied into this cache; nvidia/Cosmos-Reason2-2B is a symlink in the repo root (gated repo)
export HF_HOME=$G/hf_home HF_HUB_OFFLINE=1
export NUM_GPUS=1 USE_WANDB=0 MAX_STEPS=$STEPS SAVE_STEPS=$STEPS GLOBAL_BATCH_SIZE=$GB DATALOADER_NUM_WORKERS=4

cp $G/cyclo/modality.json $DATA/meta/modality.json
rm -rf $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -lms 1000 > $OUT.mem.csv &
MON=$!

cd $REPO
set +e
PATH=$REPO/.venv/bin:$PATH bash examples/finetune.sh \
    --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path $DATA \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path $G/cyclo/ffw_bg2_pick_cube_3cam_config.py \
    --output-dir $OUT \
    -- --gradient_accumulation_steps $ACC
RC=$?
set -e
kill $MON 2>/dev/null || true
echo "EXIT=$RC"
echo "peak MiB: $(cut -d, -f2 $OUT.mem.csv | tr -dc '0-9\n' | sort -n | tail -1)"
