#!/bin/bash
# GR00T N1.7 fine-tune on the 500-demo domain-randomized top-down block-pick set, one Sol A100 80 GB.
# Same launch as real2sim/infra/groot/train_groot_topdown.sh (the local clean-set run on GPU 1) except:
#   - no joint-state noise (the Sol repo is the plain e81d02b checkout without our hook), and
#   - the repo's default colour jitter (0.3/0.4/0.5/0.08) + random crop instead of the heavy jitter + rotation,
#     mirroring the DR diffusion policy, which trained without image augmentation (the randomization is in the data).
# Recipe otherwise = repo default: global batch 32, lr 1e-4 cosine, wd 1e-5, warmup 5 %, projector + action head tuned,
# backbone frozen, state dropout 0.2; 100k steps, checkpoint every 20k (keep 5).
# Smoke test on Sol (job 66953217): 0.205 step/s at batch 32, peak 41.5 GB -> 100k steps ~5.6 days; 16 CPUs / 8 loader workers
# to ease the AV1 decoding. Usage: sbatch train_dr.sbatch [max_steps] [global_batch]
#SBATCH --job-name=groot_topdown_dr500
# Account: the class allocation (user 2026-10-31; fair share 0.99 vs 0.83 on grp_ngopala6). QOS class = max 2 running / 10
# submitted jobs per user, public partition only. sacctmgr says 1-day wall limit, but test submissions are refused above
# 16 h (2026-10-31), so 16 h here: a 100k-step GR00T run (~19 h at 0.68 s/step) does NOT fit; use grp_ngopala6 + qos public.
#SBATCH --partition=public
#SBATCH --account=class_cse59818158spring2026
#SBATCH --qos=class
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/groot_topdown_dr500_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/groot_topdown_dr500_%j.out
set -euo pipefail

STEPS=${1:-100000}
GBS=${2:-32}
G=/scratch/padiredd/groot
REPO=$G/Isaac-GR00T-n1.7
DATA=$G/data/pick-cube-topdown-25cm-dr-500-3cam
OUT=$G/runs/groot-pick-cube-topdown-25cm-dr-500-3cam

module load gcc/12.5.0 cuda-12.8.1-gcc-12.1.0
export LD_LIBRARY_PATH=$G/ffmpeg/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=$G/hf_home HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

cp $G/cyclo/modality.json $DATA/meta/modality.json
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "host $(hostname)  steps $STEPS  global batch $GBS  data $DATA"

cd $REPO                                   # the Cosmos-Reason2-2B symlink lives in the repo root
PATH=$REPO/.venv/bin:$PATH .venv/bin/python gr00t/experiment/launch_finetune.py \
  --base_model_path nvidia/GR00T-N1.7-3B \
  --dataset_path $DATA \
  --embodiment_tag NEW_EMBODIMENT \
  --modality_config_path $G/cyclo/ffw_bg2_pick_cube_3cam_config.py \
  --num_gpus 1 \
  --output_dir $OUT \
  --experiment_name groot_pick_cube_topdown_dr500 \
  --save_steps 20000 \
  --save_total_limit 5 \
  --max_steps $STEPS \
  --warmup_ratio 0.05 \
  --weight_decay 1e-5 \
  --learning_rate 1e-4 \
  --global_batch_size $GBS \
  --dataloader_num_workers 8 \
  --shard_size 1024 \
  --num_shards_per_epoch 100000 \
  --episode_sampling_rate 0.1
echo "EXIT=$?"
