#!/bin/bash
# Train one LeRobot diffusion policy on a Sol A100 20 GB MIG slice (a DP run needs ~6 GB).
# usage: sbatch --job-name=<name> [--dependency=afterok:<build job>] train_dp.sbatch <config.json, repo-relative>
# Output: /scratch/padiredd/cyclo_dp/repo/checkpoints_train/<output_dir from the config>; slurm log dp_<name>_<job>.out
# Account: the class allocation (user 2026-10-31; fair share 0.99 vs 0.83 on grp_ngopala6). QOS class = max 2 running / 10
# submitted jobs per user, public partition only, 16 h effective wall limit (test submissions refused above). DP runs (~4.5 h) fit.
#SBATCH --partition=public
#SBATCH --account=class_cse59818158spring2026
#SBATCH --qos=class
#SBATCH --gres=gpu:a100.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/dp_%x_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/dp_%x_%j.out
set -uo pipefail
D=/scratch/padiredd/cyclo_dp
cd $D/repo
export PATH=$D/.venv/bin:$PATH HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
# per-job datasets cache: two jobs on the same dataset otherwise race on the shared parquet cache (job 67039994 died on it)
export HF_DATASETS_CACHE=$D/ds_cache/$SLURM_JOB_ID
mkdir -p $HF_DATASETS_CACHE
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "host $(hostname)  config $1  start $(date -u '+%F %T UTC')"
lerobot-train --config_path="$1"
echo "EXIT=$?  end $(date -u '+%F %T UTC')"
