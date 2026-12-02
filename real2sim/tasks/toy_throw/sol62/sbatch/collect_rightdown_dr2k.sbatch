#!/bin/bash
# Continue the right-arm-down 2,000-demo throw collection on one A100 (public). Resumes where the last job stopped.
#SBATCH --partition=public
#SBATCH --account=grp_hbenamor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=throw_dr2k
#SBATCH --output=/scratch/padiredd/isaacsim62/logs/collect_rightdown_dr2k_%j.out
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
bash /scratch/padiredd/isaacsim62/sbatch/collect_rightdown_dr2k.sh
