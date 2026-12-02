#!/bin/bash
# Right-arm-down 2,000-demo throw collection on ONE A100, filled with several collectors side by side (user 2026-11-26:
# "use A100 to the fullest"): one collect_throw_worker.sh per id in WORKER_IDS, of collect_throw_worker.sh, each 16 envs with its own Kit home. Resumable.
#SBATCH --partition=public
#SBATCH --account=grp_hbenamor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=throw_dr2k
#SBATCH --output=/scratch/padiredd/isaacsim62/logs/collect_rightdown_dr2k_multi_%j.out
WORKER_IDS=${WORKER_IDS:-"2 3 4"}   # worker 1 ran in the 24 GB test job (one collector needs ~18.5 GB RAM)
D=/scratch/padiredd/isaacsim62
# one GPU at a time (user): this job replaces the small test job and the single-collector follow-on
scancel 2471909 2472261 2>/dev/null
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
source $D/sbatch/env.sh && is62_venv          # unpack the venv once, before the workers start
for w in $WORKER_IDS; do
  WORKER=$w bash $D/sbatch/collect_throw_worker.sh &
  sleep 90                                     # stagger the start-ups
done
while sleep 300; do                            # GPU load every 5 min, for tuning the number of workers
  echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
  jobs -r | grep -q . || break
done
wait
