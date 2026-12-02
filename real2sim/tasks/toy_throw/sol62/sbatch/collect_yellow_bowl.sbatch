#!/bin/bash
# Yellow block into the blue bowl, 500 demos, one A100 (public) with several collectors side by side. Resumable: it
# continues the chunks of any earlier run (collect_yb_worker.sh). Submitted to start after the panda 2k job.
#SBATCH --partition=public
#SBATCH --account=grp_hbenamor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=throw_yb500
#SBATCH --output=/scratch/padiredd/isaacsim62/logs/collect_yellow_bowl_%j.out
WORKER_IDS=${WORKER_IDS:-"2 3 4"}   # worker 1 may have run in the panda job
D=/scratch/padiredd/isaacsim62
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
source $D/sbatch/env.sh && is62_venv
for w in $WORKER_IDS; do
  WORKER=$w bash $D/sbatch/collect_yb_worker.sh &
  sleep 90
done
while sleep 300; do
  echo "$(date +%F_%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
  jobs -r | grep -q . || break
done
wait
