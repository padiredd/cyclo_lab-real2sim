#!/bin/bash
# Train one LeRobot diffusion policy on a FULL Sol A100 (region10k runs, batch 32), resuming if a checkpoint exists.
# usage: sbatch --job-name=<name> train_dp_a100.sbatch <config.json, repo-relative>
#        chain a follow-up that resumes after the 16 h limit: sbatch --job-name=<name> --dependency=afterany:<job> ... same args
# Resume: if <output_dir>/checkpoints/last exists the run continues from it; if that checkpoint is already the final
# step the job exits at once. Class QOS: max 2 running jobs, 16 h wall (longer is refused: MaxGRESRunMinsPerUser).
#SBATCH --partition=public
#SBATCH --account=class_cse59818158spring2026
#SBATCH --qos=class
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/dp_%x_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/dp_%x_%j.out
set -uo pipefail
D=/scratch/padiredd/cyclo_dp
cd $D/repo
export PATH=$D/.venv/bin:$PATH HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE=$D/ds_cache/$SLURM_JOB_ID   # per-job cache (shared cache raced, job 67039994)
mkdir -p $HF_DATASETS_CACHE
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OUT=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['output_dir'])" "$1")
STEPS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['steps'])" "$1")
echo "host $(hostname)  config $1  out $OUT  start $(date -u '+%F %T UTC')"
if [ -e "$OUT/checkpoints/last" ]; then
  last=$(basename "$(readlink -f "$OUT/checkpoints/last")")
  if [ "$((10#$last))" -ge "$STEPS" ]; then echo "already finished ($last)"; exit 0; fi
  echo "resuming from checkpoint $last"
  lerobot-train --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true
else
  lerobot-train --config_path="$1"
fi
echo "EXIT=$?  end $(date -u '+%F %T UTC')"
