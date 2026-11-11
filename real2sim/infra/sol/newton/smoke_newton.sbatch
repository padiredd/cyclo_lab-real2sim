#!/bin/bash
# Kit-less Isaac Lab 3.0 (Newton physics + Newton Warp renderer) smoke test on a Sol GPU node.
# Usage: sbatch --gres=gpu:a100:1 smoke_newton.sbatch [task] [num_envs] [preset args...]
#   default: Isaac-RenderBenchmark-Franka-Cabinet 16 presets=newton_renderer,rgb (Newton MJWarp is its default physics)
#   cartpole: ... Isaac-Cartpole-Camera 16 physics=newton_mjwarp renderer=newton_renderer presets=rgb
# The task must declare a newton_renderer preset; otherwise its camera would need Kit.
#SBATCH --partition=htc
#SBATCH --account=grp_hbenamor
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --job-name=newton_smoke
#SBATCH --output=/scratch/padiredd/isaaclab3/logs/smoke_%j.out
set -uo pipefail
TASK=${1:-Isaac-RenderBenchmark-Franka-Cabinet}
NENV=${2:-16}
shift 2 2>/dev/null || shift $#
PRESETS=("$@"); [ ${#PRESETS[@]} -eq 0 ] && PRESETS=(presets=newton_renderer,rgb)   # task-specific preset args
ROOT=/scratch/padiredd/isaaclab3
OUT=$ROOT/smoke_out/${SLURM_JOB_ID}_${TASK}
IL3=$ROOT/sol_newton/il3.sh
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$IL3 .venv/bin/python -c "import torch, warp, newton, pxr; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'warp', warp.__version__, 'newton', newton.__version__)"
time $IL3 .venv/bin/python $ROOT/sol_newton/smoke_newton.py --task "$TASK" --num_envs $NENV --max_steps 200 --out "$OUT" \
    "${PRESETS[@]}"
echo "exit $?"; ls -la "$OUT"
