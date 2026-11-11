#!/bin/bash
# Build the LeRobot diffusion-policy environment on Sol (CPU job): the ROBOTIS lerobot-cyclo fork at 240b4a0 with our
# state-noise patch (real2sim/infra/lerobot-cyclo-fork.patch), Python 3.12, torch 2.11/cu128 (falls back to 2.10),
# the rest pinned to the local lab env (requirements exported 2026-10-30). No torchcodec: datasets decode with pyav.
#SBATCH --job-name=dp_env_build
#SBATCH --partition=public
#SBATCH --account=grp_ngopala6
#SBATCH --qos=public
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/dp_env_build_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/dp_env_build_%j.out
set -euo pipefail
module load uv/0.12.5
D=/scratch/padiredd/cyclo_dp
export UV_CACHE_DIR=$D/uv_cache
cd $D
rm -rf lerobot-cyclo .venv
tar xzf src/lerobot-cyclo-240b4a0.tar.gz
(cd lerobot-cyclo && patch -p1 < ../src/fork.patch && grep -c state_noise_std src/lerobot/policies/diffusion/configuration_diffusion.py)
uv venv --python /usr/bin/python3.12 .venv
PY=$D/.venv/bin/python
uv pip install --python $PY -r src/req.txt
uv pip install --python $PY --no-deps -e lerobot-cyclo
# torch + torchvision LAST, pinned to one CUDA build, forced: a dependency of req.txt otherwise re-resolves torch from
# PyPI (a different CUDA build) and torchvision's ops stop matching ("operator torchvision::nms does not exist").
# (with deps: the cu128 torch needs the nvidia-*-cu12 runtime wheels from the same index; --no-deps left them out)
uv pip install --python $PY --reinstall torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 \
  || uv pip install --python $PY --reinstall torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
$PY -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__); import torchvision.ops; print('torchvision ops OK')"
$PY - <<'PYEOF'
import torch, lerobot, diffusers, av
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
print("torch", torch.__version__, "| lerobot", lerobot.__version__, lerobot.__file__)
print("state-noise patch present:", "state_noise_std" in DiffusionConfig.__dataclass_fields__)
PYEOF
$D/.venv/bin/lerobot-train --help | head -2
echo BUILD_DONE
