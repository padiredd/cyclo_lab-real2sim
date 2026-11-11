#!/bin/bash
# Build flash-attn 2.7.4.post1 (the version the GR00T repo pins) from source for Sol's glibc 2.28.
# The pinned Dao-AILab wheel needs GLIBC_2.32 (Sol is Rocky 8.10, glibc 2.28). CPU-only job; A100/H100 archs only.
#SBATCH --job-name=groot_flash_attn_build
#SBATCH --partition=public
#SBATCH --account=grp_ngopala6
#SBATCH --qos=public
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/padiredd/slurm_logs/groot_flash_attn_build_%j.out
#SBATCH --error=/scratch/padiredd/slurm_logs/groot_flash_attn_build_%j.out
set -euo pipefail

module load gcc/12.5.0 cuda-12.8.1-gcc-12.1.0 uv/0.12.5
REPO=/scratch/padiredd/groot/Isaac-GR00T-n1.7
WHEELS=/scratch/padiredd/groot/wheels_sol
mkdir -p $WHEELS
cd $REPO
echo "host $(hostname)  gcc $(gcc -dumpfullversion)  nvcc $(nvcc --version | tail -1)  CUDA_HOME=$CUDA_HOME"

# Build tools only (no runtime change): ninja for parallel compile, packaging/wheel/psutil for setup.py
uv pip install --python .venv/bin/python pip ninja packaging wheel psutil

export FLASH_ATTENTION_FORCE_BUILD=TRUE   # never download the prebuilt (glibc 2.32) wheel
export FLASH_ATTN_CUDA_ARCHS="80;90"      # A100 (sm_80), H100 (sm_90)
export MAX_JOBS=12 NVCC_THREADS=2         # ~8 GB RAM per nvcc job
export CC=gcc CXX=g++
export PATH=$REPO/.venv/bin:$PATH
time .venv/bin/python -m pip wheel flash-attn==2.7.4.post1 --no-build-isolation --no-deps -w $WHEELS -v 2>&1 | tail -40

WHL=$(ls $WHEELS/flash_attn-2.7.4.post1-*.whl)
uv pip install --python .venv/bin/python --reinstall --no-deps $WHL
echo "max GLIBC needed: $(objdump -T .venv/lib/python3.10/site-packages/flash_attn_2_cuda*.so | grep -o 'GLIBC_2\.[0-9]*' | sort -t. -k2 -n | tail -1)"
.venv/bin/python -c "import flash_attn, flash_attn_2_cuda; print('flash_attn', flash_attn.__version__, 'imports OK')"
echo BUILD_DONE
