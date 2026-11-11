#!/bin/bash
# Run a command inside the Isaac Lab 3.0 runtime container on Sol.
#   il3.sh uv sync                      (in $ROOT/IsaacLab)
#   il3.sh .venv/bin/python script.py   (any command; cwd = $ROOT/IsaacLab)
# The container only supplies glibc 2.39 + system libs; venv, caches and code are on /scratch.
ROOT=${IL3_ROOT:-/scratch/padiredd/isaaclab3}
ENVS="UV_CACHE_DIR=$ROOT/uv_cache,UV_PYTHON_INSTALL_DIR=$ROOT/uv_python,UV_LINK_MODE=copy"
ENVS="$ENVS,WARP_CACHE_PATH=$ROOT/warp_cache,HF_HOME=$ROOT/hf_cache,PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
ENVS="$ENVS,UV_PROJECT_ENVIRONMENT=$ROOT/IsaacLab/.venv"
exec apptainer exec --nv --cleanenv --env "$ENVS" \
    --bind /scratch/padiredd --bind "$HOME/.local" ${TMPDIR:+--bind $TMPDIR} \
    --pwd "$ROOT/IsaacLab" "$ROOT/runtime.sif" "$@"
