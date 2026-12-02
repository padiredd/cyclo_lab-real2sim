# Shared settings for running the Isaac Sim 6.2 + Isaac Lab 3.0 environment on Sol. Source it, then use: is62_exec <command...>
#   OVERLAY_MODE=rw   write to the overlay (installs; only one such container at a time)   default ro
#   REPO=<dir>        repo mounted at /workspace/cyclo_lab (default: the upstream ROBOTIS clone + our real2sim port)
#
# Pieces (all under D unless noted):
#   isaac-sim-6.2.0.sif   stock NVIDIA image (read-only)
#   overlay.img           small writable layer: only the symlinks Isaac Lab's installer puts under /isaac-sim
#   venv.tar              the Isaac Lab venv (/opt/isaaclab-venv), unpacked once per node to node-local VENV_DIR.
#                         It is a plain folder on local disk because many small files are very slow both on /scratch
#                         and inside an overlay image (2 MB/s measured on 2026-11-26).
D=/scratch/padiredd/isaacsim62
SIF=$D/isaac-sim-6.2.0.sif
OVERLAY=${OVERLAY:-$D/overlay.img}
REPO=${REPO:-$D/cyclo_lab_up}
VENV_DIR=${VENV_DIR:-/tmp/is62_$USER/venv}
UVCACHE=${UVCACHE:-/tmp/is62_$USER/uvcache}
NGX_LIB=$(readlink -f /usr/lib64/libnvidia-ngx.so.1)   # Sol's --nv list leaves the DLSS denoiser library out

is62_venv() {   # make sure the venv is unpacked on this node
  [ -f "$VENV_DIR/pyvenv.cfg" ] && return 0
  [ -f "$D/venv.tar" ] || { echo "no $D/venv.tar: run sbatch/install_lab.sh first" >&2; return 1; }
  mkdir -p "$(dirname "$VENV_DIR")" && tar xf "$D/venv.tar" -C "$(dirname "$VENV_DIR")"
}

# --cleanenv: the host shell's conda/mamba variables must not reach the container (Isaac Lab's launcher refuses a venv when
# CONDA_PREFIX is set); only the APPTAINERENV_* values below are passed in.
is62_exec() {
  local ov="$OVERLAY:ro" home=${IS62_HOME:-/tmp/is62_$USER/home}
  [ "${OVERLAY_MODE:-ro}" = rw ] && ov="$OVERLAY"
  mkdir -p "$home" "$VENV_DIR" "$UVCACHE"
  APPTAINERENV_ACCEPT_EULA=Y APPTAINERENV_OMNI_KIT_ACCEPT_EULA=YES APPTAINERENV_PRIVACY_CONSENT=N \
  APPTAINERENV_VIRTUAL_ENV=/opt/isaaclab-venv APPTAINERENV_UV_PROJECT_ENVIRONMENT=/opt/isaaclab-venv \
  APPTAINERENV_UV_CACHE_DIR=/uvcache APPTAINERENV_UV_LINK_MODE=copy APPTAINERENV_UV_HTTP_RETRIES=12 \
  APPTAINERENV_UV_PYTHON_PREFERENCE=only-system APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MUJOCO_GL=disable \
  APPTAINERENV_ISAACLAB_PATH=/workspace/cyclo_lab/third_party/IsaacLab APPTAINERENV_CYCLOLAB_PATH=/workspace/cyclo_lab \
  APPTAINERENV_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} \
  apptainer exec --nv --cleanenv --overlay "$ov" --home "$home" \
    -B "$REPO":/workspace/cyclo_lab -B "$D/bin/uv":/usr/local/bin/uv -B "$UVCACHE":/uvcache -B "$D":/is62 \
    -B "$VENV_DIR":/opt/isaaclab-venv \
    -B "$NGX_LIB":/usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1 ${IS62_BINDS:-} \
    "$SIF" "$@"
}
