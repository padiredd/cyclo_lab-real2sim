#!/bin/bash
# Worker copy of run62.sh: one Kit home per WORKER, so several runs can share a node. Run a real2sim script in the Isaac Sim 6.2 + Isaac Lab 3.0 environment on the GPU of the current Slurm job, with a
# log, and stop Isaac Sim when the script is done (same rules as real2sim/run.sh on the lab machine).
#
#   run62.sh <name> <script.py> [script args...]        (run inside a GPU allocation: sbatch, or srun --jobid=<id> --overlap)
#
# Log: /scratch/padiredd/isaacsim62/runlogs/<name>.log. Stops on "[TAG] done", "[TAG] summary", a Python traceback, or
# after TIMEOUT seconds (default 3600). Exit code 0 if the done/summary line was printed.
set -uo pipefail
source /scratch/padiredd/isaacsim62/sbatch/env.sh
[ $# -ge 2 ] || { echo "usage: run62.sh <name> <script.py> [args...]" >&2; exit 2; }
name=$1; script=$2; shift 2
J=${TMPDIR:-/tmp}/is62_home_${USER}_w${WORKER:-0}   # node-local home per worker (several Isaac runs share one GPU): own Kit caches
mkdir -p "$J"/kit/{cache,data,logs} "$D/runlogs"
export IS62_HOME=$J
export IS62_BINDS="-B $J/kit/cache:/isaac-sim/kit/cache -B $J/kit/data:/isaac-sim/kit/data -B $J/kit/logs:/isaac-sim/kit/logs"
log=$D/runlogs/$name.log
echo "$(date -u +%FT%TZ) $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1): $script $*" > "$log"
is62_venv || exit 2                         # unpack the Isaac Lab venv on this node if it is not there yet
export -f is62_exec; export D SIF OVERLAY REPO NGX_LIB VENV_DIR UVCACHE
setsid bash -c 'is62_exec bash -c "cd /workspace/cyclo_lab && PYTHONUNBUFFERED=1 third_party/IsaacLab/isaaclab.sh -p $0 $*"' "$script" "$@" >> "$log" 2>&1 &
pid=$!
DONE_RE='^\[[A-Z0-9_]+\] (done|summary)'
t=0; timeout=${TIMEOUT:-3600}
while kill -0 $pid 2>/dev/null; do
  grep -qaE "$DONE_RE|^Traceback" "$log" && { sleep 8; break; }
  sleep 5; t=$((t + 5))
  [ $t -ge "$timeout" ] && { echo "$(date -u +%FT%TZ) timed out after $timeout s" >> "$log"; break; }
done
kill -9 -- -$pid 2>/dev/null; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
grep -aE '^\[[A-Z0-9_]+\] |^Traceback|Error' "$log" | grep -v '^\[Warning\]\|omni\.\|carb' | tail -8
echo "log: $log"
grep -qaE "$DONE_RE" "$log"
