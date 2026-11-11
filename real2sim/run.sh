#!/usr/bin/env bash
# Run a real2sim Isaac Sim script inside the cyclo_lab container, with a log, and stop Isaac Sim when the script is done.
#
#   real2sim/run.sh [--gpu N] [--name NAME] [--timeout SEC] [--detach] <script.py> [script args...]
#
#   --gpu N        GPU index (default 4; on the shared machine use 4 or 5)
#   --name NAME    log name (default: the script's --name value, else <script>_<UTC time>)
#   --timeout SEC  kill the run after SEC seconds (default 14400)
#   --detach       return at once; the run continues in the background (follow it with tail -f <log>)
#
# Works from the host (re-runs itself with `docker exec cyclo_lab`) or from inside the container.
# Log: data_local/logs/<name>.log. Isaac Sim does not exit by itself after a script finishes, so the run is stopped once
# the log shows "[<TAG>] done", "[<TAG>] summary" or a Python traceback (or the process exits on its own).
# Exit code: 0 if the done/summary line was printed, 1 otherwise.
#
# Examples:
#   real2sim/run.sh --gpu 4 real2sim/tasks/block_pick/collect.py --name my_set --episodes 50 --real_setup
#   real2sim/run.sh --gpu 5 --detach real2sim/tasks/cup_basket/collect_cup_basket.py --name cups --episodes 24 --real_setup
set -uo pipefail
CONTAINER=${CYCLO_CONTAINER:-cyclo_lab}
REPO_IN_CONTAINER=/workspace/cyclo_lab

gpu=4 name="" timeout=14400 detach=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) gpu=$2; shift 2 ;;
    --name) name=$2; shift 2 ;;
    --timeout) timeout=$2; shift 2 ;;
    --detach) detach=1; shift ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { echo "usage: real2sim/run.sh [--gpu N] [--name NAME] [--timeout SEC] [--detach] <script.py> [args...]" >&2; exit 2; }
script=$1; shift

# ---- host side: hand over to the container (same arguments)
if [ ! -x /isaac-sim/python.sh ]; then
  repo=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
  rel_script=$(realpath --relative-to="$repo" "$script" 2>/dev/null || echo "$script")
  args=(--gpu "$gpu" --timeout "$timeout"); [ -n "$name" ] && args+=(--name "$name"); [ $detach -eq 1 ] && args+=(--detach)
  exec docker exec "$CONTAINER" bash "$REPO_IN_CONTAINER/real2sim/run.sh" "${args[@]}" "$rel_script" "$@"
fi

# ---- inside the container
cd "$REPO_IN_CONTAINER" || exit 2
[ -f "$script" ] || { echo "no such script: $script" >&2; exit 2; }
if [ -z "$name" ]; then                       # use the script's own --name if it has one
  prev=""; for a in "$@"; do [ "$prev" = "--name" ] && name=$a; prev=$a; done
  [ -n "$name" ] || name="$(basename "$script" .py)_$(date -u +%Y%m%dT%H%M%S)"
fi
mkdir -p data_local/logs
log=data_local/logs/$name.log

if [ $detach -eq 1 ]; then
  nohup bash "$0" --gpu "$gpu" --name "$name" --timeout "$timeout" "$script" "$@" > /dev/null 2>&1 &
  echo "started $script on GPU $gpu, log: $log"
  exit 0
fi

echo "$(date -u +%FT%TZ) GPU $gpu: $script $*" > "$log"
# own process group, so stopping the run also stops the Isaac Sim processes python.sh starts
CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 setsid /isaac-sim/python.sh "$script" "$@" >> "$log" 2>&1 &
pid=$!
DONE_RE='^\[[A-Z0-9_]+\] (done|summary)'
t=0
while kill -0 $pid 2>/dev/null; do
  grep -qaE "$DONE_RE|^Traceback" "$log" && { sleep 5; break; }   # give the script a moment to finish writing
  sleep 5; t=$((t + 5))
  [ $t -ge "$timeout" ] && { echo "$(date -u +%FT%TZ) timed out after $timeout s" >> "$log"; break; }
done
kill -9 -- -$pid 2>/dev/null; kill -9 $pid 2>/dev/null
wait $pid 2>/dev/null
grep -aE '^\[[A-Z0-9_]+\]|^Traceback|Error' "$log" | grep -v '^\[Warning\]\|omni\.\|carb' | tail -6
echo "log: $log"
grep -qaE "$DONE_RE" "$log"
