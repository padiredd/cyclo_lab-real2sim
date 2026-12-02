#!/usr/bin/env bash
# Collect a large set as numbered parts, several GPUs sharing one queue (how the 2k/10k sets were made).
#
#   real2sim/tools/collect_parts.sh <queue file> <gpu> <prefix> <collector.py> [collector args...]
#
# The queue file holds one line "next max" (create it first, e.g. `echo "1 100" > data_local/logs/myset.queue`).
# Each worker claims the next part number p under flock and runs the collector through real2sim/run.sh as
#   --name <prefix>_pNNN --seed $((SEED_BASE + p)) [--table_dz <cycled value>] [collector args...]
# until p > max. Start one worker per GPU (they share the queue); edit max in the file while it runs to add or drop parts.
#
# Environment:
#   SEED_BASE      default 10000
#   TABLE_DZ       space-separated table-height offsets in m, cycled over the parts (e.g. "-0.02 -0.01 0 0.01 0.02");
#                  unset = no --table_dz
#   PART_TIMEOUT   seconds after which a part is killed (run.sh --timeout; a hung Isaac start would otherwise hold its
#                  worker for run.sh's default 4 h); unset = run.sh's default
#
# Example (the region10k recipe, 100 parts x 100 demos on GPUs 4 and 5):
#   echo "1 100" > data_local/logs/region.queue
#   for g in 4 5; do TABLE_DZ="-0.02 -0.01 0 0.01 0.02" nohup real2sim/tools/collect_parts.sh data_local/logs/region.queue \
#       $g region real2sim/tasks/block_pick/collect.py --episodes 100 --num_envs 16 --keep_failed --real_setup --dr2 \
#       --area 0.275 0.50 -0.08 0.64 --reach_profile=-45:0.425,-35:0.45,-25:0.48,-15:0.49 > /dev/null 2>&1 & done
# Progress: data_local/logs/<queue name>.log; each part: data_local/sim_demos/<prefix>_pNNN, log data_local/logs/<prefix>_pNNN.log
set -uo pipefail
[ $# -ge 4 ] || { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
queue=$1 gpu=$2 prefix=$3; shift 3
repo=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
cd "$repo" || exit 2
read -r -a dz <<< "${TABLE_DZ:-}"
qlog="${queue%.queue}.log"

while true; do
  p=$(flock "$queue.lock" bash -c "read next max < '$queue'; [ \"\$next\" -gt \"\$max\" ] && exit 1; echo \$((next + 1)) \$max > '$queue'; echo \$next") || break
  name=$(printf "%s_p%03d" "$prefix" "$p")
  extra=(--seed $(( ${SEED_BASE:-10000} + p )))
  [ ${#dz[@]} -gt 0 ] && extra+=(--table_dz "${dz[$(( (p - 1) % ${#dz[@]} ))]}")
  echo "$(date -u +%FT%TZ) gpu $gpu start $name ${extra[*]}" >> "$qlog"
  real2sim/run.sh --gpu "$gpu" --name "$name" ${PART_TIMEOUT:+--timeout "$PART_TIMEOUT"} "$@" --name "$name" "${extra[@]}" > /dev/null
  echo "$(date -u +%FT%TZ) gpu $gpu end $name: $(grep -a '^\[COLLECT\] done' "data_local/logs/$name.log" | tail -1)" >> "$qlog"
done
echo "$(date -u +%FT%TZ) gpu $gpu queue empty" >> "$qlog"
