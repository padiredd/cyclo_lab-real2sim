#!/usr/bin/env bash
# Free disk during training: delete the optimizer state of every checkpoint except the newest, in each given run.
# Models are kept, and training can still resume from the newest checkpoint (~3.5 GB -> ~1.2 GB per older checkpoint).
#
#   real2sim/tools/prune_checkpoints.sh [--watch] checkpoints_train/<run> [more runs...]
#
# --watch: repeat every 5 minutes while any lerobot-train process is running, then exit.
set -uo pipefail
watch=0; [ "${1:-}" = "--watch" ] && { watch=1; shift; }
[ $# -ge 1 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
prune() {
  for run in "$@"; do
    mapfile -t ck < <(ls -d "$run"/checkpoints/[0-9]* 2>/dev/null | sort)
    for ((i = 0; i < ${#ck[@]} - 1; i++)); do
      f=${ck[$i]}/training_state/optimizer_state.safetensors
      [ -f "$f" ] && { rm -f "$f"; echo "$(date -u +%FT%TZ) pruned $f"; }
    done
  done
}
prune "$@"
while [ $watch -eq 1 ] && pgrep -u "$USER" -f lerobot-train > /dev/null; do sleep 300; prune "$@"; done
