#!/usr/bin/env bash
# Start collection workers for the physical-randomization cup set with the table height narrowed to +-0.5 cm (README.md).
#
#   real2sim/tasks/cup_basket/experiments/physical_dz05/collect.sh <gpu> [<gpu> ...]      (host)
#
# One worker per GPU argument; repeat a GPU for more workers on it (cup collector: 3 per 46 GB A40, 1 per 24 GB A5000).
# All workers share the queue data_local/logs/abl_cup_physical_dz05.queue ("next max"), so more can be added any time.
# Part p = one batch of 24 envs, seed 60000 + p, table height TABLE_DZ[(p - 1) % 5]: exactly the recipe of
# Ablation_Cup_physical (experiments/ablation_vp/README.md) except the table-height values (were -2 .. +2 cm).
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../../../.." || exit 2
PREFIX=abl_cup_physical_dz05
QUEUE=data_local/logs/$PREFIX.queue
[ -f "$QUEUE" ] || echo "1 126" > "$QUEUE"        # 126 parts gave 2000 successes in the old physical set; pipeline.sh adjusts
for gpu in "$@"; do
  SEED_BASE=60000 TABLE_DZ="-0.005 -0.0025 0.0 0.0025 0.005" PART_TIMEOUT=3000 \
    nohup setsid real2sim/tools/collect_parts.sh "$QUEUE" "$gpu" "$PREFIX" real2sim/tasks/cup_basket/collect_cup_basket.py \
      --program real2sim/tasks/cup_basket/programs/cup_handover_v6.py --episodes 24 --num_envs 24 --max_batches 1 \
      --keep_failed --max_ticks 900 --min_arm_clearance 0.02 --grip_exec_l 1.4 --grip_rec_r 0.70 --real_setup \
      --split_rng --cup_gripper_rand --dr_physical > /dev/null 2>&1 &
  echo "worker on GPU $gpu started"
  sleep 20                                         # stagger the Isaac Sim starts
done
