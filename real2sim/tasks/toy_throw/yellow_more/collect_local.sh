#!/bin/bash
# More yellow-block -> blue-bowl demos on this machine (user 2026-12-01: "collect more demos on the same configuration",
# "start on GPU4 immediately"). The Sol worker's flags (real2sim/tasks/toy_throw/sol62/sbatch/collect_yb_worker.sh)
# run in the local Isaac Sim 5.1 collector, with two differences forced by 5.1:
#   - the bowl is the Sol material file (blue_bowl.sol_material.usda) with --translucency: 5.1 renders it smooth
#     semi-transparent, 6.2 (the 715 Sol demos) drew it grainy;
#   - the physics engine version differs; the first chunk is checked against the Sol success rate (715 / 768 = 93 %).
# Chunks of 6 batches x 16 envs (96 episodes), seed 50000 + k (Sol used 41000-44004), into
# data_local/sim_demos/toy_throw_yellow_bowl_local51/c<k>/; a chunk gets a DONE marker when its run printed "[THROW] done".
# Stops when the DONE chunks hold TARGET successes (in the bowl and safe); TARGET is read from the file <out>/TARGET
# every chunk, so it can be changed while this runs. Resumable. Log: data_local/logs/yb_local51.log
#   GPU=4 nohup real2sim/tasks/toy_throw/yellow_more/collect_local.sh > /dev/null 2>&1 &
cd "$(dirname "$(readlink -f "$0")")/../../../.." || exit 2
GPU=${GPU:-4}
OUT=data_local/sim_demos/toy_throw_yellow_bowl_local51
LOG=data_local/logs/yb_local51.log
mkdir -p $OUT/_partial
[ -f $OUT/TARGET ] || echo 1000 > $OUT/TARGET
count() { python3 - "$OUT" <<'PY'
import glob, json, os, sys
n = 0
for c in glob.glob(os.path.join(sys.argv[1], "c*")):
    if os.path.exists(os.path.join(c, "DONE")):
        for f in glob.glob(os.path.join(c, "episode_*", "meta.json")):
            m = json.load(open(f)); n += bool(m.get("success")) and bool(m.get("safe", True))
print(n)
PY
}
k=0
while true; do
  n=$(count); target=$(cat $OUT/TARGET)
  if [ "$n" -ge "$target" ]; then echo "$(date +%F_%T) $n successes >= $target, stop" >> $LOG; break; fi
  name=c$(printf %03d $k)
  if [ -f "$OUT/$name/DONE" ]; then k=$((k + 1)); continue; fi
  [ -d "$OUT/$name" ] && mv "$OUT/$name" "$OUT/_partial/${name}_$(date +%s)"
  seed=$((50000 + k))
  echo "$(date +%F_%T) chunk $name seed $seed start ($n successes so far, target $target, GPU $GPU)" >> $LOG
  real2sim/run.sh --gpu $GPU --name yb_local51_$name --timeout 10800 real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 16 --collect \
    --grid data_local/outputs/real2sim/tasks/toy_throw/grid --batches 6 --seed $seed \
    --collect_open 3 --basket_jitter 0.04 --block_yaw 30 --bowl_yaw 0 360 --dr_visual \
    --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
    --no_right_cam --no_side_cam --left_only_record --skip_video \
    --bowl_usd data_local/throw_objects/blue_bowl.sol_material.usda --translucency \
    --record $OUT/$name --out_dir data_local/outputs/real2sim/tasks/toy_throw/yellow_more/$name > /dev/null 2>&1
  last=$(grep -aE "\[COLLECT\]" data_local/logs/yb_local51_$name.log | tail -1 | cut -c1-150)
  if grep -q "\[THROW\] done" data_local/logs/yb_local51_$name.log; then
    touch "$OUT/$name/DONE"; echo "$(date +%F_%T) chunk $name end: $last" >> $LOG
  else
    echo "$(date +%F_%T) chunk $name did NOT finish (data_local/logs/yb_local51_$name.log), stop" >> $LOG; break
  fi
  k=$((k + 1))
done
