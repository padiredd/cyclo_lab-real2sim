#!/bin/bash
# One worker of the yellow-block-into-blue-bowl collection (user 2026-11-27: 500 demos, "generalize as much as you can",
# like the data the throw policies were trained on: the 20 basket-grid swings; right arm hanging down, no right-arm data
# or camera recorded). Worker W records chunks y<W>_c000.. (6 batches x 16 envs, seed 40000 + 1000*W + k). The total
# counts every finished chunk (DONE marker); all workers stop at TARGET successes (in the bowl and safe). Resumable.
#   WORKER=1 bash collect_yb_worker.sh
D=/scratch/padiredd/isaacsim62
W=${WORKER:?set WORKER}
TARGET=${TARGET:-500}
OUT=$D/out/sim_demos/toy_throw_yellow_bowl
LOG=$D/runlogs/collect_yellow_bowl.log
mkdir -p $OUT/_partial
count() {
  python3 - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]; n = 0
for c in glob.glob(os.path.join(out, "y*_c*")):
    if not os.path.exists(os.path.join(c, "DONE")):
        continue
    for f in glob.glob(os.path.join(c, "episode_*", "meta.json")):
        try:
            n += bool(json.load(open(f)).get("success"))
        except Exception:
            pass
print(n)
PY
}
k=0
while true; do
  n=$(count)
  if [ "$n" -ge "$TARGET" ]; then echo "[YB] y$W: $n successes >= $TARGET, stop $(date +%F_%T)" >> $LOG; break; fi
  name=y${W}_c$(printf %03d $k)
  if [ -f "$OUT/$name/DONE" ]; then k=$((k + 1)); continue; fi
  [ -d "$OUT/$name" ] && mv "$OUT/$name" "$OUT/_partial/${name}_$(date +%s)"
  seed=$((40000 + 1000 * W + k))
  echo "[YB] chunk $name seed $seed start ($n successes so far) $(date +%F_%T) $(hostname)" >> $LOG
  TIMEOUT=10800 bash $D/sbatch/run62_worker.sh yellow_bowl_$name real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 16 --collect \
    --grid data_local/outputs/real2sim/tasks/toy_throw/grid --batches 6 --seed $seed \
    --collect_open 3 --basket_jitter 0.04 --block_yaw 30 --bowl_yaw 0 360 --dr_visual \
    --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
    --no_right_cam --no_side_cam --left_only_record --skip_video \
    --record /is62/out/sim_demos/toy_throw_yellow_bowl/$name --out_dir /is62/out/throw/yellow_bowl/$name > /dev/null 2>&1
  last=$(grep -aE "\[COLLECT\]" $D/runlogs/yellow_bowl_$name.log | tail -1 | cut -c1-140)
  if grep -q "\[THROW\] done" $D/runlogs/yellow_bowl_$name.log; then
    touch "$OUT/$name/DONE"
    echo "[YB] chunk $name end $(date +%F_%T): $last" >> $LOG
  else
    echo "[YB] chunk $name did NOT finish (log runlogs/yellow_bowl_$name.log), worker $W stops $(date +%F_%T)" >> $LOG; break
  fi
  k=$((k + 1))
done
