#!/bin/bash
# One worker of the right-arm-down 2,000-demo throw collection (same settings as collect_rightdown_dr2k.sh). Several
# workers share one GPU: worker W records chunks w<W>_c000, w<W>_c001, ... with seeds 31000 + 1000*W + k (no overlap with
# the first script's c000.. chunks, seeds 30000+k). The total counts every finished chunk (c* and w*_c*, DONE marker);
# all workers stop at TARGET successes. Unfinished chunks are moved to _partial/ and redone. Resumable.
#   WORKER=1 bash collect_throw_worker.sh   (run62_worker.sh: one Kit home per worker)
D=/scratch/padiredd/isaacsim62
W=${WORKER:?set WORKER}
TARGET=${TARGET:-2000}
OUT=$D/out/sim_demos/toy_throw_rightdown_dr2k
LOG=$D/runlogs/collect_rightdown_dr2k.log
mkdir -p $OUT/_partial
count() {
  python3 - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]; n = 0
for c in glob.glob(os.path.join(out, "c*")) + glob.glob(os.path.join(out, "w*_c*")):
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
  if [ "$n" -ge "$TARGET" ]; then echo "[DR2K] w$W: $n successes >= $TARGET, stop $(date +%F_%T)" >> $LOG; break; fi
  name=w${W}_c$(printf %03d $k)
  if [ -f "$OUT/$name/DONE" ]; then k=$((k + 1)); continue; fi
  [ -d "$OUT/$name" ] && mv "$OUT/$name" "$OUT/_partial/${name}_$(date +%s)"
  seed=$((31000 + 1000 * W + k))
  echo "[DR2K] chunk $name seed $seed start ($n successes so far) $(date +%F_%T) $(hostname)" >> $LOG
  TIMEOUT=10800 bash $D/sbatch/run62_worker.sh rightdown_dr2k_$name real2sim/tasks/toy_throw/collect_throw.py \
    --real_sim --ikea --n 16 --collect --grid data_local/outputs/real2sim/tasks/toy_throw/grid --batches 6 --seed $seed \
    --dr_visual --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 --skip_video \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 \
    --record /is62/out/sim_demos/toy_throw_rightdown_dr2k/$name --out_dir /is62/out/throw/rightdown_dr2k/$name > /dev/null 2>&1
  last=$(grep -aE "\[COLLECT\]" $D/runlogs/rightdown_dr2k_$name.log | tail -1 | cut -c1-140)
  if grep -q "\[THROW\] done" $D/runlogs/rightdown_dr2k_$name.log; then
    touch "$OUT/$name/DONE"
    echo "[DR2K] chunk $name end $(date +%F_%T): $last" >> $LOG
  else
    echo "[DR2K] chunk $name did NOT finish (log runlogs/rightdown_dr2k_$name.log), worker $W stops $(date +%F_%T)" >> $LOG; break
  fi
  k=$((k + 1))
done
