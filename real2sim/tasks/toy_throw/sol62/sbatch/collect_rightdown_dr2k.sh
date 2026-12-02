#!/bin/bash
# Toy throw, 2,000 demos with the right arm hanging straight down (dead on the real robot, user 2026-11-26), realistic sim
# + visual randomization, same settings as the 2,000-demo set of 2026-11-21 (local collect_dr2k.sh) except the right arm.
# Runs inside a GPU allocation; chunks of 6 batches x 16 envs (96 episodes, own seed and folder); a chunk counts only when
# its log says "[THROW] done" (an unfinished chunk is moved to _partial/ and redone); stops at TARGET successes
# (in the basket and safe). Safe to start again in a later job: it continues where it stopped.
#   srun --jobid=<gpu job> --overlap bash sbatch/collect_rightdown_dr2k.sh       (or from collect_rightdown_dr2k.sbatch)
D=/scratch/padiredd/isaacsim62
TARGET=${TARGET:-2000}
OUT=$D/out/sim_demos/toy_throw_rightdown_dr2k
LOG=$D/runlogs/collect_rightdown_dr2k.log
mkdir -p $OUT/_partial
count() {
  python3 - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]; n = 0
for c in glob.glob(os.path.join(out, "c*")):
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
  if [ "$n" -ge "$TARGET" ]; then echo "[DR2K] $n successes >= $TARGET, stop $(date +%F_%T)" >> $LOG; break; fi
  name=c$(printf %03d $k)
  if [ -f "$OUT/$name/DONE" ]; then k=$((k + 1)); continue; fi
  [ -d "$OUT/$name" ] && mv "$OUT/$name" "$OUT/_partial/${name}_$(date +%s)"
  seed=$((30000 + k))
  echo "[DR2K] chunk $name seed $seed start ($n successes so far) $(date +%F_%T) $(hostname)" >> $LOG
  TIMEOUT=7200 bash $D/sbatch/run62.sh rightdown_dr2k_$name real2sim/tasks/toy_throw/collect_throw.py \
    --real_sim --ikea --n 16 --collect --grid data_local/outputs/real2sim/tasks/toy_throw/grid --batches 6 --seed $seed \
    --dr_visual --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 --skip_video \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 \
    --record /is62/out/sim_demos/toy_throw_rightdown_dr2k/$name --out_dir /is62/out/throw/rightdown_dr2k/$name > /dev/null 2>&1
  last=$(grep -aE "\[COLLECT\]" $D/runlogs/rightdown_dr2k_$name.log | tail -1 | cut -c1-140)
  if grep -q "\[THROW\] done" $D/runlogs/rightdown_dr2k_$name.log; then
    touch "$OUT/$name/DONE"
    echo "[DR2K] chunk $name end $(date +%F_%T): $last" >> $LOG
  else
    echo "[DR2K] chunk $name did NOT finish (log runlogs/rightdown_dr2k_$name.log), stopping $(date +%F_%T)" >> $LOG; break
  fi
  k=$((k + 1))
done
