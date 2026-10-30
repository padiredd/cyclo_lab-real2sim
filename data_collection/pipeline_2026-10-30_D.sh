#!/usr/bin/env bash
# Step D of pipeline_2026-10-30.sh, relaunched 2026-10-30 ~17:40 UTC after DR p1 hung (0 eps) and was re-collected on GPU 3
# (seed 131, 250 eps): wait for both DR parts, merge, convert to LeRobot v3, train the DR diffusion policy on GPU 4.
set -uo pipefail
cd /mount/scratch4/prabhath/cyclo_lab
ENV=/mount/scratch4/prabhath/envs/lerobot-cyclo
log() { echo "$(date -u '+%F %T UTC') $*"; }
for _ in $(seq 1 480); do
    n=$(grep -al "\[COLLECT\] done" data_local/sim_demos/pick_cube_topdown_25cm_dr_p1.log data_local/sim_demos/pick_cube_topdown_25cm_dr_p2.log 2>/dev/null | wc -l)
    [ "$n" -ge 2 ] && break
    grep -aq "timed out\|Traceback" data_local/sim_demos/pick_cube_topdown_25cm_dr_p1.log 2>/dev/null && { log "D: DR p1 died again"; exit 1; }
    sleep 30
done
[ "$n" -ge 2 ] || { log "D: DR collection not finished after 4 h, giving up"; exit 1; }
log "D: DR collection done: $(grep -ah '\[COLLECT\] done' data_local/sim_demos/pick_cube_topdown_25cm_dr_p*.log | cut -c1-80 | tr '\n' ';')"
python3 data_collection/merge_sets.py --out data_local/sim_demos/pick_cube_topdown_25cm_dr_500 data_local/sim_demos/pick_cube_topdown_25cm_dr_p1 data_local/sim_demos/pick_cube_topdown_25cm_dr_p2
DRSET=pick-cube-topdown-25cm-dr-500-3cam
PATH=$ENV/bin:$PATH $ENV/bin/python data_collection/to_lerobot.py --src data_local/sim_demos/pick_cube_topdown_25cm_dr_500 --out data_local/lerobot/$DRSET \
    --repo_id local/$DRSET --task "pick up the lime green block with the left arm" --with_head --resize 240 240 > data_local/lerobot/$DRSET.convert.log 2>&1
log "D: DR v3 set: $(python3 -c "import json;d=json.load(open('data_local/lerobot/$DRSET/meta/info.json'));print(d['total_episodes'],'eps',d['total_frames'],'frames')")"
python3 - <<PY
import json
c = json.load(open("data_collection/dr_train/train_config_dr_3cam.json"))
c["dataset"]["repo_id"] = "local/$DRSET"; c["dataset"]["root"] = "data_local/lerobot/$DRSET"
c["output_dir"] = "checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp"; c["job_name"] = "pick_cube_topdown_25cm_dr_500_3cam_dp"
json.dump(c, open("data_collection/dr_train/train_config_topdown_dr_3cam.json", "w"), indent=4)
print("DR config written; image_transforms.enable =", c["dataset"]["image_transforms"]["enable"])
PY
PATH=$ENV/bin:$PATH CUDA_VISIBLE_DEVICES=4 setsid nohup lerobot-train --config_path=data_collection/dr_train/train_config_topdown_dr_3cam.json > checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp.log 2>&1 < /dev/null &
log "D: DR diffusion policy launched on GPU 4 (log checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp.log)"
sleep 300
grep -aoE "step:[0-9A-Za-z]+|Traceback|Error" checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp.log | tail -1
log "D DONE"
