#!/usr/bin/env bash
# Unattended pipeline for the 2026-10-30 top-down block-pick sets (user asleep):
#   A. wait for the v3 conversion of the clean 500-ep set (restart it if it died)
#   B. launch both diffusion policies on lab225: heavy aug (DP#1) and heavy aug + 1 deg joint-state noise (DP#2)
#   C. convert the set to LeRobot v2.1 on lab225, copy back, launch GR00T N1.7 on GPU 1 (100k steps, ckpt every 20k)
#   D. wait for the domain-randomized collection (GPUs 3, 5), merge, convert, train the DR diffusion policy on GPU 4
#      (yesterday's DR recipe: 3 cams, no image augmentation, no state noise)
# Run detached:  setsid nohup bash data_collection/pipeline_2026-10-30.sh > data_collection/pipeline_2026-10-30.log 2>&1 &
set -uo pipefail
cd /mount/scratch4/prabhath/cyclo_lab
ENV=/mount/scratch4/prabhath/envs/lerobot-cyclo
SET=pick-cube-topdown-25cm-500-3cam
DS=data_local/lerobot/$SET
log() { echo "$(date '+%F %T') $*"; }

# ---------- A. clean set: v3 conversion ----------
v3_done() { python3 -c "import json,sys; d=json.load(open('$DS/meta/info.json')); sys.exit(0 if d['total_episodes']>=500 else 1)" 2>/dev/null; }
for _ in $(seq 1 400); do
    v3_done && break
    if ! pgrep -f "to_lerobot.py --src data_local/sim_demos/pick_cube_topdown_25cm_500" >/dev/null; then
        log "A: converter not running and set incomplete -> restarting conversion"
        rm -rf $DS
        PATH=$ENV/bin:$PATH setsid nohup $ENV/bin/python data_collection/to_lerobot.py --src data_local/sim_demos/pick_cube_topdown_25cm_500 \
            --out $DS --repo_id local/$SET --task "pick up the lime green block with the left arm" --with_head --resize 240 240 \
            > data_local/lerobot/$SET.convert.log 2>&1 < /dev/null &
        sleep 60
    fi
    sleep 30
done
v3_done || { log "A: FAILED, v3 set incomplete"; exit 1; }
sleep 20   # let the converter finish writing
log "A: v3 set complete ($(python3 -c "import json;print(json.load(open('$DS/meta/info.json'))['total_frames'])") frames)"

# ---------- B. both DPs on lab225 ----------
python3 data_collection/state_noise/make_configs.py | tail -2
rsync -a --delete $DS/ lab225:~/cyclo_lab/$DS/ && log "B: dataset on lab225"
rsync -a data_collection/train_config_pick_cube_topdown_500_3cam_heavyaug.json data_collection/state_noise/train_config_A.json lab225:~/cyclo_lab/data_collection/
ssh lab225 'cd ~/cyclo_lab && mkdir -p checkpoints_train && export PATH=~/miniconda3/envs/lerobot/bin:$PATH CUDA_VISIBLE_DEVICES=0 &&
  setsid nohup lerobot-train --config_path=data_collection/train_config_pick_cube_topdown_500_3cam_heavyaug.json > checkpoints_train/pick-cube-topdown-25cm-500-3cam-heavyaug-dp.log 2>&1 < /dev/null &
  sleep 5;
  setsid nohup lerobot-train --config_path=data_collection/train_config_A.json > checkpoints_train/pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg-dp.log 2>&1 < /dev/null &
  sleep 2; pgrep -fa lerobot-train | grep -v pgrep | wc -l'
log "B: DP#1 (heavy aug) and DP#2 (heavy aug + state noise) launched on lab225"

# ---------- C. GR00T: v2.1 conversion on lab225, then train on GPU 1 ----------
ssh lab225 "mkdir -p ~/groot/data && rm -rf ~/groot/data/$SET ~/groot/data/${SET}_v30 && cp -r ~/cyclo_lab/$DS ~/groot/data/$SET &&
  cd ~/groot/Isaac-GR00T-n1.7/scripts/lerobot_conversion && LD_LIBRARY_PATH=\$HOME/groot/ffmpeg/lib HF_HUB_OFFLINE=1 .venv/bin/python convert_v3_to_v2.py --repo-id local/$SET --root ~/groot/data/$SET > ~/groot/data/convert_$SET.log 2>&1;
  cp ~/cyclo_lab/data_collection/groot/modality.json ~/groot/data/$SET/meta/modality.json && ls ~/groot/data/$SET/meta && ls ~/groot/data/$SET/videos/chunk-000 | head -3" && log "C: v2.1 conversion done on lab225" || log "C: v2.1 conversion FAILED (see lab225 ~/groot/data/convert_$SET.log)"
rsync -a --delete lab225:~/groot/data/$SET/ data_local/lerobot/${SET}_v21/ && log "C: v2.1 set copied back ($(ls data_local/lerobot/${SET}_v21/meta | tr '\n' ' '))"
setsid nohup bash data_collection/groot/train_groot_topdown.sh 1 > /dev/null 2>&1 < /dev/null &
log "C: GR00T launched on GPU 1 (log checkpoints_train/groot-pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg.log)"
sleep 600
grep -aE "loss|step|Error|Traceback" checkpoints_train/groot-pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg.log | tail -3 | cut -c1-200
ssh lab225 'for n in pick-cube-topdown-25cm-500-3cam-heavyaug-dp pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg-dp; do echo "== $n: $(grep -aoE "step:[0-9A-Za-z]+|Traceback|Error" ~/cyclo_lab/checkpoints_train/$n.log | tail -1)"; done'

# ---------- D. DR set: wait, merge, convert, train (yesterday's DR recipe) on GPU 4 ----------
for _ in $(seq 1 720); do
    n=$(grep -al "\[COLLECT\] done" data_local/sim_demos/pick_cube_topdown_25cm_dr_p1.log data_local/sim_demos/pick_cube_topdown_25cm_dr_p2.log 2>/dev/null | wc -l)
    [ "$n" -ge 2 ] && break
    sleep 30
done
[ "$n" -ge 2 ] || { log "D: DR collection not finished after 6 h, giving up"; exit 1; }
log "D: DR collection done: $(grep -ah '\[COLLECT\] done' data_local/sim_demos/pick_cube_topdown_25cm_dr_p*.log | cut -c1-80 | tr '\n' ';')"
python3 data_collection/merge_sets.py --out data_local/sim_demos/pick_cube_topdown_25cm_dr_500 data_local/sim_demos/pick_cube_topdown_25cm_dr_p1 data_local/sim_demos/pick_cube_topdown_25cm_dr_p2
DRSET=pick-cube-topdown-25cm-dr-500-3cam
PATH=$ENV/bin:$PATH $ENV/bin/python data_collection/to_lerobot.py --src data_local/sim_demos/pick_cube_topdown_25cm_dr_500 --out data_local/lerobot/$DRSET \
    --repo_id local/$DRSET --task "pick up the lime green block with the left arm" --with_head --resize 240 240 > data_local/lerobot/$DRSET.convert.log 2>&1
log "D: DR v3 set: $(python3 -c "import json;d=json.load(open('data_local/lerobot/$DRSET/meta/info.json'));print(d['total_episodes'],'eps',d['total_frames'],'frames')")"
python3 - <<EOF
import json, copy
c = json.load(open("data_collection/dr_train/train_config_dr_3cam.json"))
c["dataset"]["repo_id"] = "local/$DRSET"; c["dataset"]["root"] = "data_local/lerobot/$DRSET"
c["output_dir"] = "checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp"; c["job_name"] = "pick_cube_topdown_25cm_dr_500_3cam_dp"
json.dump(c, open("data_collection/dr_train/train_config_topdown_dr_3cam.json", "w"), indent=4)
print("DR config written; image_transforms.enable =", c["dataset"]["image_transforms"]["enable"])
EOF
PATH=$ENV/bin:$PATH CUDA_VISIBLE_DEVICES=4 setsid nohup lerobot-train --config_path=data_collection/dr_train/train_config_topdown_dr_3cam.json > checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp.log 2>&1 < /dev/null &
log "D: DR diffusion policy launched on GPU 4 (log checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp.log)"
sleep 300
grep -aoE "step:[0-9A-Za-z]+|Traceback|Error" checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp.log | tail -1
log "PIPELINE DONE"
