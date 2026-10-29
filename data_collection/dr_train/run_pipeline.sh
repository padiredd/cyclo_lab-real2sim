#!/usr/bin/env bash
# Unattended: collect the 250-demo DR set on GPU 3 (container), convert it to LeRobot (3 cams stretched to 240x240),
# then train the 3-cam diffusion policy on GPU 3 (host, the env in $LEROBOT_ENV). Each stage only runs if the one before
# succeeded. Progress in data_collection/dr_train/pipeline.log.
#   setsid nohup data_collection/dr_train/run_pipeline.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # repo root, wherever the repo is cloned
GPU=3
SET=pick_cube_lime_250_board_dr
DS=data_local/lerobot/pick-cube-lime-sim-250-board-dr-3cam
CFG=data_collection/dr_train/train_config_dr_3cam.json
ENV=${LEROBOT_ENV:?"set LEROBOT_ENV to your LeRobot env (conda/venv prefix with bin/lerobot-train)"}
LOG=data_collection/dr_train/pipeline.log
OWNER=$(stat -c %u:%g data_collection/collect.py)
say() { echo "$(date '+%F %T %Z') $*" >> $LOG; }

say "collect $SET on GPU $GPU"
docker exec cyclo_lab bash -c "data_collection/run_collect.sh $GPU $SET --episodes 250 --num_envs 16 --board --dr \
  --centre 0.48 0.19 --jitter 0.05 --max_ticks 400 --seed 6; chown -R $OWNER data_local/sim_demos/$SET data_local/sim_demos/$SET.log"
grep -aq "\[COLLECT\] done" data_local/sim_demos/$SET.log || { say "collect FAILED, see data_local/sim_demos/$SET.log"; exit 1; }
n=$(python3 -c "import json;print(len(json.load(open('data_local/sim_demos/$SET/index.json'))['episodes']))")
say "collect done: $n episodes; $(grep -a '\[COLLECT\] done' data_local/sim_demos/$SET.log)"
[ "$n" -ge 250 ] || { say "too few episodes"; exit 1; }

say "convert -> $DS"
$ENV/bin/python data_collection/to_lerobot.py --src data_local/sim_demos/$SET --out $DS \
  --repo_id local/pick-cube-lime-sim-250-board-dr-3cam --task "pick up the lime green block with the left arm" \
  --with_head --resize 240 240 >> $LOG 2>&1 || { say "convert FAILED"; exit 1; }
say "convert done: $(python3 -c "import json;i=json.load(open('$DS/meta/info.json'));print(i['total_episodes'],'episodes',i['total_frames'],'frames')")"

OUT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['output_dir'])" $CFG)
say "train on GPU $GPU -> $OUT (log $OUT.log); GPU $GPU before start: $(nvidia-smi -i $GPU --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
PATH=$ENV/bin:$PATH CUDA_VISIBLE_DEVICES=$GPU lerobot-train --config_path=$CFG > $OUT.log 2>&1
say "train exited with code $?; $(grep -oE 'step:[0-9KM.]+ .*loss:[0-9.e-]+' $OUT.log | tail -1)"
