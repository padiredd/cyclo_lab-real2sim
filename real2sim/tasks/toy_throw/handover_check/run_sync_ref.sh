#!/bin/bash
# The synchronous reference for the hand-over ablation: the same policy / layouts / look with LeRobot's sync loop (no
# latency hold, last waypoint dropped = dp_ddim10_5974's protocol), with a tick log so analyse.py can class its swings.
# Starts after run_ablation.sh has finished ("[HANDOVER] all done" in the log). Output .../handover_check/sync/.
#   nohup real2sim/tasks/toy_throw/handover_check/run_sync_ref.sh > /dev/null 2>&1 &
cd /mount/scratch4/prabhath/cyclo_lab || exit 2
E=real2sim/tasks/toy_throw/sol62/eval_yb
L=data_local/logs/handover_check.log
GPU=4
DP=checkpoints_train/dp-yellowthrow-5974/checkpoints/100000/pretrained_model
OUT=data_local/outputs/real2sim/tasks/toy_throw/handover_check/sync
say() { echo "$(date +%F_%T) $*" >> $L; }
until grep -q "\[HANDOVER\] all done" $L; do sleep 30; done
[ -e $OUT ] && { say "sync: $OUT exists; skipped"; exit 0; }
used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$GPU '$1==g{print $2}')
[ "$used" -lt 2000 ] || { say "sync: GPU $GPU has ${used} MiB in use; not started"; exit 1; }
slog=data_local/logs/policy_server_ho_sync.log
HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU \
  nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python $E/policy_server.py --checkpoint $DP --port 5680 \
  --scheduler DDIM --num_inference_steps 10 --bench 0 > $slog 2>&1 < /dev/null &
sp=$!
for _ in $(seq 1 100); do grep -q "ready on" $slog && break; kill -0 $sp 2>/dev/null || break; sleep 3; done
grep -q "ready on" $slog || { say "sync: server failed: $(tail -2 $slog)"; kill $sp 2>/dev/null; exit 1; }
say "sync: start"
real2sim/run.sh --gpu $GPU --name ho_sync --timeout 5400 real2sim/tasks/toy_throw/collect_throw_yb.py \
  --real_sim --ikea --object yellow --container bowl --n 13 \
  --eval_policy $DP --eval_server 5680 --eval_points $E/points_yellow25.json \
  --eval_loop sync --sync_hold_s 0 --sync_drop_last --max_steps 480 \
  --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
  --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 --seed 0 \
  --tick_log $OUT/ticklog.npz --out_dir $OUT > /dev/null 2>&1
say "sync: $(grep -a '\[EVAL\] summary' data_local/logs/ho_sync.log | tail -1 | cut -c1-140)"
kill $sp 2>/dev/null
say "[HANDOVER] sync done"
