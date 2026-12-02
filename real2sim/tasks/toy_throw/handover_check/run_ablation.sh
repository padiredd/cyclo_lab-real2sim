#!/bin/bash
# Hand-over ablation of the async (robot) loop on the yellow-block throw, dp-yellowthrow-5974 (100k), DDIM-10, in sim.
# One run per variant, one at a time on GPU 4: 25 layouts (points_yellow25.json), real look, Isaac Sim 5.1 container,
# 480 ticks, right arm hanging at zero - the protocol of train/yellow_block_more/eval_5974_gpu4.sh, plus the hand-over
# log and the tick log. Variants (README.md):
#   base_env      the robot's hand-over (nearest-pose search +-5, 0.2 s blend, latency 0.6 s), each env its own requests
#   base_shared   the same with the sim's one shared request (= dp_ddim10_robotloop_5974, the earlier eval)
#   time_noblend  the chunk appended by time index, no search, no blend
#   time          appended by time index, blend kept
#   noblend       nearest-pose search kept, no blend
#   seg           search on the last 3 queued actions, arm joints only (position + direction), blend kept
#   lat0          latency 0: same search + blend, but the chunk comes from the current observation
#   statecmd      the policy's arm state = the commanded joints, not the measured ones
#   run_ablation.sh [variant ...]      (default: all, in the order below)
# Before each run GPU 4 must have < 2000 MiB in use (waits up to 2 h, else skips). A variant whose output folder
# exists is skipped. Outputs data_local/outputs/real2sim/tasks/toy_throw/handover_check/<variant>/ (summary.json,
# handover.npz, ticklog.npz, ep*.mp4). Log data_local/logs/handover_check.log. Do not edit while it runs.
#   nohup real2sim/tasks/toy_throw/handover_check/run_ablation.sh > /dev/null 2>&1 &
cd /mount/scratch4/prabhath/cyclo_lab || exit 2
E=real2sim/tasks/toy_throw/sol62/eval_yb
L=data_local/logs/handover_check.log
GPU=4
DP=checkpoints_train/dp-yellowthrow-5974/checkpoints/100000/pretrained_model
OUTROOT=data_local/outputs/real2sim/tasks/toy_throw/handover_check
say() { echo "$(date +%F_%T) $*" >> $L; }
gpu_free() {
  for i in $(seq 1 24); do
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$GPU '$1==g{print $2}')
    [ "$used" -lt 2000 ] && return 0
    [ $i = 1 ] && say "GPU $GPU has ${used} MiB in use; waiting"
    sleep 300
  done
  return 1
}
variant_args() {
  case $1 in
    base_env)     echo "--ho_per_env" ;;
    base_shared)  echo "" ;;
    time_noblend) echo "--ho_per_env --ho_match time --ho_no_blend" ;;
    time)         echo "--ho_per_env --ho_match time" ;;
    noblend)      echo "--ho_per_env --ho_no_blend" ;;
    seg)          echo "--ho_per_env --ho_match seg" ;;
    lat0)         echo "--ho_per_env --latency_s 0" ;;
    statecmd)     echo "--ho_per_env --state_cmd" ;;
    *)            return 1 ;;
  esac
}
run() {   # variant port
  name=$1; port=$2
  extra=$(variant_args $name) || { say "$name: unknown variant"; return; }
  OUT=$OUTROOT/$name
  [ -e $OUT ] && { say "$name: $OUT exists; skipped"; return; }
  gpu_free || { say "$name: GPU $GPU not free for 2 h; skipped"; return; }
  slog=data_local/logs/policy_server_ho_$name.log
  HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU \
    nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python $E/policy_server.py --checkpoint $DP --port $port \
    --scheduler DDIM --num_inference_steps 10 --full_horizon --bench 0 > $slog 2>&1 < /dev/null &
  sp=$!
  for _ in $(seq 1 100); do grep -q "ready on" $slog && break; kill -0 $sp 2>/dev/null || break; sleep 3; done
  if ! grep -q "ready on" $slog; then say "$name: server failed: $(tail -2 $slog)"; kill $sp 2>/dev/null; return; fi
  say "$name: start ($extra)"
  # shellcheck disable=SC2086
  real2sim/run.sh --gpu $GPU --name ho_$name --timeout 5400 real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 13 \
    --eval_policy $DP --eval_server $port --eval_points $E/points_yellow25.json \
    --eval_loop robot --latency_s 0.6 --refill_margin_s 0.2 $extra --max_steps 480 \
    --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 --seed 0 \
    --handover_log $OUT/handover.npz --tick_log $OUT/ticklog.npz \
    --out_dir $OUT > /dev/null 2>&1
  say "$name: $(grep -a '\[EVAL\] summary' data_local/logs/ho_$name.log | tail -1 | cut -c1-140)"
  kill $sp 2>/dev/null; sleep 5
}
[ $# -eq 0 ] && set -- base_env time_noblend lat0 time noblend seg statecmd base_shared
say "start (GPU $GPU): $*"
port=5670
for v in "$@"; do port=$((port + 1)); run $v $port; done
say "[HANDOVER] all done"
