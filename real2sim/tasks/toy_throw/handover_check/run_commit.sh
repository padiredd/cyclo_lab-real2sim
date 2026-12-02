#!/bin/bash
# The fix test after the ablation: "commit through the swing" (--ho_commit), plus a second sampling seed of the robot's
# hand-over and of the fix, so 25-episode noise can be judged. Same protocol as run_ablation.sh. Starts when
# run_sync_ref.sh has finished ("[HANDOVER] sync done" in the log); one run at a time on GPU 4.
#   commit       robot's search + blend, no hand-over inside a fast run, policy-server seed 0
#   commit_s1    the same, seed 1
#   base_env_s1  the robot's hand-over (= base_env), seed 1
#   nohup real2sim/tasks/toy_throw/handover_check/run_commit.sh > /dev/null 2>&1 &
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
run() {   # name port seed [eval args]
  name=$1; port=$2; seed=$3; shift 3
  OUT=$OUTROOT/$name
  [ -e $OUT ] && { say "$name: $OUT exists; skipped"; return; }
  gpu_free || { say "$name: GPU $GPU not free for 2 h; skipped"; return; }
  slog=data_local/logs/policy_server_ho_$name.log
  HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU \
    nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python $E/policy_server.py --checkpoint $DP --port $port \
    --scheduler DDIM --num_inference_steps 10 --full_horizon --bench 0 --seed $seed > $slog 2>&1 < /dev/null &
  sp=$!
  for _ in $(seq 1 100); do grep -q "ready on" $slog && break; kill -0 $sp 2>/dev/null || break; sleep 3; done
  if ! grep -q "ready on" $slog; then say "$name: server failed: $(tail -2 $slog)"; kill $sp 2>/dev/null; return; fi
  say "$name: start (seed $seed, $*)"
  real2sim/run.sh --gpu $GPU --name ho_$name --timeout 5400 real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 13 \
    --eval_policy $DP --eval_server $port --eval_points $E/points_yellow25.json \
    --eval_loop robot --latency_s 0.6 --refill_margin_s 0.2 "$@" --max_steps 480 \
    --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 --seed 0 \
    --handover_log $OUT/handover.npz --tick_log $OUT/ticklog.npz \
    --out_dir $OUT > /dev/null 2>&1
  say "$name: $(grep -a '\[EVAL\] summary' data_local/logs/ho_$name.log | tail -1 | cut -c1-140)"
  kill $sp 2>/dev/null; sleep 5
}
until grep -q "\[HANDOVER\] sync done" $L; do sleep 30; done
say "commit runs: start"
run commit      5691 0 --ho_per_env --ho_commit
run commit_s1   5692 1 --ho_per_env --ho_commit
run base_env_s1 5693 1 --ho_per_env
say "[HANDOVER] commit runs done"
