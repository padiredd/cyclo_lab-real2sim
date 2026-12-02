#!/bin/bash
# Sim evals of dp/fm/cm-yellowthrow-5974 on GPU 4 (user 2026-12-01 13:22 MST: "use GPU4 then"), one run at a time.
# Same protocol as the 715 evals, so the numbers compare directly:
#   sync loop  = real2sim/tasks/toy_throw/sol62/eval_yb/run_eval_yb_local.sh (6 configs)
#   robot loop = run_robotloop_fm_cm.sh / run_ticklog_dp_robotloop.sh (RobotChunkQueue latency 0.6 s, refill 0.2 s)
# 25 layouts points_yellow25.json, real look (--real_sim, opaque bowl), Isaac Sim 5.1 container, 480 ticks, right arm
# hanging at zero. Checkpoints: DP 100k, FM 100k, CM 50k. Before each run GPU 4 must have < 2000 MiB in use (waits up
# to 2 h, else skips the run). Outputs eval_yb/<name>_5974/. Log data_local/logs/eval_yb_5974.log. Do not edit while it runs.
#   nohup real2sim/tasks/toy_throw/train/yellow_block_more/eval_5974_gpu4.sh > /dev/null 2>&1 &
cd /mount/scratch4/prabhath/cyclo_lab || exit 2
E=real2sim/tasks/toy_throw/sol62/eval_yb
L=data_local/logs/eval_yb_5974.log
GPU=4
DP=checkpoints_train/dp-yellowthrow-5974/checkpoints/100000/pretrained_model
FM=checkpoints_train/fm-yellowthrow-5974/checkpoints/100000/pretrained_model
CM=checkpoints_train/cm-yellowthrow-5974/checkpoints/050000/pretrained_model
say() { echo "$(date +%F_%T) $*" >> $L; }
gpu_free() {
  for i in $(seq 1 24); do
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==4{print $2}')
    [ "$used" -lt 2000 ] && return 0
    [ $i = 1 ] && say "GPU 4 has ${used} MiB in use; waiting"
    sleep 300
  done
  return 1
}
run() {   # name loop checkpoint port [server args]
  name=${1}_5974; loop=$2; ck=$3; port=$4; shift 4
  OUT=data_local/outputs/real2sim/tasks/toy_throw/eval_yb/$name
  [ -e $OUT ] && { say "$name: $OUT exists; skipped"; return; }
  gpu_free || { say "$name: GPU 4 not free for 2 h; skipped"; return; }
  if [ $loop = sync ]; then LOOP="--eval_loop sync --sync_hold_s 0 --sync_drop_last"
  else LOOP="--eval_loop robot --latency_s 0.6 --refill_margin_s 0.2"; fi
  slog=data_local/logs/policy_server_yb_$name.log
  HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU \
    nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python $E/policy_server.py --checkpoint $ck --port $port "$@" \
    > $slog 2>&1 < /dev/null &
  sp=$!
  for _ in $(seq 1 100); do grep -q "ready on" $slog && break; kill -0 $sp 2>/dev/null || break; sleep 3; done
  if ! grep -q "ready on" $slog; then say "$name: server failed: $(tail -2 $slog)"; kill $sp 2>/dev/null; return; fi
  say "$name: start; $(grep -a 'bench:' $slog | cut -c10-120)"
  real2sim/run.sh --gpu $GPU --name yb_eval_$name --timeout 5400 real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 13 \
    --eval_policy $ck --eval_server $port --eval_points $E/points_yellow25.json \
    $LOOP --max_steps 480 \
    --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 --seed 0 \
    --out_dir $OUT > /dev/null 2>&1
  say "$name: $(grep -a '\[EVAL\] summary' data_local/logs/yb_eval_$name.log | tail -1 | cut -c1-140)"
  kill $sp 2>/dev/null; sleep 5
}
say "start (GPU $GPU)"
# the deployable configs first (sync loop), then the robot loop, then the slower / secondary samplers
run dp_ddim10           sync  $DP 5651 --scheduler DDIM --num_inference_steps 10
run fm_4step            sync  $FM 5652 --num_inference_steps 4
run cm_1step            sync  $CM 5653 --num_inference_steps 1
run dp_ddim10_robotloop robot $DP 5654 --scheduler DDIM --num_inference_steps 10
run fm_4step_robotloop  robot $FM 5655 --num_inference_steps 4
run cm_1step_robotloop  robot $CM 5656 --num_inference_steps 1
run fm_10step           sync  $FM 5657 --num_inference_steps 10
run cm_2step            sync  $CM 5658 --num_inference_steps 2
run dp_ddpm100          sync  $DP 5659 --scheduler DDPM --num_inference_steps 100
say "[EVAL5974] all done"
