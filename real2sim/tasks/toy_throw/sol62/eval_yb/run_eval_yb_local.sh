#!/bin/bash
# Closed-loop sim evals of the three yellow-block policies on the lab server (Isaac Sim 5.1 container, GPU 4), one at a
# time: 25 layouts (points_yellow25.json, seed 2027), real look (--real_sim, no visual DR), LeRobot sync loop without a
# latency hold (the chunk's last waypoint dropped as the robot runtime does), 480 ticks, right arm hanging at zero.
# Each policy runs behind policy_server.py (LeRobot env, same GPU), which also times a batch-1 chunk.
# 5.1 differences from the Sol collection: the bowl is opaque light cyan (5.1's real-time renderer drew the translucent
# bowl black), Isaac Sim 5.1 physics / renderer. Log: data_local/logs/eval_yb_local.log. Do not edit while it runs.
cd /mount/scratch4/prabhath/cyclo_lab
E=real2sim/tasks/toy_throw/sol62/eval_yb
L=data_local/logs/eval_yb_local.log
GPU=4
DP=checkpoints_train/dp-yellowthrow-715/checkpoints/100000/pretrained_model
FM=checkpoints_train/fm-yellowthrow-715/checkpoints/100000/pretrained_model
CM=checkpoints_train/cm-yellowthrow-715/checkpoints/050000/pretrained_model
run() {   # name checkpoint port [server args]
  name=$1; ck=$2; port=$3; shift 3
  slog=data_local/logs/policy_server_yb_$name.log
  HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU \
    nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python $E/policy_server.py --checkpoint $ck --port $port "$@" \
    > $slog 2>&1 < /dev/null &
  sp=$!
  for _ in $(seq 1 100); do grep -q "ready on" $slog && break; kill -0 $sp 2>/dev/null || break; sleep 3; done
  if ! grep -q "ready on" $slog; then echo "$(date +%T) $name: server failed: $(tail -2 $slog)" >> $L; kill $sp 2>/dev/null; return; fi
  echo "$(date +%T) $name: $(grep -a 'bench:' $slog | cut -c10-120)" >> $L
  real2sim/run.sh --gpu $GPU --name yb_eval_$name --timeout 5400 real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 13 \
    --eval_policy $ck --eval_server $port --eval_points $E/points_yellow25.json \
    --eval_loop sync --sync_hold_s 0 --sync_drop_last --max_steps 480 \
    --right_park 0 0 0 0 0 0 0 --grip_close 1.1 --grip_effort 4.0 \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 --seed 0 \
    --out_dir data_local/outputs/real2sim/tasks/toy_throw/eval_yb/$name > /dev/null 2>&1
  echo "$(date +%T) $name: $(grep -a '\[EVAL\] summary' data_local/logs/yb_eval_$name.log | tail -1 | cut -c1-120)" >> $L
  kill $sp 2>/dev/null; sleep 3
}
echo "$(date +%F_%T) start (GPU $GPU)" >> $L
run dp_ddim10  $DP 5631 --scheduler DDIM --num_inference_steps 10
run fm_10step  $FM 5632 --num_inference_steps 10
run cm_1step   $CM 5633 --num_inference_steps 1
run dp_ddpm100 $DP 5634 --scheduler DDPM --num_inference_steps 100
run fm_4step   $FM 5635 --num_inference_steps 4
run cm_2step   $CM 5636 --num_inference_steps 2
echo "$(date +%F_%T) [EVALYB] all done" >> $L
