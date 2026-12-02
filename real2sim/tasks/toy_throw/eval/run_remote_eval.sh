#!/bin/bash
# Sim eval of a LeRobot policy that the Isaac container cannot load (OFP, SmolVLA): starts common/policy/policy_server.py
# for the checkpoint on the host, runs the 25 layouts in the real look and in the training look (--look_off), stops the
# server. Protocol: eval/README.md.
#   real2sim/tasks/toy_throw/eval/run_remote_eval.sh RUN LOOP [GPU] [PORT]     LOOP = robot | sync
#   SUFFIX=_steps2 SERVER_ARGS="--num_inference_steps 2" run_remote_eval.sh ...   (a variant: output names get SUFFIX)
#   e.g. run_remote_eval.sh ofp-toythrow-visual-2k robot 4
set -u
cd /mount/scratch4/prabhath/cyclo_lab
RUN=$1; LOOP=$2; GPU=${3:-4}; PORT=${4:-5611}
CK=checkpoints_train/$RUN/checkpoints/last/pretrained_model
[ -f "$CK/model.safetensors" ] || { echo "no checkpoint at $CK"; exit 1; }
SUFFIX=${SUFFIX:-}
SLOG=data_local/logs/policy_server_$RUN$SUFFIX.log
HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU \
  nohup /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/common/policy/policy_server.py \
  --checkpoint "$CK" --port "$PORT" ${SERVER_ARGS:-} > "$SLOG" 2>&1 < /dev/null &
SP=$!
for _ in $(seq 1 150); do
  grep -q "ready on" "$SLOG" && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -5 "$SLOG"; exit 1; }
  sleep 2
done
grep -q "ready on" "$SLOG" || { echo "server not ready"; kill $SP; exit 1; }
for SCENE in real lookoff; do
  NAME=$RUN$SUFFIX; EXTRA=""
  [ $SCENE = lookoff ] && { NAME=${RUN}${SUFFIX}_lookoff; EXTRA="--look_off"; }
  real2sim/run.sh --gpu "$GPU" --name "toy_throw_eval_$NAME" --timeout 5400 real2sim/tasks/toy_throw/collect_throw.py \
    --real_sim $EXTRA --ikea --n 13 --eval_policy "$CK" --eval_server "$PORT" --eval_loop "$LOOP" \
    --eval_points real2sim/tasks/toy_throw/eval/points_throw25.json --grip_close 1.1 --grip_effort 4.0 \
    --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 \
    --out_dir "data_local/outputs/real2sim/tasks/toy_throw/eval/$NAME" > /dev/null 2>&1
  echo "$(date -u +%FT%TZ) $NAME: $(grep -a '\[EVAL\] summary' "data_local/logs/toy_throw_eval_$NAME.log" | tail -1)"
done
kill $SP 2>/dev/null
grep -a "SERVER\] client left\|SERVER\] stop" "$SLOG" | tail -2
