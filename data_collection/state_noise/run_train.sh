#!/usr/bin/env bash
# Launch one state-noise training run on one local GPU (host, not docker).
#   data_collection/state_noise/run_train.sh <gpu> <A|B>
# Log goes next to the output dir: checkpoints_train/<name>.log
set -euo pipefail
GPU=$1
RUN=$2
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=/mount/scratch4/prabhath/envs/lerobot-cyclo
CFG=$HERE/train_config_$RUN.json
OUT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['output_dir'])" "$CFG")
mkdir -p "$(dirname "$OUT")"
export PATH=$ENV/bin:$PATH CUDA_VISIBLE_DEVICES=$GPU
nohup lerobot-train --config_path="$CFG" > "$OUT.log" 2>&1 &
echo "run $RUN on GPU $GPU, pid $!, log $OUT.log"
