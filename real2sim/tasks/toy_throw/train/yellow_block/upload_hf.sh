#!/usr/bin/env bash
# Upload the three yellow-block throw runs to Hugging Face (public, all checkpoints, card from cards/), then verify every
# file by hash. User 2026-11-30: "can you upload". Log: data_local/logs/upload_yellowthrow_hf.log
#   nohup real2sim/tasks/toy_throw/train/yellow_block/upload_hf.sh > data_local/logs/upload_yellowthrow_hf.log 2>&1 &
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../../../.." || exit 2
PY=${LEROBOT_ENV:-/mount/scratch4/prabhath/envs/lerobot-cyclo}/bin/python
export HF_HOME=${HF_HOME:-/mount/scratch3/prabhath/huggingface_cache}
D=real2sim/tasks/toy_throw/train/yellow_block
python3 $D/make_cards.py || exit 1
for r in dp fm cm; do
  run=checkpoints_train/$r-yellowthrow-715
  echo "$(date -u +%FT%TZ) upload $run"
  $PY real2sim/tools/upload_policy.py $run --card $D/cards/$r-yellowthrow-715.md || { echo "upload FAILED: $run"; exit 1; }
done
echo "$(date -u +%FT%TZ) verify"
$PY $D/verify_hf.py checkpoints_train/{dp,fm,cm}-yellowthrow-715
echo "$(date -u +%FT%TZ) [UPLOAD] done (verify exit $?)"
