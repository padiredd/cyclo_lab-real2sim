#!/bin/bash
# Upload dp / fm / cm -yellowthrow-5974 to PUBLIC padiredd/<run> (user 2026-12-01 13:25 MST: "upload the 5974 policies
# to huggingface too"), as the 715 runs (yellow_block/upload_hf.sh): root = last checkpoint, step-<N>/ = the others, no
# optimizer state; real2sim/tools/upload_policy.py, then yellow_block/verify_hf.py checks every file (sha256 / git blob).
# The first cards have no eval numbers; once eval_5974_gpu4.sh has finished (or stopped), make_cards_5974.py is re-run
# and only README.md is re-uploaded. Log data_local/logs/upload_yellowthrow_5974_hf.log. Do not edit while it runs.
#   nohup real2sim/tasks/toy_throw/train/yellow_block_more/upload_hf_5974.sh > data_local/logs/upload_yellowthrow_5974_hf.log 2>&1 &
set -uo pipefail
cd /mount/scratch4/prabhath/cyclo_lab || exit 2
PY=/mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python
export HF_HOME=/mount/scratch3/prabhath/huggingface_cache
D=real2sim/tasks/toy_throw/train/yellow_block_more
python3 $D/make_cards_5974.py || exit 1
for r in dp fm cm; do
  run=checkpoints_train/$r-yellowthrow-5974
  echo "$(date -u +%FT%TZ) upload $run"
  $PY real2sim/tools/upload_policy.py $run --card $D/cards/$r-yellowthrow-5974.md || { echo "upload FAILED: $run"; exit 1; }
done
echo "$(date -u +%FT%TZ) verify"
$PY real2sim/tasks/toy_throw/train/yellow_block/verify_hf.py checkpoints_train/{dp,fm,cm}-yellowthrow-5974
rc=$?
echo "$(date -u +%FT%TZ) [UPLOAD] models done (verify exit $rc)"
echo "$(date -u +%FT%TZ) waiting for the evals (data_local/logs/eval_yb_5974.log) and the demo layout file"
until grep -q "\[EVAL5974\] all done" data_local/logs/eval_yb_5974.log || ! pgrep -u "$USER" -f "[e]val_5974_gpu4.sh" > /dev/null; do sleep 120; done
for _ in $(seq 1 60); do [ -f $D/demo_layout_5974.json ] && break; sleep 60; done
python3 $D/make_cards_5974.py || exit 1
for r in dp fm cm; do
  $PY -c "import sys; from huggingface_hub import HfApi; HfApi().upload_file(repo_id=f'padiredd/{sys.argv[1]}', path_or_fileobj=sys.argv[2], path_in_repo='README.md', commit_message='model card with the 2026-12-01 sim evals')" \
    $r-yellowthrow-5974 $D/cards/$r-yellowthrow-5974.md && echo "$(date -u +%FT%TZ) card updated: padiredd/$r-yellowthrow-5974"
done
echo "$(date -u +%FT%TZ) [UPLOAD] all done (verify exit $rc)"
