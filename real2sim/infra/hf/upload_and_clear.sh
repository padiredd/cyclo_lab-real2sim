#!/bin/bash
# upload_and_clear.sh (host, background; log checkpoints_train/hf_datasets_upload.log), 2026-11-04:
#  1. upload every merged local LeRobot set (biggest first) to public padiredd/<name>, verify, delete the local copy
#  2. the two 2k_withoutpush sets only after the local trainings that read them have finished
#  3. delete the per-part conversion dirs whose merged set is verified on the Hub (local merged folder gone)
cd /mount/scratch4/prabhath/cyclo_lab
PY=/mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python; export HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_DISABLE_PROGRESS_BARS=1
log() { echo "$(date -u +%FT%TZ) $*"; }
S1="pick-cup-basket-cap2k-3cam pick-cup-basket-cap1k-plus-real-3cam pick-cup-basket-cap1k-3cam
    pick-cube-cap2k-v0-yaw45-full-dr2-3cam pick-cube-cap2k-v0-yaw45-full-dr2-plus-real-lime-3cam
    pick-cube-topdown-yaw45-2k-full-dr2-3cam pick-cube-yaw45-2k-full-dr2-plus-real-lime-3cam
    pick-cube-cap1k-retry-dr2-3cam pick-cube-cap1k-retry-dr2-plus-real-lime-3cam
    pick-cube-topdown-regiondr500-dr-dr2-3cam pick-cube-topdown-25cm-dr-500-3cam pick-cube-topdown-20x25-rt-500-3cam
    pick-cube-topdown-25cm-500-3cam_v21 pick-cube-topdown-25cm-dr-500-3cam_v21 pick-cube-topdown-20x25-rt-500-3cam_v21
    pick-cube-lime-sim-250-board-3cam pick-cube-lime-sim-250-board-dr-3cam"
S2="pick-cube-2k-withoutpush-yaw45-full-dr2-3cam pick-cube-2k-withoutpush-yaw45-full-dr2-plus-real-lime-3cam"
log "stage 1: $(echo $S1 | wc -w) sets"; $PY real2sim/infra/hf/upload_datasets.py $S1 --delete
log "stage 2: waiting for the 2k_withoutpush trainings to finish"
while pgrep -f "lerobot-train.*2k-withoutpush" > /dev/null; do sleep 300; done
$PY real2sim/infra/hf/upload_datasets.py $S2 --delete
log "stage 3: parts dirs"
declare -A PARTS=([cup1k_parts]=pick-cup-basket-cap1k-3cam [cup2k_rest_parts]=pick-cup-basket-cap2k-3cam [cap2k_v0_parts]=pick-cube-cap2k-v0-yaw45-full-dr2-3cam
                  [yaw45_parts]=pick-cube-topdown-yaw45-2k-full-dr2-3cam [2k_withoutpush_parts]=pick-cube-2k-withoutpush-yaw45-full-dr2-3cam)
for p in "${!PARTS[@]}"; do
  if [ -d data_local/lerobot/$p ] && [ ! -d data_local/lerobot/${PARTS[$p]} ]; then rm -rf data_local/lerobot/$p; log "deleted parts dir $p (merged set ${PARTS[$p]} verified on the Hub)"
  else log "kept $p"; fi
done
log "done; $(df -h /mount/scratch4 | tail -1)"
