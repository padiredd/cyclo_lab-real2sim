#!/bin/bash
# upload_everything.sh (host, background; log data_local/scratch_claude/raw_uploads/upload_everything.log), 2026-11-05.
# User: "upload everything to huggingface". Uploads what is NOT yet on the Hub; deletes NOTHING.
#  1. the 5 local-only v6 cup LeRobot sets (upload_datasets.py, sha-verified, no --delete)
#  2. every raw sim_demos collection as public padiredd/<name>-raw (upload_raw.py, size-verified, VERIFIED markers)
cd /mount/scratch4/prabhath/cyclo_lab
PY=/mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python; export HF_HOME=/mount/scratch3/prabhath/huggingface_cache HF_HUB_DISABLE_PROGRESS_BARS=1
log() { echo "$(date -u +%FT%TZ) $*"; }
log "stage 1: v6 cup LeRobot sets"
$PY real2sim/infra/hf/upload_datasets.py pick-cup-basket-v6-2k-3cam pick-cup-basket-v6-2k-3cam-rstate070 \
    pick-cup-basket-v6-2k-plus-real-3cam pick-cup-basket-v6early-675-3cam pick-cup-basket-cap2k-plus-v6early-3cam
log "stage 2: raw sim_demos collections"
$PY real2sim/infra/hf/upload_raw.py
log "done; VERIFIED markers: $(ls data_local/scratch_claude/raw_uploads/*.VERIFIED 2>/dev/null | wc -l)/10"
