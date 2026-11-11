#!/bin/bash
# compose_all_policy_vs_real.sh [jobs]  (host, from the repo root)
# Builds policy_vs_real.mp4 (compose_policy_vs_real.sh) for every finished seed in rollouts/<checkpoint>/seed_NN,
# against the real demo whose rod pose the seed used. Skips seeds that already have one.
cd "$(dirname "$(readlink -f "$0")")/../../../.."  # repo root
JOBS=${1:-6}
for s in rollouts/*/seed_*/rollout_summary.json; do
    d=$(dirname $s)
    [ -f $d/policy_vs_real.mp4 ] && continue
    grep -q "Saved rollout videos" $d/rollout.log 2>/dev/null || continue  # still writing its videos
    ep=$(python3 -c "import json;print(json.load(open('$s'))['real_episode'])")  # <dataset>/<episode>
    ckpt=$(basename $(dirname $d)); seed=${d##*seed_}
    echo "$d data_local/$ep rollouts/rod_alignment/${ep%/*}_real_start_pose/ep${ep#*/}_real_outline.png" \
        "$ckpt seed $seed - rod of real demo ${ep#*/}"
done | xargs -P $JOBS -L 1 bash -c 'real2sim/tasks/rod_pick/video/compose_policy_vs_real.sh "$0" "$1" "$2" "${*:3}" && echo "done $0"'
