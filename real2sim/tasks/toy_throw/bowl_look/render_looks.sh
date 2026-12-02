#!/bin/bash
# Head-camera start views (--eval_placement, real look, 3 layouts of points_look3.json) of each bowl look, one Isaac run
# per look on GPU ${GPU:-4}: current = the opaque 5.1 workaround (no translucency), sol = the Sol material (UsdPreviewSurface,
# opacity 0.35) with translucency on, glass_a/b/c = make_bowl_looks.py variants with translucency on.
# Output data_local/outputs/real2sim/tasks/toy_throw/bowl_look/<look>/head_<id>.png
cd "$(dirname "$(readlink -f "$0")")/../../../.." || exit 2
GPU=${GPU:-4}
D=real2sim/tasks/toy_throw/bowl_look
O=data_local/outputs/real2sim/tasks/toy_throw/bowl_look
LOOKS=${LOOKS:-"current sol glass_a glass_b glass_c"}
for look in $LOOKS; do
  case $look in
    current) extra=() ;;
    sol) extra=(--bowl_usd data_local/throw_objects/blue_bowl.sol_material.usda --translucency) ;;
    *) extra=(--bowl_usd data_local/throw_objects/looks/blue_bowl_$look.usda --translucency) ;;
  esac
  real2sim/run.sh --gpu $GPU --name bowl_look_$look --timeout 1200 real2sim/tasks/toy_throw/collect_throw_yb.py \
    --real_sim --ikea --object yellow --container bowl --n 3 --eval_points $D/points_look3.json --eval_placement \
    --right_park 0 0 0 0 0 0 0 --cam_eye 1.55 -0.10 0.62 --cam_target 0.35 -0.10 0.30 --seed 0 \
    --out_dir $O/$look "${extra[@]}" > /dev/null
  echo "$look: $(ls $O/$look/head_*.png 2>/dev/null | wc -l) images, $(grep -a 'translucency on' data_local/logs/bowl_look_$look.log | cut -c1-60)"
done
