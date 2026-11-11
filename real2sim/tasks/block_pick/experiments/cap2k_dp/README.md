# cap2k_dp: CaP no-retry 2000-demo set + its two DPs (2026-11-03)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/cap2k_dp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/cap2k_dp/`).

User: "remove the retries, and collect the dataset with same settings as the dataset 2000 for motion planner. Use all the
available GPUs" then "once done, merge it and train the same way I am soon training for the 2000 dataset of motionplanner
1. Diffusion Policy with heavy data aug for the 2000 CaP, 2. Co train DP with 2000 episode data CaP and real world pick cube
data with alpha = 0.75 for the real world demos".

Why: both cap1k DPs (retry program + 30 % induced misses + pushes) were 0/100 closed loop (creep down, never close). This set
drops the retry branch and the induced misses and otherwise copies the planner yaw45 2k set, so CaP vs planner is a paired A/B.

## Collection (cap/run_parts.sh, queue data_local/sim_demos/cap2k_v0_queue, parts cap2k_v0_p001-040)
- program cap/programs/block_pick_v0.py, --noise_scale 1.0 (pushes = planner dr2 pushes), --p_miss 0
- 40 parts x 50 successes, seeds 40001-40040 + --parity_rng (same placements as yaw45_pNNN), table dz -2/-1/0/+1/+2 cm cycling
- --yaw_abs_range 0 45, --reach_centre 0.006 0.228, --max_shoulder_dist 0.9, --max_ticks 300, full-region area/profile, dr2,
  SG2 + CAD gripper, table 29.25 in, board (all as yaw45)
- 14 workers: GPU 0 x4, GPU 1 x4, GPU 3/4/5 x2 (GPU 2 = another user's job)

## DPs (configs = real2sim/tasks/block_pick/experiments/yaw45_dp/*.json with the data swapped, make_configs.py)
| run (HF padiredd/<run>) | data | planner twin |
|---|---|---|
| dp-blockpick-cap2k-v0 | pick-cube-cap2k-v0-yaw45-full-dr2-3cam | dp-blockpick-yaw45-2k |
| dp-blockpick-cap2k-v0-cotrain-real075 | pick-cube-cap2k-v0-yaw45-full-dr2-plus-real-lime-3cam (alpha 0.75 real, split 2000) | dp-blockpick-yaw45-2k-cotrain-real075 |
Recipe: heavy image aug, no state noise, 100k steps, batch 32, save every 10k, ResNet18 x 3 cams 240x240, DDPM 100, seed 1000.
Local GPUs 4 and 5 (lab225's 4090 has the two planner runs).

## Files
- pipeline.sh (log checkpoints_train/cap2k_v0_pipeline.log): rolling conversion -> merge -> sim+real merge -> configs ->
  train on GPUs 4/5 -> prune optimizer states -> upload all checkpoints to HF
- make_configs.py; card text in region10k/train/upload_dp_runs.py (CAP2K)

## Change log
- 2026-11-03 09:03 UTC: collection started (14 workers).
- 2026-11-03: pipeline.sh started (conversion runs alongside the collection).

## HF rename 2026-11-03 (user)
padiredd/dp-blockpick-cap2k-v0 -> padiredd/dp-blockpick-cap2k-yaw45, padiredd/dp-blockpick-cap2k-v0-cotrain-real075 ->
padiredd/dp-blockpick-cap2k-yaw45-cotrain-real075 (HfApi.move_repo; model cards updated). Local run dirs, configs and the
dataset keep the cap2k-v0 names (v0 = the no-retry program cap/programs/block_pick_v0.py; data yaw |0-45|).
