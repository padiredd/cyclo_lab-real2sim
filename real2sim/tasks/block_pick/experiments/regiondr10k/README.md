# regiondr10k: 10K top-down block-pick demos, full left-arm region, dr2 + full domain randomization (2026-11-01)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/regiondr10k/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/regiondr10k/`).

User request: "collect 10k demos with same settings as before but with domain randomization this time too for the
table, texture and all ... If space is less, you can save every 10th demo video"; GPUs 0, 1, 5 (+3, 4), as many
collectors per GPU as fit.

## Settings
Same as region10k (`real2sim/tasks/block_pick/experiments/region10k/README.md`): `--dr2` (start pose +-2 deg both arms, gripper open/close
per episode, 1-2 slow pushes with clean labels, spotlights, camera shifts, timing, wide lights 0.15-3x), table height
-2/-1/0/+1/+2 cm by part, 100 parts x 100 successful eps, `--keep_failed`, SG2 + CAD gripper, calibrated wrists,
29.25 in table, board, area + reach profile, 3 cams. Plus:
- `--dr`: backdrop (real lab photo 0.4 / ambientCG texture 0.5 / grid), table look (nominal 0.25 / colour 0.25 /
  texture 0.5, 75 train textures), block look (hue / saturation / value / roughness, nominal 0.2). Its lights, camera
  and trajectory settings are overridden by dr2's (collect.py: dr2 assigns light_rand / camera_rand / traj_rand last).
- Region fix from the start: `--reach_centre 0.006 0.228 --max_shoulder_dist 0.9` (profile measured in its own frame,
  so the whole 1,154 cm2 region is covered; region10k needed a top-up for the far strip).
- Seeds 30000 + part, output `data_local/sim_demos/regiondr10k_pNNN`, queue `data_local/sim_demos/regiondr10k_queue`.

## Disk: every 10th video
DR videos are 8.8 MB / episode (raw 10K ~88 GB vs ~106 GB free after the local training checkpoints). So
`convert_rolling_prune.sh` converts each finished part to LeRobot (`data_local/lerobot/regiondr10k_parts/pNNN`,
3 cams 240x240), checks converted episodes == successful episodes in index.json, then deletes the raw mp4s of every
episode whose index is not a multiple of 10. obs.npz / meta.json / index.json of every episode stay. Tested on a copy
of the preview (32 eps -> mp4s kept for 0/10/20/30).

## Collectors (~9.3 GB GPU each)
GPU 0 (A40) x4, GPU 1 (A40) x4, GPU 5 (A5000) x2, GPUs 3/4 (A5000, shared with the local DP training, 7.8 GB) x1 each
= 12. A40 at 37.5 / 46 GB (a 5th would need ~47). `add_after_training.sh` adds a 2nd collector on GPUs 3 and 4 when
the local training ends. GPU 2 not used (another user's process).

## Change log
- 2026-11-01 11:22 UTC: preview `regiondr_preview` (GPU 5, 32 eps, seed 30000): 16/16 first batch, 209 s/batch alone;
  backdrop real/texture/off, table nominal/colour/texture, block random all present; head + wrist grid checked.
- 2026-11-01 11:33-11:36 UTC: 12 collectors launched; rolling converter with pruning started (12 parallel).
  Batches 260 s with 12 sharing -> ~31 min/part, ~23 parts/h, ETA ~15:45-16:00 UTC (8:45-9:00 MST).
- 2026-11-01 12:08 UTC: first part through the whole pipeline: p005 collected (100/100), converted, pruned 880 -> 77 MB.
  Measured: A40 x4 ~44 min/part, A5000 x2 ~22 min/part, GPUs 3/4 (with training) ~47 min/part -> ~19 parts/h, ~27/h once
  GPUs 3/4 get 2 collectors; local training slowed 5.7 -> 4.2 step/s (ends ~14:35 UTC). ETA collection ~16:15 UTC.
- 2026-11-01 12:08 UTC: user: "if anything stops fix and relaunch, we are short on time" -> `watchdog.sh` (replaces
  add_after_training.sh, which was stopped): keeps collector slots filled (GPU 0 x4, 1 x4, 5 x2, 3/4 x1 -> x2 after the local
  training), re-collects crashed parts with the same seed (`run_redo.sh`, max 3 tries), restarts the converter, resumes
  the two local DP runs and the lab225 co-training run from checkpoints/last if they stop early. Log
  data_local/sim_demos/regiondr10k_watchdog.log.
