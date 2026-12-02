# Object start poses of the real policy rollouts

The real rollouts (Dropbox, front phone videos at 3840 x 2160) are filmed from a phone standing behind the far board,
looking at the robot. These scripts recover where the objects started so the sim can be evaluated at the same layouts.

- `locate_blocks.py` (block pick): solves the phone camera from table corners, home-pose fingertips and the table's side
  edges in `pick_block_DP_Visual/1.mp4`; finds the lime block (HSV) in each trial's first frame and cuts its ray with the
  block's mid-height plane. Output `data_local/real_rollouts_dropbox/block_positions.json`; points files
  `data_local/replay_test/policy_rank/points_real_<policy>.json`.
- `locate_cups.py` (cup to basket): the phone stayed put and only panned / zoomed, so every first frame is registered to the
  block reference frame (SIFT homography, 1-3 px median at 4K) and the block camera is reused. Cup = lowest blue pixels
  inside the table (the front of its bottom rim) cut with the table plane, moved 3 cm (bottom radius) away from the camera.
  Basket = RANSAC line through the lowest basket pixels on the table plane (its front-bottom edge, 0.7 mm rms); yaw from
  the line, centre = the edge's middle moved back half the SIM basket (0.140 m). Output
  `data_local/real_rollouts_dropbox/cup_positions/` (cup_positions.json, layouts_real_<policy>.json, check_<policy>.jpg).

Findings (2026-11-18): the real basket's front edge is 0.33-0.35 m long in all 100 trials, the sim basket is 0.280 m;
its depth is not measurable from this view (a free-size fit gave 0.20-0.23 m, poorly constrained). The cup trials are a
5 x 5 grid (5 basket positions x 5 cup positions). The Dropbox zip downloaded before 2026-11-18 01:00 had only the block
folders; the full folder (27.6 GB) also has Cup_Handover/ and pick_block_DP_none/ (extracted to
data_local/real_rollouts_dropbox/dl_2026-11-18b/, zip deleted).

## Block layout image (2026-11-18)

`render_block_layout.py` (container) renders the aligned sim from the solved phone camera with all 25 visual-DR eval
blocks at once (one block moved between renders left RTX ghosts, so every block is its own kinematic prim);
`compose_block_layout.py` (host) builds the real composite (median background + each trial's block, nearest on top),
the sim composite, a 50/50 blend and a top view -> `reports/block_layout/block_layout_real_vs_sim.png`
(page: https://claude.ai/artifact/UzNaDeq83QLQN6tESyiiXL). Positions match; yaw does not (the eval points are yaw 0,
the real blocks were turned).
