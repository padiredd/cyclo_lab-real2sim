# Visual vs physical randomization ablation: cup-to-basket handover

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/ablation_vp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/ablation_vp/`).

User 2026-11-07: "do this same 4 dataset collection and training for the cup handover task", trained "the same way" as the
block-pick ablation (real2sim/tasks/block_pick/experiments/ablation_vp) so the results are comparable -> option B: the block-pick-style gripper
randomization is in all four cells, so v6 is NOT reused as "none" (all four sets are collected). Cup colour jitter in the
visual set (= the block-colour jitter).

## Recipe (all four) = the v6 collection + the ablation switches
- `programs/cup_handover_v6.py`, `--grip_rec_r 0.70` (right close recorded 0.70, executed 0.50), `--grip_exec_l 1.4`,
  `--min_arm_clearance 0.02 --max_ticks 900`, SG2 + CAD gripper, wrist calib, board, 29.25 in, 3 cams; part p = 1 batch of
  24 envs, seed 60000 + p (the v6 seeds and layouts), failures kept.
- `--split_rng`: own generator per stream (layout, program params, start pose, gripper l / r / left exec close, each scene
  randomizer by name), `pair_key = [seed, batch, env]` in meta.json -> layouts, program params (incl. PRESHAPE 0.74-0.84,
  BODY_H, pinch, place) and gripper values identical across the four sets.
- `--cup_gripper_rand` (common gripper variance, cup-safe ranges): both arms' open command 0.10-0.157 (only wider than the
  real 0.157, the 89 mm rim), left EXECUTED full close 1.3-1.5 (recorded stays 1.14); right close fixed (0.70 / 0.50).
  Episodes start at their open value. meta.json `gripper_rand`.

| Randomization | visual | physical | both | none |
|---|---|---|---|---|
| layout, program params, gripper (above) | yes | yes | yes | yes |
| table look, backdrop (`--surroundings --rand_table`) | yes | - | yes | - |
| cup colour jitter (CubeRandConfig on the cup's Plastic shader) | yes | - | yes | - |
| dr2 room lights + 0-3 spot lights (aim y widened to -0.60..0.55: handover + basket) | yes | - | yes | - |
| start pose +-2 deg, both arms (StartPoseRandConfig) | - | yes | yes | - |
| camera mount + FOV (DR2_CAMERAS) | - | yes | yes | - |
| table height -2..+2 cm, cycled per part | - | yes | yes | - |

## Files
- `run_parts.sh <gpu> "<sets>"`: container worker, claims a part from the set that is furthest behind; waits (does not
  exit) on empty queues until `data_local/sim_demos/abl_cup_ALL_DONE`.
- `controller.sh`: tops up / caps each set's queue at 2000 successes, writes FINISHED per set, ALL_DONE at the end.
- `preview.sh`: after the block-pick round 2 leaves the GPUs, runs part 1 of each set (24 eps) with 4 workers.
- conversion: `collect2k_v6/convert_rolling.sh` with `PREFIX=abl_cup_<set>`; `finalize.sh <set>`: cut at exactly 2000
  successes in part order (`to_lerobot.py --max_episodes`), merge -> `pick-cup-basket-abl-<set>-2k-3cam`.

## Change log
- 2026-11-07 ~04:40 UTC: code (collect_cup_basket.py: --dr_visual/--dr_physical/--split_rng/--cup_gripper_rand, cup
  colour; to_lerobot.py --max_episodes) + scripts; preview.sh waiting for the GPUs (~06:50 UTC). Full run after the preview
  check: 9 workers (A40 x3, A5000 x1, GPU 5 = user's bottle cap), ~4 x 27 worker-h = ~12 h.
- 2026-11-07: training configs (train/make_configs.py) are generated from the block-pick ablation's frozen base file itself (user: same recipe as block pick); only data/output names differ. The old v6 cup config was already identical apart from those.
- 2026-11-07 06:14 UTC: visual preview crashed at start (ImportError: surroundings/backdrop.py's 'from geometry import' got can_tray/assets/geometry.py, already imported by the cup scene). Fixed in backdrop.py (loads its geometry.py by path); visual p001 re-queued.
- 2026-11-07 06:42 UTC: previews OK (visual 20/24, physical 19/24, none 19/24; pairing 24/24, DR as designed, head-cam grid checked; both p001 re-run after the same ImportError). FULL RUN launched: queues 2..120 (controller tops up / caps at 2000), 9 workers (GPU 0/1 x3, 2/3/4 x1), convert_rolling x4 (PAR 4), finalize.sh x4.
- 2026-11-07 07:20 UTC: user: use GPU 5 too -> 10th worker (GPU 5 x1).
- 2026-11-07 07:37 UTC (user): collect ONE SET AT A TIME, order none -> visual -> physical -> both, so training can start per set. controller.sh stopped, controller_priority.sh started (same log); only the active set's queue is open, parts already in flight finish. ETA none ~10:20, visual ~13:00, physical ~16:00, both ~19:30 UTC.
- 2026-11-07 07:45 UTC (user): train each cup set on lab225 automatically when it finishes; upload the datasets to HF and delete
  the local copies after verifying. train/pipeline_set.sh <set> x4 (logs checkpoints_train/cup_abl_<set>_pipeline.log): waits for
  finalize's "OK: 2000", rsync + check to lab225, launch dp-cupbasket-abl-<set> when < 2 DP runs train there (flock), HF
  padiredd/Ablation_Cup_<set> (+ _raw) with local deletion after verification, then checkpoint upload to padiredd/dp-cupbasket-abl-<set>
  (sha256) and deletion on lab225. Configs: train/make_configs.py (block-pick frozen base).
- 2026-11-07 09:32 UTC: user asked to use the GPUs fully. A40s full (3 workers, 36/46 GB). Memory probe of a 2nd cup worker on an A5000 (GPU 3): peak 23.4 / 24.5 GB -> too tight (OOM would kill 2 parts), kept 1 worker per A5000. Probe deleted.
- 2026-11-07 11:20 UTC: none's pipeline stopped at the rsync check (false MISMATCH: mawk printed the 6.7e9 byte total as 6.70746e+09). Fixed in train/pipeline_set_v2.sh (printf %.0f); old instances killed (they were only waiting), v2 started for all four sets.
- 2026-11-07 13:20 UTC (user away): abl_cup_visual_p059 HUNG right after env setup (log silent 1.5 h, process alive). watchdog.sh
  killed it and re-ran p059 with the same args on GPU 4 (dir was empty, nothing lost; the hung log was overwritten because
  run_cup.sh's own `pkill -f "name <part> "` killed v1's cleanup command). watchdog_v2.sh (PID-only kills, cleanup after
  run_cup.sh exits, STALE 2400 s) now guards all remaining parts; re-runs logged in data_local/sim_demos/abl_cup_watchdog_reruns.log.
