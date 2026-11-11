# Visual 10k, wider placement: cup-to-basket handover

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/visual10k_wide/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/visual10k_wide/`).

User 2026-11-08: on GPUs 0-3, extend the cup ablation's VISUAL data collection to 10k demos with the same settings, but a
wider range of cup and basket placement. First tests + a placement image; collection only after the user's go.

## Recipe = ablation_vp "visual" set, unchanged except the layout ranges and the seeds
`programs/cup_handover_v6.py`, `--grip_rec_r 0.70 --grip_exec_l 1.4 --max_ticks 900 --min_arm_clearance 0.02`, SG2 + CAD
gripper, wrist calib, board, 29.25 in, 3 cams, 1 batch of 24 envs per part, failures kept, `--split_rng --cup_gripper_rand
--dr_visual`, table dz 0. New: `--layout '<json>'` (collector flag, LayoutConfig overrides) and seeds 90000+ (probe) /
TBD for the 10k (not 60001+: those are the ablation's layouts).

## Files
- `probe_parts.sh <gpu>`: probe worker over an over-wide layout (cup x 0.30-0.68, y -0.04-0.46; basket x 0.40-0.70,
  y -0.70..-0.20, yaw +-30), queue data_local/sim_demos/vwide_probe_queue (16 parts = 384 eps).
- `head_view.py`: head-camera renders of given layouts + the head camera pose/intrinsics (head_camera.json).
- `draw_layout.py`: the placement figure (top view with probe outcomes + head-camera overlay of old/proposed ranges).

## Change log
- 2026-11-08 09:47 UTC: `collect_cup_basket.py --layout` (opt-in; empty = old ranges, ablation runs unaffected). Probe
  launched: 8 workers (GPU 0 x3, 1 x3, 2, 3).
- 2026-11-08 10:48 UTC: probe DONE, 384 eps (vwide_probe_p001-016, seeds 90001-90016), 75 OK overall. Per-stage maps (probe_stats.py):
  cup: left-arm failure ~20-25 % for x 0.30-0.53 at every y in -0.04..0.46, ~35-45 % at x 0.53-0.60, ~80-100 % beyond 0.60.
  basket (placed | reached the place): ~85 % for x 0.40-0.52, y -0.60..-0.30; x >= 0.52 -> 0-60 %, x >= 0.58 -> ~0 %;
  y < -0.60 ~30 %; yaw +-25 fine (+20..30: 4/6). The basket can NOT go further forward than now (x 0.54 old max).
  Head-camera visibility (visibility.py): cup fully in view only for x >= 0.36 (0.32 -> 62 %); basket at x 0.40,
  y -0.56 ~47 % in view = the old range's worst corner (0.40, -0.52) ~50 %.
- PROPOSED (proposed_layout.json): cup x 0.36-0.56, y 0.00-0.42 (old 0.44-0.58 x 0.10-0.30: 20 x 42 vs 14 x 20 cm, 3x area);
  basket x 0.40-0.52, y -0.56..-0.30, yaw +-25 (old 0.40-0.54 x -0.52..-0.36, +-10: 12 x 26 vs 14 x 16 cm + 2.5x yaw).
  Probe episodes with both inside: 24/36 OK (67 %; old visual set ~80 %). Figure: placement.png (draw_layout.py).
  Cost at 67 %: ~15k episodes = ~625 parts, ~375 GB raw at 25 MB/ep (only 236 GB free) -> needs rolling LeRobot conversion
  + raw upload/deletion; ~16 parts/h on GPUs 0-3 (8 workers) -> ~40 h. WAITING for the user's go.
- 2026-11-08 ~11:10 UTC: user asked for a cleaner figure -> shade_regions.py -> placement_regions.png (head camera old vs proposed, shaded centre regions, + top view).
- 2026-11-08 ~11:25 UTC: user asked for a wider basket region. basket_edges.py (place outcome | reached, just outside): x 0.52-0.55 10/13,
  0.55-0.58 7/22, > 0.58 1/47 (unreachable); y -0.56..-0.60 5/7, -0.60..-0.64 5/9, < -0.64 2/14; y -0.30..-0.20 8/20 (cup on the
  basket edge); x < 0.40 impossible (table edge). User chose the wider same-program range: basket x 0.40-0.55, y -0.60..-0.28,
  yaw +-25 (15 x 32 cm) -> proposed_layout.json updated, placement_regions.png re-drawn. Wider would need a new place approach.
- 2026-11-08 ~11:35 UTC: user: "no need for yaw if it will save time, focus on straight placement" -> basket yaw fixed 0
  (yaw_effect.py: placed 22/26 at |yaw| < 10 vs 30/41 at 10-30). proposed_layout.json tray_yaw [0, 0]; image re-drawn.
  Expected yield ~60 % (left stage ~77 % x handover ~97 % x place ~85 %) -> ~16.5k eps, ~690 parts, ~30 h on GPUs 0-3.
- 2026-11-08 ~11:40 UTC: user: "no stick it 10 degree" -> basket yaw +-10 (= the ablation's). FINAL proposal: cup x 0.36-0.56, y 0.00-0.42; basket x 0.40-0.55, y -0.60..-0.28, yaw +-10. Image re-drawn.
- 2026-11-08 ~11:45 UTC: user: keep the cup as far forward as the current demos -> cup x max 0.58 (= ablation). FINAL: cup x 0.36-0.58, y 0.00-0.42; basket x 0.40-0.55, y -0.60..-0.28, yaw +-10. Image re-drawn.

## 10k collection (launched 2026-11-08 11:46 UTC)
User: "collected just like the visual run yesterday without any changes from it, except for the position of cup and basket. As soon
as 2k demos are done, push the raw ones and lerobot ones to huggingface. Delete the raw ones then, and keep the lerobot one ... And
then combine 10k lerobot one."
- `run_parts.sh <gpu>` (container): ablation_vp/run_parts.sh visual flags verbatim + `--layout proposed_layout.json` (file path) +
  seeds 100000 + p; parts data_local/sim_demos/vw10k_pNNN; queue vw10k_queue(.log); retry file vw10k_retry. 8 workers: GPU 0 x3, 1 x3, 2, 3.
- `controller.sh` (host, log vw10k_controller.log): tops up the queue (8 at a time, PER 14), retries parts that ended without
  index.json once (2nd failure -> vw10k_skipped), pauses below 40 GB free disk, closes the queue once 5 chunks exist, then
  FINISHED (vw10k_watch.log) + vw10k_ALL_DONE.
- `chunks.py`: 5 chunks of exactly 2000 successes in part order (cut part keeps its first `keep` successes, the rest are dropped,
  as yesterday's finalize.sh) -> vw10k_chunks.json.
- `watchdog.sh` = ablation_vp/watchdog_v2.sh for vw10k parts (hung part re-run).
- conversion: collect2k_v6/convert_rolling.sh with PREFIX=vw10k PAR=4 -> data_local/lerobot/vw10k_parts (log vw10k_convert.log).
- `chunk_pipeline.sh` (log data_local/lerobot/vw10k_chunks.log, uploads vw10k_uploads.log): per chunk k merge ->
  pick-cup-basket-visual-wide-2k-c<k>-3cam, upload LeRobot -> padiredd/Cup_visual_wide_<k> (kept locally) and raw ->
  padiredd/Cup_visual_wide_<k>_raw (`upload_vw.py`), raw + per-part LeRobot dirs deleted only after the raw upload is VERIFIED;
  after chunk 5: merge -> pick-cup-basket-visual-wide-10k-3cam (local).
- collector `--layout` now also accepts a JSON file path (watchdog re-runs lose the JSON quotes).
- 2026-11-08 ~12:05 UTC: user: probe kept as metadata only -> vwide_probe_p*/ mp4 + obs.npz deleted (meta.json/index.json kept; probe_stats.py etc. still work).
- 2026-11-08 ~12:10 UTC (user: bottle session on GPUs 4/5, queue there once it is done): gpu45_waiter.sh starts one worker per GPU 4/5 after 30 min with no other job on it (log vw10k_gpu45.log).
- 2026-11-08 ~20:05 UTC: BUG FIX: chunk_pipeline.sh + gpu45_waiter.sh did cd ../../../.. (one level above the repo), so chunk 1 (ready since ~18:40 UTC) was never merged/uploaded. Fixed to ../../.., both restarted.
- 2026-11-08 ~23:20 UTC BUG FIX (cost ~3 h of the 8 workers, 20:18-23:15 UTC): after chunk 1's raw parts p001-p144 were deleted (HF upload
  VERIFIED, as designed), controller.sh saw them as "ended without index.json" and queued all 144 for re-collection, and chunks.py
  (recomputed from index.json files) lost chunk 1. Stopped the controller, emptied vw10k_retry (backup vw10k_retry.bak_2026-11-08),
  killed the 8 running duplicate parts, deleted the 68 re-collected p001-p144 dirs (all created after 20:17 UTC, 37 GB).
  chunks.py now FREEZES completed chunks (data_local/sim_demos/vw10k_chunks_frozen.json; chunk 1 = p001-p144, cut p144 keep 9,
  dropped 3 from the HF raw index.json) and writes vw10k_frozen_upto; controller.sh skips retries for parts <= it.
  Backups chunks.py.bak_20261108, controller.sh.bak_20261108. Controller restarted.
- 2026-11-09 01:01 UTC (user: "pause the bottle opening data collection. And use each GPU to the fullest"): bottle run paused
  (bottle_cap/v4_1000/pause.sh), gpu45_waiter.sh stopped, one cup worker started by hand on GPU 4 and on GPU 5 -> 10 workers
  (A40 GPUs 0/1 x3, A5000 GPUs 2-5 x1). Measured: A5000 1 worker = 12 min/part, A40 3 workers = 25 min/part, i.e. the GPUs are
  compute-bound; a 2nd worker on an A5000 would not fit (~12 GB each of 24 GB) and would not add throughput.
