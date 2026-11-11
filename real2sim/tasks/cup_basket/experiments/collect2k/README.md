# cup2k_v3: 2000-success CaP collection for cup-to-basket (2026-11-03)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/collect2k/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/collect2k/`).

User (2026-11-03): "launch a 2000 episode data collection on all available GPUs for cup on basket using CaP".

## What runs
- Program `programs/cup_handover_v3.py` (sha 679e32cbeddc), the version tested in `cup_final_v3_s807` (19/24 = 79 %).
- Settings = that test exactly (`run_parts.sh` COMMON), without `--pen_check` (diagnostic only). NO domain randomization,
  no dr2 pushes / start-pose / gripper randomization, table height fixed: none of these was tested with the bimanual program.
- Part p = one batch of 24 envs, seed 60000 + p, all episodes saved (failures flagged in meta.json / index.json).
- Queue `data_local/sim_demos/cup2k_v3_queue` = "next max", max 108 parts = 2592 episodes, ~2050 successes at 79 %.
  Top up the queue max if the count of successes ends below 2000.
- 9 workers (docker exec -d cyclo_lab): GPU 0 x3, GPU 1 x3 (A40), GPU 3/4/5 x1 (A5000). GPU 2 has another user's job.
  ~11 GB per worker.
- Output `data_local/sim_demos/cup2k_v3_pNNN`, logs `data_local/sim_demos/logs/cup2k_v3_pNNN.log`,
  queue log `data_local/sim_demos/cup2k_v3_queue.log`. ~27 MB / episode -> ~70 GB (186 GB free at launch).

## Progress
`real2sim/tasks/cup_basket/experiments/collect2k/progress.sh`

## Stop
`docker exec cyclo_lab pkill -9 -f "cup2k_v[3]"` (kills workers and Isaac processes).

## Known failure modes kept in the set as flagged failures (from cup_final_v3_s807)
- NOT_ON_TRAY (4/24): cup released upright, then the right arm knocks it over on the retreat / swing home.
- GRASP_LOST (1/24): left rim pinch.
Right grip: position control, cmd 0.50, fingers stop at 0.48, ~2 N·m squeeze; slip median 1.4 mm.

## Change log
- 2026-11-03 17:13 UTC: launched, parts 1-14 started on all 14 workers, no errors at startup.
- 2026-11-03 ~17:28 UTC: 11 of the first 24 parts died with CUDA OOM in analysis/arm_clearance.py (torch.cdist on a 2-env
  chunk = ~490 MB spike; 4 workers per A40 / 2 per A5000 left < 0.5 GB free). Killed everything (no episode had been saved),
  logs kept in data_local/sim_demos/logs/cup2k_v3_crashed_attempt1/. Fix: arm_clearance chunk 2 -> 1 (same exact distance),
  9 workers instead of 14 (GPU 0/1 x3, GPU 3/4/5 x1, ~11.5 GB each). Relaunched 17:36 UTC, queue reset to parts 1-108.
- 2026-11-03 18:1x UTC: part 9 crashed at save: env 0's cup tipped at spawn, the program ended before the first frame, and
  np.stack on the empty buffer raised -> the whole 24-env batch lost. collect_cup_basket.py now skips 0-frame episodes
  (counted in status_counts, not saved). Running parts keep the old code (loaded at start); queue max 108 -> 109 to replace p009.
- 2026-11-03 19:15 UTC: SPEED. Batches took 53-59 min (A5000, 1 worker) and > 95 min (A40, 3 workers): the arm-clearance
  check (torch.cdist in exact "donot_use_mm" mode, 24 x 8.6k x 8.6k points every tick) took ~10 s per tick in a benchmark next to a running worker, i.e. most of the ~5.8 s per tick a batch took. Switched to
  "use_mm_for_euclid_dist": 0.14 s per tick, max difference 0.08 mm (benchmark on random points). Parts running at the time
  finish with the old code; every later part uses the fast one.
- 2026-11-03 19:2x UTC: p010 lost the same way (started 20 s before the 0-frame patch was saved); queue max 109 -> 110.
- 2026-11-03 19:35 UTC: fast clearance confirmed: p013 (A5000) 683 s vs 3183-3566 s before. Success so far 72 % (85/118) -> queue max 110 -> 118 (116 valid parts x ~17.3 successes).
- 2026-11-03 ~20:10 UTC: watch_topup.sh running on the host (nohup, log data_local/sim_demos/cup2k_v3_watch.log): tops up the queue to reach 2000 successes, prints CRASH / FINISHED.
- 2026-11-03 ~20:15 UTC: old-code A40 parts p002, p003 lost to the 0-frame save crash after ~2.5 h (started before the patch). The watcher's top-up covers the missing successes.
- 2026-11-03 23:43 UTC: FINISHED. 121 parts, 2,012 successes / 2,818 episodes (71 %): GRASP_LOST 423, CUP_TIPPED 170, NOT_ON_TRAY 143, HANDOVER_FAILED 45, PINCH_FAILED 11, PLACE_UNREACHABLE 7, MOVING 7. 66 GB raw. Lost parts: p002, p003, p009, p010 (0-frame crash).
