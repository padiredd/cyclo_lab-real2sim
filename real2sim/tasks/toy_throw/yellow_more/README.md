# More yellow-block -> blue-bowl demos (local Isaac Sim 5.1)

User 2026-12-01 (UTC): collect more demos on the same configuration as the 715-demo Sol set
(HF padiredd/Yellow_block_throw_left_arm_only_715), starting on local GPU 4 at once.

`collect_local.sh` = the Sol worker's flags (real2sim/tasks/toy_throw/sol62/sbatch/collect_yb_worker.sh) in the local
5.1 collector; chunks of 96 episodes, seeds 50000 + k, output data_local/sim_demos/toy_throw_yellow_bowl_local51/c<k>/,
target in <out>/TARGET (default 1000 successes, editable while it runs), log data_local/logs/yb_local51.log.
Not identical to the Sol set: the bowl renders smooth semi-transparent in 5.1 (blue_bowl.sol_material.usda with
--translucency) instead of 6.2's grainy look, and the physics engine version differs. Check chunk c000's success rate
against Sol's 715 / 768 (93 %) and compare head-camera frames before mixing the sets.

## Change log
- 2026-12-01 01:26 UTC: started on GPU 4 (asah4 had a 2 GB server process on the same GPU). Chunk c000 running.
- 2026-12-01 01:28 UTC: first start crashed at the first recorded frame (--no_right_cam removes the right wrist camera,
  common/scene.py wrist_images() still asked for it) -> wrist_images() now skips cameras not in the scene; restarted.
- 2026-12-01 ~01:35 UTC: STOPPED on the user's request: asah4 had started a process on GPU 4 just before ours ("do not
  push it then"). c000 was mid-batch 1, nothing saved; collect_local.sh resumes from c000. watch_gpu.sh = GPU watcher.
- 2026-12-01 ~01:50 UTC: user: "collect demos on sol instead", "1750 more", "I want the Sol material". Sol jobs
  2779605 (workers 1 2 3) + 2779606 (workers 4 5 6), each 1 A100 public, unchanged collect_yellow_bowl.sbatch /
  collect_yb_worker.sh (md5 = the local copies in real2sim/tasks/toy_throw/sol62/sbatch), TARGET=2465 (= 715 + 1750
  successes in DONE chunks; chunks running when it is reached still finish, so a few hundred over). Sol bowl =
  blue_bowl.usda with the Sol material (md5 = data_local/throw_objects/blue_bowl.sol_material.usda). Output on Sol:
  /scratch/padiredd/isaacsim62/out/sim_demos/toy_throw_yellow_bowl/y<W>_c<k>, log runlogs/collect_yellow_bowl.log.
- 2026-12-01 04:37 UTC: user: "GPU4 is also free, launch data collection there", "lets train on 3500". GPU 4 had
  46 MiB / 0 % (nobody on it). Plan for 3,500 total (715 + new): the two Sol jobs stop at ~2,830 (TARGET 2465 +
  last-round overshoot); third Sol job 2788479 (WORKER_IDS "7 8 9", TARGET=3300 Sol total, seeds 47000-49999) and
  local GPU 4 TARGET 170 (file $OUT/TARGET; ~2 chunks) -> ~3,500. Removed the empty root-owned c000 left by the stop
  (rmdir via docker exec). Watcher: watch_gpu.sh <pid> 4. Local 5.1 share ~5 %: check c000 vs Sol before mixing.
- 2026-12-01 04:40 UTC: user: "put another worker on GPU4" -> collect_local_worker.sh (new; WORKER=2: chunks c200..,
  seeds 50200+k, same flags (diffed) and folder, shared TARGET). Running a second copy of collect_local.sh would have
  reused c000 and moved the first worker's chunk aside. Second watcher with TOTAL_MAX_MIB=23500 (2 runs ~20 GB).
- 2026-12-01 04:50 UTC: user: "collect as much as you can, more demos wont hurt", "unless it is bad data". Sol job 3
  (2788479) started 21:39 MST on sg039. Added Sol jobs 2789078 / 79 / 80 (WORKER_IDS "11 12 13" / "14 15 16" /
  "17 18 19", seeds 51000-59999, TARGET=20000, 1-day limit) -> Sol alone passes 3,500 ~22:45 MST. Local TARGET -> 3000
  (~35 chunks, ~1.1 GB each; /mount/scratch4 has 224 GB free). Local 5.1 c000 batch 1: 12/16 in (Sol ~91-93 %) ->
  local set kept SEPARATE (not in the 3,500 training set) until its success rate and head-camera frames are checked.
- 2026-12-01 04:55 UTC: user: "as soon as we have 5k demos stop all then" (= 5,000 successes in the Sol set incl. the
  715; the local 5.1 set is separate). Cancelled the pending 2789078-80 (TARGET 20000), resubmitted as 2789120 / 21 /
  22 (same workers 11-19, TARGET=5000): Sol workers start no chunk once 5,000 is reached, running chunks finish (up to
  ~1 h and a few hundred over). Job 2788479 stops itself at 3,300. stop_local_at_sol.sh 5000 (nohup) polls the Sol count
  every 10 min and sets the local TARGET to 0 at 5,000 (also after 2 h without Sol). Sol count at start: 2,301.
- 2026-12-01 05:05 UTC (22:05 MST): user: "by 12:30am stop all the data collection, then i can instruct you" (training
  choices so far: stop GPU 4 collection at 00:30, 100k steps as the 715 runs; lab225 disk + which policies: pending).
  stop_all_at.sh "2026-12-01 00:30" (nohup, log data_local/logs/yb_stop_all.log): every 2 min runs
  sol_deadline_tick.sh on Sol (= sbatch/yb_deadline_tick.sh: pending throw_yb500 jobs cancelled from 00:15, all at
  00:30; Sol refuses time-limit cuts on running jobs); local TARGET -> 0 at 23:56 (chunk ~30 min), at 00:30 worker loops
  + stop_local_at_sol.sh + container runs killed. Backup on Sol: job 2789929 (yb_stop_0030, --begin 00:30) scancels
  throw_yb500. Training-set copy: train/yellow_block_more/pull_loop.sh (cutoff 00:30 -> chunks_final.txt).
  Local c000 81/96, c200 73/80 in + safe (87 %, Sol ~91-93 %).
- 2026-12-01 00:16 MST: worker 1 stopped after c004 (TARGET 0 at 23:57). FOUND: no local chunk had a DONE marker - the
  chunk folders are created root-owned by the container, so the worker's host-side `touch DONE` failed (and its count
  always read 0). Every chunk's log has "[THROW] done" and 96 episodes -> DONE markers added via docker exec (c000-c004,
  c200-c203; c204 when it ends). Fix for later runs: create the chunk folder on the host before run.sh, or touch DONE
  through docker exec.
