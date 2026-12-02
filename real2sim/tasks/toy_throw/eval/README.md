# Toy-throw policy evaluation in the sim (the block-pick protocol)

User 2026-11-22: "evaluate the diffusion policy on the environment without any randomizations" / "just like we did for
block" / "no DDIM like the real robot" (the robot samples with DDIM, 10 steps) / "remember what we did for block pick".

## Protocol (`collect_throw.py --eval_policy CKPT`)

Same as block_pick/eval/rollout_policy.py `--deploy` (the robot-exact loop that matched the real block results, r 0.99):
- the robot's sampler: DDIM 10 steps; 64-step predictions, the first 32 kept (common/policy/deploy_queue.py
  RobotChunkQueue): the next chunk is requested when < 0.2 s + latency of actions remain, arrives 0.6 s later, is
  spliced at the step closest to the last queued action and blended over 0.2 s; every env shares one 15 Hz clock and the
  physics steps interpolate between consecutive actions; no gripper clamp;
- idle state dims (training range < 1e-2: head, lift, odometry) at the robot's home value (deploy patch);
- cameras: wrists (portrait) + head, stretched to 240x240 with cv2.resize's default (linear) interpolation;
- the throw's own arm path ('delay' model: arm +110 ms, gripper +30 ms, as in the collection) and safety gate
  (throw_safety.py: joint limits, commanded speed / acceleration, torque estimate, table / arm clearances);
- both arms start at home (the demos' start: the policy also has to move the right arm out of the way);
- 25 layouts `points_throw25.json` (make_points.py, seed 2026: the collection's rules, 12 of the 20 basket grid
  points), 400 ticks (26.7 s; demos 22 s); success = the panda at rest inside the basket.
- Scene: `--real_sim` (fitted real look, no randomization) = the block eval's aligned sim; `--look_off`: the env table /
  room with the real head lens, no randomization (the nominal look of the --dr_visual training images).

Output: data_local/outputs/real2sim/tasks/toy_throw/eval/<run>/summary.json + ep<NN>.mp4 (side + head camera).

## Results

| policy | scene | in basket | picked up | safe (gate) |
|---|---|---|---|---|
| dp-toythrow-visual-2k (100k) | real look | 4 / 25 | 10 / 25 | 6 / 25 |
| dp-toythrow-visual-2k (100k) | look off (training look, no DR) | 12 / 25 | 21 / 25 | 12 / 25 |
| dp-toythrow-visual-2k (100k), SYNC loop, 32-step chunks, 0.6 s hold | real look | 8 / 25 | 10 / 25 | 22 / 25 |
| dp-toythrow-visual-2k (100k), SYNC loop, 32-step chunks, 0.6 s hold | look off | 13 / 25 | 16 / 25 | 23 / 25 |
| dp-toythrow-visual-2k (100k), SYNC loop, 64-step chunks, 0.6 s hold | real look | 7 / 25 | 10 / 25 | 21 / 25 |
| dp-toythrow-visual-2k (100k), SYNC loop, 64-step chunks, 0.6 s hold | look off | 13 / 25 | 14 / 25 | 23 / 25 |
| ofp-toythrow-visual-2k (100k), 1 step, robot loop | real look | 0 / 25 | 1 / 25 | 0 / 25 |
| ofp-toythrow-visual-2k (100k), 1 step, robot loop | look off | 0 / 25 | 0 / 25 | 0 / 25 |
| ofp-toythrow-visual-2k (100k), 2 steps (--num_inference_steps 2), robot loop | real look | 0 / 25 | 2 / 25 | 3 / 25 |
| ofp-toythrow-visual-2k (100k), 2 steps, robot loop | look off | 1 / 25 | 1 / 25 | 3 / 25 |
| smolvla-toythrow-visual-2k (20k), sync loop (5-step chunk, no latency) | real look | 0 / 25 | 0 / 25 | 1 / 25 |
| smolvla-toythrow-visual-2k (20k), sync loop | look off | 0 / 25 | 0 / 25 | 3 / 25 |
| smolvla-toythrow-visual-2k-40k (40k), sync loop (5-step chunk, no latency) | real look | 0 / 25 | 0 / 25 | 0 / 25 |
| smolvla-toythrow-visual-2k-40k (40k), sync loop | look off | 0 / 25 | 0 / 25 | 0 / 25 |

- dp, real look: 15 grasps missed (the gripper comes down a few cm off and knocks the panda over); the 4 successes all
  had far baskets (x 0.72-0.77), near baskets were overshot (e.g. basket x 0.47 -> panda at 0.80, -0.40): the throw
  hardly depends on the basket position. Gate flags in 19 / 25: commanded acceleration 45-103 rad/s^2, speed up to 4.8
  rad/s (demos <= 3.64), shoulder torque estimate up to 103 %. Not safe to deploy as is.

- dp, look off: picks 21 / 25 (real look 10 / 25) and near baskets hit (6 of the 12 successes at x 0.47-0.53) -> the
  fitted real look is a large visual gap for this DP (its training images: look off, DR textures, real head lens).
  Still 13 / 25 flagged: commanded acceleration 47-103 rad/s^2 (demos ~12-13), speed 4.8 rad/s, torque up to 101 %
  -> the jerk does not come from the look. Suspect: chunk splices during the swing (0.6 s latency); not tested yet
  (proposed: the same run with --latency_s 0, and an offline check of the jerk inside the policy's own chunks).

## Change log

- 2026-11-22: --eval_policy, --look_off, make_points.py; DP real-look run (above); look-off run started.
- 2026-11-22 (later): placement images of the 25 layouts for the real table. `collect_throw.py --real_sim --ikea
  --eval_placement --out_dir .../eval/placement25` saves the head camera's start image per layout (30 rendered ticks
  first: one render alone leaves ghosts of the previous layout) + the camera; `make_placement.py` adds a top view with
  the distances (cm) from the table's near and left edges to each object's centre. On HF:
  padiredd/dp-toythrow-visual-2k `eval_layouts/` (25 PNG + layouts.json) + a model-card section. Local copies:
  reports/videos/toy_throw_dp_eval/ (5 eval videos + layouts/). Video page: https://claude.ai/artifact/3PiM8PgM22HXrNPb4LBA5r
- 2026-11-22 (later): OFP and SmolVLA cannot be loaded in the Isaac container (no LeRobot), so they run in the host's
  LeRobot env behind a local socket (common/policy/policy_server.py, remote_policy.py; `--eval_server PORT`), with
  LeRobot's own policy class and pre / post processors; runner `run_remote_eval.sh RUN robot|sync`. OFP uses the DP's
  robot loop (32 of 64, 0.6 s latency). SmolVLA's chunk is 5 steps (0.33 s < the 0.6 s latency), so it runs with
  `--eval_loop sync` (LeRobot's select_action loop, no latency): a best case, not the robot loop.
  OFP 1 step: commanded acceleration 131-347 rad/s^2 in every episode, torque estimate up to 240 %. SmolVLA 20k: the
  panda is never touched (lift 4 cm = at rest), 21-22 of 25 flagged (46-144 rad/s^2).
  `offline_chunk_check.py` (training frames): DP 0.006 rad / 3 rad/s^2 inside a chunk, OFP 1 step 0.29 rad / 180, OFP 2
  steps 0.017 / 15, OFP 4 steps 0.014 / 16, SmolVLA 0.012 / 39 (demos <= 6 in those windows). `async_splice_check.py`:
  the robot's queue with a perfect policy flags 9 of 200 episodes (0.6 s latency), with the DP's own chunks 8 of 24.
- 2026-11-23: sync loop for the DP (`--eval_loop sync --sync_hold_s 0.6 --sync_drop_last [--eval_keep 64] --max_steps 480`
  = the robot runtime's sync request mode: a chunk runs to its end minus the last waypoint, the arm holds 0.6 s, the next
  chunk is predicted from the pose reached; no splice). Jerk flags drop from 10 / 13 of 25 (45-103 rad/s^2) to 0-2 of 25
  (40-56), peak commanded speed from 7-8 to 3.6-3.7 rad/s; gate passes 12 -> 23 (look off) and 6 -> 22 (real look).
  Pickups in the look-off scene drop 21 -> 16 / 14 (not diagnosed). `async_splice_check.py` gives the offline version:
  sync 0 of 24 over 40 rad/s^2 with the DP's own chunks; the swing (frames 281-301 in all 500 demos checked) sits
  between the 32-step boundaries 279 / 310 by coincidence, 64-step chunks give boundaries 252 / 315.
  SmolVLA 40k (padiredd/smolvla-toythrow-visual-2k-40k, uploaded 01:50 UTC) sim eval started 02:17 UTC.
- 2026-11-23 SmolVLA 40k: 0 / 25 in both scenes, the panda is never touched (it does not move in any of the 50
  episodes): the right arm parks, the left arm rises to the end-of-throw pose without going down for the pick (seen in
  ep00 look off). Smoother than 20k (jerk flags 0 and 2 episodes against 21 and 22; peak commanded speed 2.0 / 4.7
  rad/s against 7.4 / 8.1), but every episode is flagged for the shoulder torque estimate (84-126 %). Offline on
  training frames it is fine (offline_chunk_check.py: 0.011 rad, 21 rad/s^2 inside a chunk), so the failure is closed-loop.

## Chunk-join check (yellow block DP, 2026-11-30)
User: "does the policy stutter because the 32-step chunks change during the swing". `collect_throw_yb.py --tick_log X.npz`
(new, off by default) saves per physics step the left arm + gripper command and joint positions / velocities, and per
tick the chunk number. `chunk_join_check.py X.npz --summary summary.json` finds the release, the swing (> 20 % of the
peak joint speed) and every chunk join. Run: dp-yellowthrow-715 100k, DDIM-10, the sync loop of the 2026-11-28 eval
(hold 0, last waypoint dropped -> a new chunk every 31 ticks, the tick before each join holds the target), 25 layouts
(`data_local/scratch_claude/sol62/eval_yb/run_ticklog_dp.sh`, output eval_yb/dp_ddim10_ticklog/): 6/25 in, 25 picked, 20 safe.
- Joins at ticks 31k; all 25 releases at ticks 223-246, so every swing ran inside the chunk started at 217. Only ep 17
  had a join in the throw: at release + 2 the command (still 0.146 rad/tick) held one tick, then caught up 0.071 rad;
  peak joint acceleration 124 rad/s^2. Ep 21's join (release + 4) came after the command had stopped: no effect.
- Elsewhere: the join at tick 186 (2.5-4 s before the release, arm lifting at 0.3-0.7 rad/s) hit 22 of 25 episodes, plus
  217 in 3: command held one tick, then 1.5-3x a normal step to catch up; measured peak joint acceleration 59-366 rad/s^2
  vs 22-24 in the swing and a median 23 away from joins and gripper events. The 15 Hz command gate (40 rad/s^2) does
  not see it (the hold and the jump are inside the physics-rate interpolation).
