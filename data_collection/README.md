# Data collection: sim pick-cube demonstrations with a scripted planner

Goal: collect pick-cube demonstrations in the simulator that match the real put-blocks-in-bowl recordings
(omkarpatil/put-blocks-in-bowl, left-arm pink-cube pick), then train a diffusion policy on them (not started).
Everything for this lives in this folder. `REAL_DATA_FINDINGS.md` has the measurements the settings come from.
Last updated 2026-10-27 (training launched).

## How to run

```bash
# 1. collect (inside the container, from the repo root). GPU 4 or 5 only.
docker exec cyclo_lab bash -c 'data_collection/run_collect.sh 4 pick_cube_left --episodes 200 --num_envs 16'
#    -> data_local/sim_demos/pick_cube_left/episode_XXXX/{obs.npz, cam_left_wrist.mp4, cam_right_wrist.mp4, cam_left_head.mp4, meta.json}
#       + index.json (config, args, per-episode outcome) + data_local/sim_demos/pick_cube_left.log
#    Options: --keep_failed, --no_head, --seed N, --cube_x LO HI, --cube_y LO HI, --tilt LO HI, --azimuth LO HI, --arm r

# 2. inspect (container python has numpy; the host python does not)
docker exec cyclo_lab /isaac-sim/python.sh data_collection/inspect_episodes.py data_local/sim_demos/pick_cube_left --detail 5
data_collection/make_strips.sh data_local/sim_demos/pick_cube_left 0 1 2      # host: head-camera strips per phase

# 3. convert to LeRobot v3 (on lab225, where LeRobot 0.6.1 is installed)
PATH=~/miniconda3/envs/lerobot/bin:$PATH python data_collection/to_lerobot.py \
    --src data_local/sim_demos/pick_cube_left --out data_local/lerobot/pick-cube-left-sim --task "pick up the pink cube"
```

## Files

| File | Role |
|---|---|
| `collect_config.py` | Every number in one place (cube, sampling area, grasp angles, timings, gripper values, IK, cameras, success rule), each with the real-data reason |
| `scene.py` | `PickCubeScene`: the BG2 tabletop eval scene (shared `scripts/scripts/lib/dsrl_env.build_env_cfg`) with the rod replaced by the pink cube and the head camera added; reset, observations in the real layout, joint targets, step |
| `arm_ik.py` | `ArmIK`: fingertip (TCP) frame, damped-least-squares differential IK on the 6 moving joints (joint3 locked), posture pull, joint-limit re-solve. Verified against the real demos (below) |
| `grasp_planner.py` | `GraspPlanner`: samples the grasp pose from the real distribution and runs reach, approach, close, hold, lift, final |
| `recorder.py` | `EpisodeRecorder`: per-env buffers, writes obs.npz, mp4s, meta.json |
| `collect.py` | Entry point: batches of envs, reach-checked cube sampling, success rule, index.json |
| `run_collect.sh` | Container wrapper that logs and kills Isaac Sim after "[COLLECT] done" |
| `inspect_episodes.py` | Per-episode and per-phase summary, hand pose at the grasp vs the closest real grasp (joint comparison) |
| `make_strips.sh` | Host-side head-camera frame strips (`analysis/strips/<set>/`) |
| `to_lerobot.py` | Converter to LeRobot v3 with the real datasets' features |
| `analysis/probe_real_grasp.py` | Replays real joint states in sim: grasp pose, approach angles, finger gap, pad geometry |
| `analysis/compare_ik_to_real.py` | Feeds the real hand path to the IK and compares joints frame by frame |
| `analysis/convert_joint_states_npz.py` | Rod demos' joint_states.npz -> the 22-dim 15 fps layout |
| `analysis/run_probe.sh` | Runs an analysis script in the container, kills Isaac Sim when done |
| `analysis/logs/`, `analysis/real_grasp_poses.txt`, `analysis/strips/` | Probe logs, per-episode real grasp poses, frame strips |

Data (untracked): `data_local/real_demos/put-blocks-in-bowl/put_blocks_in_bowl_15fps.npz` (all 78 real episodes' 15 fps
state/action), `data_local/real_demos/pick_blue_cylinder_left_arm_15fps.npz` (rod demos, same layout),
`data_local/sim_demos/<name>/` (collected sets; written by the container as root).

Removed (superseded drafts from the 2026-10-27 morning session): `scripts/scripts/demos/`, `scripts/scripts/lib/ik_planner.py`,
`scripts/scripts/lib/block_pick_env.py`, `source/cyclo_lab/cyclo_lab/assets/object/block.py`.

## Changes on 2026-10-28 evening (user's spec)
1. Block = 5 x 5 x 4 cm, lime green (see 6), vertical through-hole of 1 cm radius: `hole_block_mesh.py` (geometry) + `hole_block.py`
   (Isaac Lab mesh spawner, convex-hull collision). Prim name "PinkCube" kept (a prim named "Cube" breaks the physics
   view); the real object's name is irrelevant to the data.
2. Block position = fixed centre + jitter: centre (0.50, 0.19), +-3 cm in x and y, +-10 deg yaw. The point straight below
   the left wrist camera at the yaml start is (0.615, 0.175) (`analysis/probe_start_camera.py`) but it is 0.86 m from the
   shoulder, beyond the arm's 0.81 m reach at table height; the centre is the nearest reachable point on that line and
   is inside the wrist camera's view at the start.
3. Start pose = yaml (unchanged).
4. Renderer ghost: after a reset the block's previous position lingers as a translucent ghost for ~2-3 s, so the scene
   now renders 60 ticks (4 s) before recording, 120 for the first batch after startup.
5. Pad clearance rule in the planner: a tilted approach puts one finger pad lower than the other; the grasp is raised so
   the lower pad tip stays 5 mm above the table (previously a steep sideways approach pressed a pad into the table).
6. Block colour = lime foam green, sRGB #A0C800 (user's colour pick), stored as linear RGB (0.352, 0.578, 0.0) in the
   config; colour check `analysis/strips/lime_color_check.png`, preview `analysis/videos/lime_block_preview.mp4`.
7. `make_preview.sh <set> <name> <episodes>`: head + both wrist views, episodes back to back ->
   `analysis/videos/<name>.mp4`. Preview of the green block: `analysis/videos/green_block_preview.mp4`.
Result: 6/6 successes over two batches, all phases converge, fingers stop at 0.63-0.68 on the 5 cm block.

## Collected sets
| Set | Spec | Result |
|---|---|---|
| `data_local/sim_demos/pick_cube_lime_100` (seed 1, 16 envs, 2026-10-28) | lime 5x5x4 block with hole, centre (0.50, 0.19) +-3 cm, yaml start | 100 episodes kept, 111/112 attempts succeeded; 153 ticks (10.2 s) each, one 183; lift 10-12 cm; fingers stop at 0.64-0.69; 578 MB; preview `analysis/videos/lime_100_preview.mp4` |
LeRobot v3 version (lab225, 2026-10-28): `~/cyclo_lab/data_local/lerobot/pick-cube-lime-sim-100`: 100 episodes,
15480 frames at 15 fps, observation.state 22, action 16, two wrist videos 424x240 (41 MB). Head video not included by
default (`--with_head`). Two cosmetic differences from the ROBOTIS-converted real sets: LeRobot 0.6.1 writes the video
feature shape as (424, 240, 3) with names height/width/channels (real: (3, 424, 240)) and encodes AV1 instead of H.264;
the LeRobot loader decodes both to the same (3, H, W) tensors. The lab225 lerobot env needed `pip install imageio`.

## What one episode looks like
Robot at the yaml start pose (both arms, gripper open 0.2577). The lime-green 5 x 5 x 4 cm block with the hole is dropped at
the fixed centre (0.50, 0.19) +- 3 cm, yaw +- 10 deg (positions further than 0.80 m from the shoulder are resampled
because the arm cannot reach them at this grasp height). The planner samples an approach axis (tilt 12-31 deg
from vertical, azimuth -70..-10 deg) and closes along the cube face axis nearest the robot's left-right direction, with
the pad tips 1 cm below the cube centre. Reach 5 s, approach 2 s, close 0.7 s (command 0.79; fingers stop at ~0.65 on
the rigid cube, the real foam cube gives 0.75), hold 0.5 s, lift 12 cm in 1.5 s, hold 0.5 s: 153 ticks = 10.2 s.
Success = cube lifted >= 5 cm and the finger joint stopped short of the close command.

## Verification done
- **IK vs real teleoperation** (`analysis/compare_ik_to_real.py`, 10 real episodes, real hand path replayed through the
  IK): joint RMS difference 0.006-0.017 rad per joint from the real start, 0.008-0.025 rad from the yaml start; at the
  close frame the largest difference on any joint is 0.034 rad. The IK reproduces the operator's arm configuration.
- **Smoke tests**: first 4-env run 3/4 (the failure was an out-of-reach corner, now excluded); 8-env run 8/8, every
  reach converged to < 2 mm in 5.0 s, cube lifted 11 cm in all. Strips in `analysis/strips/smoke/`.
- **Joint configuration at the grasp vs the closest real grasp**: within ~0.1 rad on the shoulder/elbow joints; the wrist
  joints (5, 7) differ when the closing yaw differs from the real episode's (the sim follows the cube face exactly, the
  operator does not), e.g. 0.05 rad on all joints when the yaws match (smoke ep 6).

## Open points / decisions
- **Grasp height**: the real hand is ~4 cm higher at the grasp (foam cube, possibly a higher table relative to the
  robot). The sim grasps the rigid cube where it is. Before a real-robot test, measure the real table height relative
  to the robot base or the real cube size and set `CubeConfig.size` / the table accordingly.
- **Cube appearance**: plain magenta cube; the real one has a through-hole. Add a hole (mesh asset) if the wrist images
  need to match more closely.
- **Scene props**: the real scene has a green bowl and an orange cube; not in the sim yet (can be added as static props).
- **Start pose**: yaml exactly. The real demos start with joint7 at -0.22 (yaml 0.11) and the gripper at 0.157 (yaml 0.258).

## Training (2026-10-27, lab225)
Diffusion policy on the LEFT-wrist-only dataset `pick-cube-lime-sim-100-leftcam` (user: the right wrist camera cannot
see the block, so it was removed with `lerobot-edit-dataset --operation.type remove_feature`; 100 eps, 15480 frames,
25 MB). Same recipe as the heavy-augmentation run of 2026-10-22 (LeRobot 0.6.1, ROBOTIS lerobot-cyclo fork): 100 000
steps, batch 8, Adam lr 1e-4 betas (0.95, 0.999) wd 1e-6, cosine schedule with 500 warm-up steps, DDPM 100 train
timesteps, horizon 64 / 32 action steps / 1 obs step, ResNet18 on the left wrist camera, 261 M params (274 M with two
cameras), 15 fps, image transforms ENABLED (ColorJitter, sharpness, affine, perspective, blur, erasing, grayscale; up to
5 per sample, random order). Config: `train_config_pick_cube_leftcam_heavyaug.json` (copy of the heavy-aug config with
only dataset root/repo_id, output_dir and job_name changed; also at `~/cyclo_lab/data_local/lerobot_meta/` on lab225).
Output on lab225: `~/cyclo_lab/checkpoints_train/pick-cube-lime-sim-100-leftcam-heavyaug-dp/` (+ `.log`), checkpoints
every 10k steps, ~19 step/s -> ~1.4 h. Launched directly with `lerobot-train` (not through the train_queue loop, which
prunes intermediate checkpoints). A first two-camera run was killed at step 6k and its files deleted.
Result (finished 21:48 lab225 time, 1 h 23 min, no errors): loss 0.045 at 1k -> 0.011 at 10k -> 0.003 at 50k -> 0.001
at 100k (mean of the last 10k steps 0.0010; about half the loss of the real-data heavy-aug run at every step, expected
for scripted demos with 8 constant action dims). On lab225 only the final 100k `pretrained_model` (1 GB) is kept; the
intermediate checkpoints and all optimizer state were deleted on 2026-10-28 (29 GB). Final model copied to `checkpoints/pick-cube-lime-sim-100-leftcam-heavyaug-dp/pretrained_model/` locally
(input: state 22 + left wrist 3x424x240, output: action 16). Not yet rolled out in sim.

## Rollout of the trained policy (2026-10-27 night, GPU 5)
`rollout_policy.py` (+ `run_rollout.sh`, `sampling.py` = the block sampler shared with collect.py): the rod evals' protocol
in the cube scene: yaml start, the checkpoint's own DDPM sampler, 32 of 64 steps executed per chunk at 15 Hz, success =
block >= 5 cm above its settled height for 15 consecutive ticks, time-out 240 ticks (16 s); block placed like the
training data (centre (0.50, 0.19) +-3 cm, +-10 deg yaw, reach-checked); state dims 8-21 (right arm, head, lift,
odometry; training range < 0.01 rad) pinned to their training midpoint. Head + left-wrist video per episode.

| Run | Result |
|---|---|
| `rollouts/pick_cube/leftcam_50` (seed 0, 25 envs, 12.5 min, 336 MB) | **38/50 picked (76%)**. Picks take 180-236 ticks (demos: 153), lift 10-11 cm. By block x: 0.47-0.49 20/20, 0.49-0.51 10/13, 0.51-0.53 8/17; by y: 0.16-0.18 6/10, 0.18-0.20 12/15, 0.20-0.22 20/25. Failures: 8 never closed the gripper (stalled above the block), 2 lifted the block but only in the last second (ep 21, 39: late picks, failed the 15-tick rule before time-out), 1 partial lift of 3.6 cm (ep 3), 1 closed beside the block (ep 47). |
| `rollouts/pick_cube/leftcam_50_ddim10` (same seed/positions, DDIM-10 eta 0, no video, 4.1 min) | **46/50 picked (92%)**. Paired with the DDPM run: both 35, DDIM only 11, DDPM only 3, neither 1. By x: 20/20, 13/13, 13/17; by y: 10/10, 14/15, 22/25. Picks faster (mean 189 ticks vs 200). All 4 failures = gripper never closed, at x >= 0.51. Deterministic sampling suits the single-mode scripted demos; on the real teleop rod data DDPM beat DDIM-10 (26 vs 20/52). |

## Push-cube task (design + probes, 2026-10-28; no task code yet)
Design (user approved 2026-10-28): the left arm pushes the lime block 10 cm sideways toward the robot's midline (-y) to a
fixed goal with the closed gripper; success = block centre within tolerance of the goal, still upright. Same block,
sampling box, recorder, converter, training recipe and rollout protocol as the pick task.
`analysis/probe_push.py` (`run_probe.sh 4 ... probe_push [--grid jitter]`; logs `analysis/logs/probe_push*.log/json`,
wrist strips `analysis/strips/push_probe_*.png`) measured, with the block + table friction set per env:
- Hand mode: closing axis along world x (fingers side by side across the push, mode B) pushes 8.5-10 cm; closing axis
  along y (mode A) never converges at the pre-push pose (IK error 34-44 mm) and the block slides off (3-5 cm). Mode B.
- Open-loop straight pushes rotate the block 40-66 deg and drift 2 cm in x; closed-loop x re-centring (TCP x tracks
  the block centre every tick) gives 10.6 cm travel, |dyaw| <= 14 deg (yawed blocks square up against the pads),
  |dx| <= 1.6 cm, tilt < 1 deg. Closed-loop is required.
- Friction: 0.3 and 0.6 slide cleanly (tilt <= 3 deg); 1.5 (the pick setting) rocks the block 11-14 deg and the arm
  lags 40-70 mm. The table USD has no physics material (PhysX default 0.5) and the block combines with "max", so
  block friction 0.6 gives an effective 0.6. Use 0.6 for the push block.
- Contact height (lowest pad tip above the table): 2.5 cm converges best (IK 2-9 mm at the box centre) with the same
  push quality as 1.5 cm; tipping limit at 0.6 is 4.2 cm. Contact offset TCP-to-block-face 3.2 cm (mode B, pads closed).
- Reach: the pre-push pose (hand 8.5 cm outside the block's +y face, tilt 20 deg) is fine for block x <= 0.50 but at
  x 0.53 the IK stalls 24-41 mm short and 2 of 3 pushes come up short -> shift the block box centre from x 0.50 to 0.47
  (x 0.44-0.50; the probe's x 0.47 column converged to 2-6 mm).
- Camera: the block stays in the left wrist image for the whole push, just above the fingers.
- Final-design check (mode B, closed loop, friction 0.6, pad tip 2.5 cm, box centre x 0.47, 9 positions over +-3 cm with
  yaw -10/0/10): 9/9 pushes 10.4-10.7 cm, IK 1-15 mm at the pre-push pose, |dx| <= 2.1 cm, |dyaw| <= 14 deg, tilt < 1 deg.
  Video of three of them (corner, centre, far corner; head + both wrists): `analysis/videos/push_probe_preview.mp4`
  (episode mp4s in `analysis/videos/push_probe_set/`).

### Forward push (user's request 2026-10-28: "gripper goes down and pushes forward")
`probe_push.py --push_dir +x` (hand vertical, fingers side by side along y, hover over the spot behind the block,
descend, creep to contact, push +x with lateral re-centring). `probe_reach_map.py` (20 grid points, pad tips 2.5 cm
above the table, closed gripper, vertical hand): IK error <= 1 mm for x <= 0.42 at every y, 6-16 mm at x 0.48,
53-64 mm at x 0.54; unlocking joint3 changes nothing; a 15 deg wrist lean reaches x 0.54 (7-18 mm) but loses x 0.30-0.36.
The shoulder is at (0.006, 0.228, 1.346), i.e. 0.62 m above the table, so a vertical hand runs out of reach near x 0.5.
First forward attempts failed for two reasons: (1) with the box at x 0.47 the block ends beyond x 0.55 -> the arm lags
8-19 cm and the block rocks 14-17 deg; (2) a straight-line move from the start pose (TCP x 0.55, ahead of the block)
to the pre-push point behind the block lands the gripper ON the block (5-6 cm short at all 9 positions).
Final forward design (9/9 ok, logs `probe_push_fwd_design2`): box centre (0.40, 0.19) +-3 cm, yaw +-10; hover at
pad tips 7 cm above the table over the point 3 cm behind the block, vertical descent to pad tips 2.5 cm above the
table, 8 cm push at 3 cm/s, friction 0.6. Pre-push IK error 1.0-1.3 mm in 2 s, pushes 7.9-8.5 cm, |dx| <= 2 cm,
|dyaw| <= 10 deg (the block keeps its yaw), tilt 0, tracking error <= 7.5 mm. Contact offset TCP-to-rear-face 1.3-1.6 cm.
Video `analysis/videos/push_fwd_preview.mp4` (3 positions, head + wrists), episodes in `analysis/videos/push_fwd_set/`.

## Far-edge foam board (2026-10-28)

The real table has a foam board standing on its far edge to hide the lab (user photo; 13.5 in tall, as wide as the
table, top leaning away from the robot, light-grey foam face framed by white tape, bottom taped to the table).

- `collect_config.py`: `BoardConfig` (all numbers + where they come from) and `SceneConfig.board` (default `None`,
  i.e. the original scene). `--board` on `collect.py` / `rollout_policy.py` turns it on.
- `scene.py`: `board_cfgs()`: one static 1 cm cuboid with collision (2.0 m x 0.343 m, pivoted 20 deg about its bottom
  edge), visual-only tape strips on its robot-facing face (white side borders; no top strip, the face colour runs to the top
  edge) and a bottom border plus a strip flat on the table in `bottom_tape_color` 0.5 (renders ~228 vs face ~213).
  `PickCubeScene(..., cfg_hook=...)` lets a script edit the env cfg before the env is built.
- `analysis/preview_board.py`: renders head / left wrist / a phone-like camera, prints the table's bounds and the
  height profile of its top across the far and side edges; images in `analysis/board/` (`lean20_final_*` with the
  board, `no_board_*` without; old renders are deleted when new ones are made).

Placement (user: the board stands exactly on the table edge, as wide as the table):
- The table mesh is a draped cloth. Its top is flat (z 0.720-0.729) to x 1.24 and drops at x 1.25, and to |y| 0.98,
  rolling over by |y| 1.02. The 1.336 / +-1.146 bounding box is the drape and legs below the top, so the board's back
  face is at x 1.245, its bottom at z 0.724, and it spans y +-1.0.
- Lean 20 deg, estimated from the photo (the real head camera cannot resolve it: the top edge moves < 2 px for
  10-30 deg).
- Face grey 0.35 (linear): ~213/255 in the head camera vs ~150 for the table and ~240 for the tape (user: near white,
  not the table colour; 0.06 matched the real head camera at ~100/255, 0.15 gave ~170).
- Note: in the real head camera (omkarpatil/pick-blue-cylinder-right-armx2) the board's bottom is at row 147 of 376,
  which the sim reproduces with the board at x ~1.11, i.e. the real table is ~13 cm shallower than the sim table top.
