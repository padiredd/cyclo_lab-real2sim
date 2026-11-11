# Data collection: sim pick-cube demonstrations with a scripted planner — development history

> Development notes and change log, kept as written. File paths are those of the time; `real2sim/MOVED.md` maps old paths to current ones, and removed scripts are at git tag `pre-cleanup-2026-11-11` (`git show pre-cleanup-2026-11-11:<path>`).

Goal: collect pick-cube demonstrations in the simulator that match the real put-blocks-in-bowl recordings
(omkarpatil/put-blocks-in-bowl, left-arm pink-cube pick), then train a diffusion policy on them (not started).
Everything for this lives in this folder. `REAL_DATA_FINDINGS.md` has the measurements the settings come from.
Last updated 2026-10-27 (training launched).

## How to run

```bash
# 1. collect (inside the container, from the repo root). GPU 4 or 5 only.
docker exec cyclo_lab bash -c 'real2sim/tasks/block_pick/run_collect.sh 4 pick_cube_left --episodes 200 --num_envs 16'
#    -> data_local/sim_demos/pick_cube_left/episode_XXXX/{obs.npz, cam_left_wrist.mp4, cam_right_wrist.mp4, cam_left_head.mp4, meta.json}
#       + index.json (config, args, per-episode outcome) + data_local/sim_demos/logs/pick_cube_left.log
#    Options: --keep_failed, --no_head, --seed N, --cube_x LO HI, --cube_y LO HI, --tilt LO HI, --azimuth LO HI, --arm r

# 2. inspect (container python has numpy; the host python does not)
docker exec cyclo_lab /isaac-sim/python.sh real2sim/tools/inspect_episodes.py data_local/sim_demos/pick_cube_left --detail 5
real2sim/tools/make_strips.sh data_local/sim_demos/pick_cube_left 0 1 2      # host: head-camera strips per phase

# 3. convert to LeRobot v3 (on lab225, where LeRobot 0.6.1 is installed)
PATH=~/miniconda3/envs/lerobot/bin:$PATH python real2sim/tools/to_lerobot.py \
    --src data_local/sim_demos/pick_cube_left --out data_local/lerobot/pick-cube-left-sim --task "pick up the pink cube"
```

## Files

| File | Role |
|---|---|
| `collect_config.py` | Every number in one place (cube, sampling area, grasp angles, timings, gripper values, IK, cameras, success rule), each with the real-data reason |
| `scene.py` | `PickCubeScene`: the BG2 tabletop eval scene (shared `real2sim/common/dsrl_env.build_env_cfg`) with the rod replaced by the pink cube and the head camera added; reset, observations in the real layout, joint targets, step |
| `arm_ik.py` | `ArmIK`: fingertip (TCP) frame, damped-least-squares differential IK on the 6 moving joints (joint3 locked), posture pull, joint-limit re-solve. Verified against the real demos (below) |
| `grasp_planner.py` | `GraspPlanner`: samples the grasp pose from the real distribution and runs reach, approach, close, hold, lift, final |
| `recorder.py` | `EpisodeRecorder`: per-env buffers, writes obs.npz, mp4s, meta.json |
| `collect.py` | Entry point: batches of envs, reach-checked cube sampling, success rule, index.json |
| `run_collect.sh` | Container wrapper that logs and kills Isaac Sim after "[COLLECT] done" |
| `inspect_episodes.py` | Per-episode and per-phase summary, hand pose at the grasp vs the closest real grasp (joint comparison) |
| `make_strips.sh` | Host-side head-camera frame strips (`analysis/strips/<set>/`) |
| `to_lerobot.py` | Converter to LeRobot v3 with the real datasets' features |
| `surroundings/` | Real-lab backdrop around the table for the head camera (`--surroundings`): background extraction, head-camera pose probe, texture baking, tone calibration, `Backdrop` scene class, preview. See `surroundings/README.md` |
| `analysis/probe_real_grasp.py` | Replays real joint states in sim: grasp pose, approach angles, finger gap, pad geometry |
| `analysis/compare_ik_to_real.py` | Feeds the real hand path to the IK and compares joints frame by frame |
| `analysis/convert_joint_states_npz.py` | Rod demos' joint_states.npz -> the 22-dim 15 fps layout |
| `analysis/run_probe.sh` | Runs an analysis script in the container, kills Isaac Sim when done |
| `analysis/logs/`, `analysis/real_grasp_poses.txt`, `analysis/strips/` | Probe logs, per-episode real grasp poses, frame strips |

Data (untracked): `data_local/real_demos/put-blocks-in-bowl/put_blocks_in_bowl_15fps.npz` (all 78 real episodes' 15 fps
state/action), `data_local/real_demos/pick_blue_cylinder_left_arm_15fps.npz` (rod demos, same layout),
`data_local/sim_demos/<name>/` (collected sets; written by the container as root).

Removed (superseded drafts from the 2026-10-27 morning session): `real2sim/demos/`, `real2sim/common/ik_planner.py`,
`real2sim/common/block_pick_env.py`, `source/cyclo_lab/cyclo_lab/assets/object/block.py`.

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
| `data_local/sim_demos/pick_cube_lime_250_board` (seed 3, 16 envs, GPU 4, 2026-10-29, 36 min) | same block and planner, **`--board`** (far-edge foam board + tape), **centre (0.48, 0.19) +-5 cm** (10 x 10 cm box, user; contains the old +-3 cm box, only x > ~0.525 at low y hits the 0.80 m reach check), yaw +-10 deg, yaml start, all three cameras (head + both wrists; convert with `to_lerobot.py --with_head` to keep the head cam) | 250 episodes kept, 256/256 attempts succeeded; block x 0.430-0.528, y 0.140-0.240, roughly uniform (81 inside the old box); 153 ticks each (10 at 183), 38,550 frames; lift 10-12 cm; 1.5 GB. Preview (centre 0.475, seed 2, 16/16): `pick_cube_250_preview`, video `analysis/videos/pick_cube_250_preview.mp4` |
LeRobot v3 version (lab225, 2026-10-28): `~/cyclo_lab/data_local/lerobot/pick-cube-lime-sim-100`: 100 episodes,
15480 frames at 15 fps, observation.state 22, action 16, two wrist videos 424x240 (41 MB). Head video not included by
default (`--with_head`; `--resize H W` stretches every camera to one shape, for 3-camera policies). Two cosmetic differences from the ROBOTIS-converted real sets: LeRobot 0.6.1 writes the video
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


## DR set + training (2026-10-29, local GPU 3, running unattended): see `dr_train/README.md`

## Training on the 250-demo board set (2026-10-29, lab225, running)
Two diffusion policies on `pick_cube_lime_250_board` (250 eps, 38,550 frames, 15 fps), same heavy-augmentation recipe as
the 2026-10-27 run (LeRobot 0.6.1 ROBOTIS fork, 100k steps, batch 8, Adam 1e-4 (0.95, 0.999) wd 1e-6, cosine 500
warm-up, DDPM 100, horizon 64 / 32 / 1 obs, ResNet18 per camera, image transforms on); checkpoints every 20k (lab 3-cam
setting; 10k would not fit lab225's disk). Both share the 4090 (~8-9 step/s each, ~3.2-3.4 h).

| Run | Dataset (lab225 `~/cyclo_lab/data_local/lerobot/`) | Cameras | Params | Config |
|---|---|---|---|---|
| wrist | `pick-cube-lime-sim-250-board-wrist` (101 MB) | left + right wrist, native 424 x 240 | 274,472,400 | `train_config_pick_cube_250_board_wrist_heavyaug.json` |
| 3cam | `pick-cube-lime-sim-250-board-3cam` (153 MB) | head + both wrists, all stretched to 240 x 240 | 287,504,496 | `train_config_pick_cube_250_board_3cam_heavyaug.json` |

The 3-camera run follows the lab's 3-camera recipe (HF `omkarpatil/move-soft-toy-left-dp-cam3-diffusion`: "Diffusion
Policy requires every camera to share one resolution"; the fork's `validate_features` rejects mixed shapes even with
`resize_shape`): every view stretched to 240 x 240, full field of view, no crop or pad (`to_lerobot.py --resize 240 240`,
cv2 INTER_AREA). The lab ran its 3-cam models without augmentation; ours keep heavy augmentation (user). A sim rollout
of the 3-cam policy must apply the same stretch to the head and wrist images. Outputs: lab225
`~/cyclo_lab/checkpoints_train/pick-cube-lime-sim-250-board-{wrist,3cam}-heavyaug-dp/` (+ `.log`).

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
  edge), visual-only tape matching the real head camera: a border along the bottom of the
  robot-facing face in `bottom_tape_color` 0.35 (no top or side strips: face colour to the edges), a white 5 cm strip
  lying on the table along the board's bottom, and two small white 5 cm wide tape patches folded over the table's left and right edges
  (5.5 cm flat on top from |y| 0.915, then down the rounded cloth edge along `patch_profile`, measured from the mesh), 31.5 cm in front of the board (36 cm
  matched the real patches' head-camera rows 180-192; the user moved them 4.5 cm further away).
  `PickCubeScene(..., cfg_hook=...)` lets a script edit the env cfg before the env is built.
- `analysis/preview_board.py`: renders head / left wrist / a phone-like camera, prints the table's bounds and the
  height profile of its top across the far and side edges; images in `analysis/board/` (`lean20_final_*` with the
  board, `no_board_*` without, `lean20_patch_phone.png` a close-up of a folded patch; old renders are deleted when new ones are made).

Placement (user: the board stands exactly on the table edge, as wide as the table):
- The table mesh is a draped cloth. Its top is flat (z 0.720-0.729) to x 1.24 and drops at x 1.25, and to |y| 0.98,
  rolling over by |y| 1.02. The 1.336 / +-1.146 bounding box is the drape and legs below the top, so the board's back
  face is at x 1.245, its bottom at z 0.724, and it spans y +-1.0.
- Lean 20 deg, estimated from the photo (the real head camera cannot resolve it: the top edge moves < 2 px for
  10-30 deg).
- Face grey 0.18 (linear): ~178-183/255 in the head camera vs ~150 for the table; tape toned down (user): bottom
  border 0.35 (~211), table tape and patches 0.4 (~226-238, was ~243 at 0.83)
  (user: light, but toned down from 0.35 = ~213 and 0.25 = ~198; 0.06 matched the real head camera at ~100/255).
- Note: in the real head camera (omkarpatil/pick-blue-cylinder-right-armx2) the board's bottom is at row 147 of 376,
  which the sim reproduces with the board at x ~1.11, i.e. the real table is ~13 cm shallower than the sim table top.

## Surroundings randomization (started 2026-10-28; nothing in the scene yet)

Goal (user): randomize everything the head camera sees around the table (not the table or board, whose placement stays as
is because the real-world policy already works on it). Plan: per-env floor patch over the grid ground plane, backdrop
planes behind the board and beside the table with random textures, part of the time the real lab background.
In the head camera the surroundings are only the strip above the board (rows ~0-22) and the areas beside the board and
table edges; the wrist cameras barely see them.

Step 1 done: `surroundings/extract_backgrounds.py` (host, `/usr/bin/python3`, which has numpy + PIL) makes clean images of
the real lab from the fixed head camera: per-pixel median over 24 frames per episode, plus a "noarm" median over only the
non-arm-black samples (the arms rest at their start pose for much of each episode, so the plain median keeps them).
Run 2026-10-28 on four sessions, both head cameras (`data_local/backgrounds/<session>/`, overview
`data_local/backgrounds/contact_sheet.png`), ~4 min:
right_armx2 (HF omkarpatil/pick-blue-cylinder-right-armx2, head videos downloaded to `data_local/pick-blue-cylinder-right-armx2`,
20 eps), left_arm (26), right_arm (25), handover (11). The noarm images show the lab cleanly around the table; residue of
the rod and arm is left only on the table, which is not used. The sessions differ (people, monitors on/off), so they give
8 real variants (4 sessions x 2 head cameras).

Step 2 done (2026-10-28, user: "go ahead with the projected backdrop"): `collect.py --surroundings` puts a per-env
floor patch and three walls around the table, textured each episode with one of the 8 real backgrounds projected from
the head camera, unlit and invisible to secondary rays. Code: `surroundings/` (README there), `SurroundingsConfig` in
`collect_config.py`, `PickCubeScene` creates the backdrop and picks a variant in `reset(cube_xy_yaw, generator)`, and
`meta.json` records it as `"backdrop"`. Rendered backdrop vs photo: 4.5-6.7 grey levels mean difference after the tone
table; the table's pixels are unchanged. Preview: 16/16 picks, video `analysis/videos/pick_cube_surroundings_preview.mp4`.
No demo run with it yet (user reviews the videos first).

Step 3 (2026-10-29, user: "build these too"): the rest of the randomization, all off by default.
- `--surroundings` now also shows library textures: `surroundings/fetch_textures.py` downloaded 82 CC0 colour maps
  from ambientCG (75 train, 7 held out) to `data_local/textures/ambientcg`; per episode p_real 0.4 real background,
  p_texture 0.5 floor + wall textures (tiled 0.5-2 m), rest grid floor.
- `--rand_table` (`scene_rand.TableRandomizer`, `TableRandConfig`): nominal 25 %, random flat colour 25 %, texture
  50 % through planar texture coordinates (the mesh's own UVs are a baked atlas). Gains tuned on the head camera:
  table grey 101-215 vs nominal 123-148 (texture gain 0.5 / colour value 0.5 had washed most tables out to 200-240).
- `--rand_lights` (`scene_rand.LightRandomizer`, `LightRandConfig`): per env the two ceiling lights (glare spots)
  move +-0.6 m, z 2.4-3.2 m, intensity x0.4-1.6, 3500-7000 K; the shared dome x0.6-1.4 per reset; 20 % nominal.
- `--rand_cameras` (`scene_rand.CameraRandomizer`, `CameraRandConfig`, added 2026-10-29): per env and episode every
  camera's mount (its prim's translate/orient under the link) shifted +-5 mm / turned +-1 deg per axis (wrists),
  +-15 mm / +-2 deg (head), FOV x(1 +- 0.03) via horizontalAperture; 20 % nominal. Checked on the smoke set: head
  framing and board line move, wrist gripper band moves a few px.
- `--rand_cube` (`scene_rand.CubeLookRandomizer`, `CubeRandConfig`, 2026-10-29): block colour jittered in sRGB HSV
  (hue +-0.05, sat +-0.1 clipped, value +-0.1), roughness 0.3-0.8; 20 % nominal lime. Physics/size unchanged.
- `--rand_traj` (`TrajectoryRandConfig`, in `grasp_planner.GraspPlanner`, 2026-10-29): per episode each phase duration
  x0.75-1.35, 0-0.5 s pause at the grasp point before the fingers close, pre-grasp distance 5-11 cm, lift 8-15 cm,
  reach bent through +-4 cm x/y, 0-6 cm z at mid-reach. Start pose (yaml) and grasp angles as before. `meta.json`
  records `"traj"`. Episodes now 133-191 ticks instead of 153; use `--max_ticks 400`.
- `--dr` = all six (was the first three until 2026-10-29); `--area X0 X1 Y0 Y1` = block uniform over a rectangle
  (reach-filtered). `rollout_policy.py --dr` = the first five (no trajectory), plus `--dr_split heldout` for unseen
  textures. `meta.json` records `"dr"`.
- No distractor objects (user, 2026-10-29).
- Block positions (`analysis/plot_block_positions.py` -> `analysis/block_positions.png`): the 250-demo set covers
  x 0.43-0.53, y 0.14-0.24, the right corner of the real grasps (median y 0.29). Proposed `--area 0.36 0.56 0.06 0.42`:
  81 % reachable, 586 cm2 vs 100 cm2, holds 64 of 78 real grasps. Some of those positions are outside the left wrist
  camera's start view, so the head camera matters for them.
- Static check: `analysis/preview_dr.py` -> `analysis/dr/head_grid.png`, `wrist_grid.png`.
- Found: `/World/ground` carries its own sphere light at (0, 0, 2.5); it lights env 0 more than far envs (all data so far).

## Export to the ROBOTIS MCAP layout for real-robot replay (2026-10-29)
- `export_robotis_mcap.py <set> <out> --ref <real episode dir> --episodes ...` writes sim episodes in the Cyclo
  Intelligence `robotis_v2` layout (`<i>/<i>_0.mcap` + metadata.yaml, episode_info.json, camera_info/, robot.urdf,
  videos/<i>_0/<cam>.mp4 + _timestamps.parquet + _recorder_stats.json). Schemas come from the reference real bag.
  Leader command topics = sim actions, /joint_states = sim state (real 25-joint order), both resampled 15 -> 100 Hz;
  videos frame-repeated to 30 fps; no sim right head cam, so cam_right_head.mp4 = left head copy.
- Checked: decoded leader commands equal the sim actions (<= 2 mrad at the sim ticks), and
  `real2sim/tasks/rod_pick/real_demos/extract_joint_states.py` reads the export (1014 states, 304 frames per camera).
- Uploaded eps 160, 242, 245, 178, 221 of pick_cube_lime_250_board as folders 0-4 to the HF dataset
  `padiredd/pick-cube-lime-sim-250-board-replay5` (reference: omkarpatil/pick-blue-cylinder-right-armx2 episode 0).

## Real-gripper scene: SG2 + Rev 1 fingertip pads + 29 in table (2026-10-29): see `real_gripper/README.md`
- The real gripper is an RH-P12-RN(A) **Rev 1** (fingertip pads); the robot USDs carry the Rev 0 finger mesh. The real
  robot is the SG2; the real table is 29 in. New opt-in flags on collect.py / rollout_policy.py: `--robot sg2`,
  `--rev1_pads`, `--table_29in` (defaults unchanged). Pads are generated by `real_gripper/make_pad_layer.py`.

## 2026-10-30: top-down grasp at half height, 29.25 in table, 25 x 25 cm area (user)
GraspConfig defaults changed: tilt (0, 0) (straight down), pad_tip_below_centre 0.0 (fingertips at the block's half
height, pads on its upper half); old values 12-31 deg / 1 cm kept in the comments. New collect.py flags: --table_in 29.25
(table top 0.7429 m via table_raise_for_inches), --cad_gripper, --wrist_calib DIR. Robot: --robot sg2 --cad_gripper
--wrist_calib real_gripper/analysis/wrist_calib (today's real-matched gripper + cameras). Area --area 0.23 0.48 0.065
0.315 (25 x 25 cm, centre (0.355, 0.19); the SG2 reach disc ends at x ~0.48-0.50 so the box sits fully inside it).
Preview pick_cube_topdown_preview (seed 7): 5/5, tilt 0.0-0.1 deg, fingertips 2.0-2.6 cm above the table, lifts 11-12 cm;
video analysis/videos/pick_cube_topdown_preview.mp4, sheets analysis/topdown_preview_{head,wrist}.png.
Full run: pick_cube_topdown_25cm_p1..p4 (125 eps each, seeds 101-104, 16 envs) on GPUs 1, 3, 4, 5 -> merge afterwards.
Update: pad_tip_below_centre -0.005 (fingertips 0.5 cm above the block centre, user). The run at 0.0 was stopped and
deleted; final collection pick_cube_topdown_25cm_p1..p4 = 4 x 125 eps, seeds 111-114, no DR, GPUs 1,3,4,5.

## 2026-10-30 unattended pipeline (user asleep): pipeline_2026-10-30.sh (log pipeline_2026-10-30.log, detached)
A: wait for data_local/lerobot/pick-cube-topdown-25cm-500-3cam (v3, 3 cams 240x240; restarts the converter if it died).
B: lab225 ~/cyclo_lab: DP#1 train_config_pick_cube_topdown_500_3cam_heavyaug.json -> checkpoints_train/pick-cube-topdown-25cm-500-3cam-heavyaug-dp,
   DP#2 state_noise/make_configs.py A (1 deg joint noise; lab225's lerobot-cyclo patched with fork.patch today) ->
   checkpoints_train/pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg-dp. Both on the 4090, 100k steps, save every 20k.
C: v3 -> v2.1 on lab225 (~/groot/data/<set>, convert_v3_to_v2.py, modality.json added) -> local data_local/lerobot/<set>_v21;
   groot/train_groot_topdown.sh 1 -> checkpoints_train/groot-pick-cube-topdown-25cm-500-3cam-heavyaug-sn1deg (GPU 1 A40).
D: DR collection pick_cube_topdown_25cm_dr_p1/p2 (GPUs 3, 5; camera randomizer path fix in scene_rand.py) -> merge ->
   data_local/lerobot/pick-cube-topdown-25cm-dr-500-3cam -> dr_train/train_config_topdown_dr_3cam.json (yesterday's DR recipe:
   no image aug, no noise) -> checkpoints_train/pick-cube-topdown-25cm-dr-500-3cam-dp on GPU 4.

## 2026-10-30 ~17:00-17:40 UTC: pipeline follow-up (user: "do that")
Status found: A done (500 eps, 77,220 frames); B DP#1 heavy-aug done on lab225 14:12 UTC (100k steps 1 h 36, loss 0.001, ckpts
20k..100k, 17 GB); DP#2 never started (the ssh line `cd ~/cyclo_lab && ... nohup ... &` backgrounds the cd with the first launch, so
the second lerobot-train ran from $HOME); C conversion failed (convert_v3_to_v2.py joins `--root/<repo-id>`, so the pipeline's root
pointed one level too deep and it tried a Hub download; the `;` after it hid the error) and GR00T crashed on the missing
meta/episodes.jsonl; D DR p2 done (250 eps, 253 ok / 51 fail, 47 min), DR p1 hung after env setup on GPU 3 (0 eps, wrapper timeout).
Fixes: stalled pipeline killed. DP#2 relaunched on lab225 (train_config_A.json, ~17.4 step/s, ETA ~1 h 35). Conversion redone with
`--repo-id <set> --root ~/groot/data` and ~/groot/ffmpeg/bin on PATH (500 per-camera videos, v2.1), copied to
data_local/lerobot/pick-cube-topdown-25cm-500-3cam_v21, GR00T relaunched on GPU 1 (train_groot_topdown.sh; ~1.4 s/step ->
100k steps ~39 h). DR p1 re-collected on GPU 3 (seed 131, 250 eps; p2 was seed 122) and pipeline_2026-10-30_D.sh (log
pipeline_2026-10-30_D.log) waits for it, merges to pick_cube_topdown_25cm_dr_500, converts, trains the DR DP on GPU 4.
rollout_policy.py gained --table_in / --cad_gripper / --wrist_calib (same semantics as collect.py) so evals can use the SG2 +
CAD gripper + calibrated wrist cams the sets were recorded with. DP#1 100k copied to
checkpoints/pick-cube-topdown-25cm-500-3cam-heavyaug-dp/pretrained_model; evals topdown500_heavyaug_{ddpm,ddim10}_50 (50 eps,
--robot sg2 --cad_gripper --wrist_calib ... --table_in 29.25 --area 0.23 0.48 0.065 0.315 --board) on GPUs 5 / 4.
Eval results (DP#1 heavy-aug 100k, 50 eps): DDPM 15/50 (30%), DDIM-10 22/50 (44%); paired both 13, DDIM-only 9, DDPM-only 2.
All failures: gripper fully closed, block never moved (<2 cm), max lift <1 cm, timed out at 240 ticks; i.e. the gripper closes
above / short of the block (wrist frames: block still small and off-centre between the fingers when it closes; successes have
the block filling the view). Failures everywhere, worst at x 0.20-0.25 (0/6 both samplers) and y 0.05-0.10. Frame sheet:
scratchpad ddpm_fail_sheet.png (not kept). Far below the 250-board slanted-grasp model (94/86%).

## 2026-10-30 ~22:30 UTC: why the top-down policy is weak (user: data collection? overtraining?)
1. Area bug: the table's near edge is at x ~0.27 (block centre >= 0.273 stays on it); --area starts at 0.23, so blocks with
   x < 0.273 fall off before anything moves. Collection: those attempts failed and were discarded (most of the 107 collector
   failures; no demo has x < 0.273). Eval: 9/50 episodes impossible (settled z 0.02-0.35), 0/9 for every checkpoint.
   -> use --area 0.28 0.48 0.065 0.315 (or similar) for this scene in collection AND eval.
2. Demos are clean: close at 4.60 +- 0.20 cm TCP above the cube centre, xy error 0.19 cm, all 500 lift >= 10.6 cm;
   rollout head/left-wrist frames match the demos pixel for pixel (rollout saves no right-wrist video; the policy gets it).
3. Overtraining is real: DDIM-10, same 50 positions: 100k 22/50 (valid 22/41), **60k 32/50 (64%; valid 32/41 = 78%)**;
   paired 60k-only 12 vs 100k-only 2. 20k/40k/80k evals launched (topdown500_heavyaug_{20000,40000,80000}_ddim10_50).
   Checkpoints copied to checkpoints/pick-cube-topdown-25cm-500-3cam-heavyaug-dp/ckpt_<step>/pretrained_model.
4. Remaining failures = closes above/short of the block; top-down grasp (fingertips 0.5 cm above centre) leaves ~1.5 cm of
   pad overlap, 32-step open-loop chunks (2.1 s) vs a 2 s descent.

## 2026-10-30 ~22:45 UTC: root cause found (user: "figure out what the issue is")
Evals on the SAME 50 positions (DDIM-10 unless noted; "valid" = the 41 episodes whose block stayed on the table):
| policy (trained on the top-down 500 set) | all | valid |
| heavy-aug 20k / 40k / 60k / 80k / 100k | 20 / 25 / 32 / 22 / 22 | 49 / 61 / 78 / 54 / 54 % |
| heavy-aug 100k, DDPM | 15 | 37 % |
| heavy-aug + 1 deg state noise 100k | 35 | 85 % |
| DR set (trajectory randomization + visual DR), 100k, clean scene | 41 | **100 %** |
Trace of the heavy-aug 60k policy (rollout_policy.py --trace, analysis/trace_close_stats.py): failures close with the TCP
6.1-6.5 cm above the cube centre (demos 4.60 +- 0.20) and 3-5 cm beside it; the lowest point of the whole episode is still
5.6-5.9 cm, so the arm never finishes the descent; it closes at tick 96-153 regardless. Picked episodes are also high
(5.1 cm) and 1.8 cm off; the top-down grasp's ~1.5 cm of pad overlap turns that error into a miss.
**Root cause: the clean demos are one path at one pace (every demo closes at tick 105, reach exactly 5 s), so the policy
learns a clock from the joint state instead of servoing on the images.** Trajectory randomization breaks that (DR demos
close at tick 92-160); state noise weakens the clock (85 %). The area bug (x0 0.23 past the table edge) adds 9/50
impossible episodes. Checkpoint choice is secondary (60k best of a noisy 49-78 % band).
Fix launched: pipeline_2026-10-30_E.sh (log pipeline_2026-10-30_E.log): clean visuals + --rand_traj only, --area 0.28 0.48
0.065 0.315 (20 x 25 cm), 2 x 250 eps (seeds 141/142, GPUs 3/4), heavy-aug DP on lab225
(train_config_pick_cube_topdown_rt_3cam_heavyaug.json), then 60k/100k DDIM-10 + 100k DDPM evals on GPU 5.
Late evals (same 50 positions, DDIM-10, valid = 41): DR set 60k 39/41 (95 %), state-noise 60k 37/41 (90 %); heavy-aug 100k
re-run with --trace 19/50 (vs 22/50 earlier: +-3 is DDIM sampling noise). Pipeline E collecting since 22:42 UTC (GPUs 3, 4).

## 2026-10-31 ~02:20 UTC: edge-point evaluation of the DR policy (user)
rollout_policy.py gained `--points <json>` (fixed [x, y, yaw] block poses, one per episode). Points file
`analysis/points/topdown_edge18.json` = 18 points on the perimeter of the 20 x 25 cm area (x 0.28/0.48, y 0.065/0.315, 5 cm
steps, yaw 0). New `analysis/grid_rollout_video.py` = all episodes of a run playing at once (head view + wrist inset, labelled,
green/red border) + a position map. DR policy 100k (pick-cube-topdown-25cm-dr-500-3cam-dp):
| sampler | picked | failures |
| DDIM-10 | 16/18 | both NEAR corners (0.28, 0.065) and (0.28, 0.315) |
| DDPM | 14/18 | (0.28, 0.065), (0.28, 0.115), (0.28, 0.315), (0.48, 0.065) |
Failures close 6.4-6.5 cm above the block centre (demos 4.6) and 3.3-3.5 cm off, biased toward the area centre. The near
edge (x 0.28) is below the head camera's field of view at the start (block at x 0.48 is visible, at 0.28 it is not), so only
the wrist cameras see it there; demo coverage at the corners is fine (7-11 demos within 3 cm of each corner).
Videos: analysis/videos/edge18_dr100k_{ddim10,ddpm}_grid.mp4; maps analysis/edge18_dr100k_{ddim10,ddpm}_map.png.

## 2026-10-31: logs folder
Collection logs now go to `data_local/sim_demos/logs/<name>.log` (run_collect.sh and can_tray/run_collect.sh); the existing
logs were moved there. The dated pipeline_2026-10-30*.sh scripts (finished) still name the old paths.
