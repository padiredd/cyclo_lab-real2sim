# Replay test: does the sim do what the real robot did?

Goal: make the sim a faithful copy of the real robot. The test: take a real recorded episode (Omkar's ROBOTIS
recordings on Hugging Face), give the sim robot exactly what the real robot got, and check that the sim behaves the
same — same joint positions over time, same grasp, same lift, same camera pictures. Every gap it finds is something
to fix in the sim; after each fix the same test shows whether the gap closed.

Datasets (all ROBOTIS MCAP recordings, same format: `/joint_states` 100 Hz, leader commands 100 Hz, 3 cameras 30 fps):

| task | HF dataset | local copy | episodes | object pose source |
|---|---|---|---|---|
| rod pick | omkarpatil/pick-blue-cylinder-left-arm | data_local/pick-blue-cylinder-left-arm | 26 | rod fitted to the real first wrist frames (rollouts/rod_alignment/..._sg2_real_start_pose) |
| block pick | omkarpatil/pick-lime-block | data_local/real_lime_block/raw | 15 | `fit_objects.py --task block_pick` (lime mask, all 3 cameras) |
| cup handover | omkarpatil/pick-cup-and-place-on-basket | data_local/real_cup_basket/raw | 19 | `fit_objects.py --task cup_basket` (blue cup + beige basket masks) |

The replay scene (`sim_scene.py`) is the same robot and room for every task; `--task` swaps the objects
(`TASK_OBJECTS`): the rod; the 5 x 5 x 4 cm lime foam block (the block collectors' `cube_cfg`); the hollow blue cup and the
upturned woven basket (the cup collector's assets). Per-episode object poses: `SimParams.rod_poses` (rod) /
`SimParams.object_poses` (the others, written by `fit_objects.py`).

## The three steps

1. `extract.py` (host) — one `episode.npz` per real episode: measured joint positions / velocities / efforts
   (gripper effort = motor current), the leader commands, and the camera frame times, all on one clock.
2. `replay.py` (container, Isaac; scene and settings in `sim_scene.py`) — two passes per episode:
   - **drive**: sim robot starts at the real first joint state, object at its real pose; the real leader commands are
     fed in open loop, one physics step per command (100 Hz). Records joints, efforts, fingertips, object pose, and
     camera frames at the real frame times. Tests the dynamics: arm response, grasp, lift.
   - **pose**: sim robot set to the real *measured* joints at every frame (no dynamics), object held at its real pose,
     until the first gripper close. Tests the cameras/looks with no dynamics error mixed in; also gives the real
     fingertip path through the sim's kinematics for the whole episode.
   Sim settings come from `SimParams` (defaults = the SG2 rod-pick evaluation scene) and can be overridden with
   `--params file.json`, e.g. `{"cmd_delay_ms": 110}`, `{"robot_gravity": true}`, `{"physics_hz": 240}`,
   `{"actuators": {"DY_80": {"stiffness": 300}}}`.
3. `compare.py` (host) — per episode: joints (RMS, max, best timing shift), where the gripper stops on the object,
   fingertip distance sim vs real, object lift/tilt, camera pixel difference; plots, side-by-side videos (real / sim
   rows; pose video adds a 50/50 blend row) and a summary table over all episodes.

Alignment tools (container, Isaac; shared code in `fit_common.py`):
- `probe_gripper_gap.py` — the gripper as a ruler: where the sim gripper stops on spheres of known diameter. Reading the
  real stop values off this curve gives object widths (rod 0.42 -> 7.5 cm, lime block 0.78 -> 3.85 cm).
- `fit_rod.py` — the rod's pose on the table (and optionally its size and height) from real frames: robot at the real
  measured joints at 4 moments before the grasp, sim rod silhouette vs the real blue pixels (IoU) in all 3 cameras;
  head-camera grid search for where the rod is along its own axis, then cross-entropy refinement.
- `fit_rod_look.py` — the rod's colour and roughness from real rod pixels.
- `fit_objects.py` — the same fit for the block, cup and basket (`--task block_pick | cup_basket`): colour masks
  (lime / blue / beige, small gaps closed, also on the sim silhouettes since the sim basket's weave has real holes),
  pooled IoU (close-up frames count most), head-camera coarse grid -> local grid over all frames -> cross-entropy;
  size variants (`--block_sizes`, `--cup_scales`, `--basket_scales`), each object keeps its best (`chosen.json`).
- `poses_from_grasp.py` (host) — corrects the image-fitted poses with the real grasp: at the real gripper's stop the pads
  are on the object (block: centre under the pad midpoint, faces across the closing axis; cup: the rim wall under the
  pinch). The image fits are 1-3 cm off in some episodes; this pins them to a few mm.
- `fit_cup_track.py` — the real cup's full pose during the carry from the real frames, in the left hand's frame, next
  to the replay's cup at the same moments (the cup's counterpart of `fit_rod_track.py`).
- `fit_head_cam.py` — the head camera mount (with the real ZED lens) from the arms' silhouettes; checked on block and
  cup frames too (`--params` with the calibration: the refit moves it < 5 mm / 0.5 deg).

## Commands

```bash
# host venv with numpy pyarrow mcap mcap-ros2-support opencv-python-headless matplotlib
PY=/mount/scratch4/prabhath/venvs/replay_tools/bin/python
$PY real2sim/replay_test/extract.py data_local/pick-blue-cylinder-left-arm data_local/replay_test/rod_pick
real2sim/run.sh --gpu 4 --name replay_rod_baseline real2sim/replay_test/replay.py --task rod_pick \
    --episodes data_local/replay_test/rod_pick --out data_local/replay_test/rod_pick_runs/baseline
$PY real2sim/replay_test/compare.py data_local/replay_test/rod_pick data_local/replay_test/rod_pick_runs/baseline
# -> data_local/replay_test/rod_pick_runs_compare/baseline/{summary.md, ep<i>/joints.png, hand_object.png, compare_*.mp4}
# a dynamics variant (drive pass only), compared with the baseline's pose pass:
real2sim/run.sh --gpu 5 real2sim/replay_test/replay.py --task rod_pick --episodes data_local/replay_test/rod_pick \
    --out data_local/replay_test/rod_pick_runs/delay110 --params data_local/replay_test/params/delay110.json --passes drive
$PY real2sim/replay_test/compare.py data_local/replay_test/rod_pick data_local/replay_test/rod_pick_runs/delay110 \
    --pose_from data_local/replay_test/rod_pick_runs/baseline
```

## Using the aligned settings in the tasks (`--real_sim`)

What the replays established is available to every collector and evaluation as opt-in flags (defaults unchanged, so
old commands reproduce old results). `--real_sim` = `--real_setup` plus all of them:

| flag | what | where |
|---|---|---|
| `--head_calib real2sim/assets/real_gripper/head_calib/head.json` | real ZED head lens on the mount fitted to real frames | `common/cameras.add_head_camera(calib)` |
| `--real_dynamics` | arm commands 110 ms late, gripper commands 30 ms late (`common/delayed_action.py`), gripper closing speed 1.35 rad/s, 120 Hz physics (decimation 8 at 15 Hz) | `common/env.RealDynamics`, `build_env_cfg(real_dynamics=)` |
| `--foam_block` | block contact 10000 N/m (the real foam squeezes: gripper holds at ~0.80, rigid 0.68) | `collect_config.FOAM_BLOCK`, `CubeConfig.compliance` |
| `--thin_cup` | handover cup with a 3 mm collider wall (default 12 mm) and a 3000 N/m soft contact | `cli.REAL_CUP_USD`, `SceneConfig.cup_usd` |
| `--light_scale 0.7` | all lights x0.7: the sim images were ~25 % brighter than the real ones in every camera | `SceneConfig.light_scale` |

Scripts: `tasks/block_pick/{collect,collect_cap}.py`, `tasks/block_pick/eval/rollout_policy.py`,
`tasks/cup_basket/{collect_cup_basket,preview_scene}.py`, `tasks/cup_basket/eval/rollout_cup.py` (its own scene: add
`--head_calib ... --real_dynamics --thin_cup`), the drawer scripts; rod: `tasks/rod_pick/rollout/eval_batched.py
--real_sim --poses data_local/replay_test/params/rod_poses_head.json` (29.25 in table, board, 7.5 cm rod, no gripper
clamp, real dynamics). The thin cup is a generated asset: `real2sim/run.sh --gpu 4 real2sim/assets/objects/build_usd.py
cup_handover_real 1.0 0.003 soft=3000`. Smoke test (block planner, 8 episodes, seed 5): `--real_setup` 8/8, `--real_sim` 8/8;
arm lag behind the 15 Hz actions 90 -> 190 ms, gripper while holding 0.69 -> 0.72 (the planner commands only 0.79).

## What the real recordings say about the real robot (measured 2026-11-13, rod ep 0/5/12, block ep 0, cup ep 0)

- Arm joints 1-6 follow the leader command **~160 ms late** (joint 7 ~105 ms), then track it to 1-3 mrad. Same on all
  three tasks, so it is the robot, not the operator.
- The gripper is current-limited: it closes until it touches the object and then holds at a constant current
  (~660, the configured limit). It stops at 0.42 on the rod, 0.78 on the lime block.
- The arm joints carry gravity load (non-zero effort); the sim runs the robot with gravity off.
- Head and lift never move (same values in all three datasets, so one head-camera calibration serves all tasks).
- (2026-11-14) The gripper trails its command by only **~80 ms** (free closing, rod episodes) and closes at most
  **~1.35 rad/s** (all tasks; the sim limit was 2.2). The operators command past the joint limit (up to 1.62) and the
  real joint reads up to 1.135 (cup rim pinch); a sim clamp at 1.10 throws that squeeze away.
- (2026-11-14) Cup episodes: the left rim pinch is either firm (command >= 1.2 -> 1.135 at the current limit) or light
  (command ~1.11 -> 1.11 at 5-70 current); the right hand always reaches its command (0.49-0.68) at low current: it
  cradles the cup rather than squeezing it.

## Change log

- 2026-11-13: folder created. extract.py (all 26 rod episodes extracted), replay.py (drive + pose passes, sim at
  100 Hz physics instead of the env's 60 Hz, user request), compare.py. First result on rod ep 0 (eval scene,
  100 Hz): arm joints match after a timing shift (sim ~110 ms early), sim gripper stops at 0.33 on the rod vs 0.42
  real (sim rod too thick), fingertips within 6 mm median, sim rod lifts but shakes +-1 cm in the grasp.
- 2026-11-13: baseline on all 26 rod episodes (eval scene, 100 Hz): sim picks 16/26 (real 26/26); arm 110 ms early
  (8.7 mrad RMS), 2.0 mrad after the shift; `{"cmd_delay_ms": 110}` removes the timing gap (2.4 mrad) but not the misses
  (17/26). Pixel difference ~50/45/40 (head/L/R, 0-255). Sim rod too bright (RGB ~60,75,145 vs real ~20,40,95).
- 2026-11-13: gripper ruler (probe_gripper_gap.py): the real rod is 7.5 cm across where the gripper holds it (sim rod
  9 cm). Image size scan was flat at 7.2-8.4 cm. Free-height image fits put the rod 4.5-6.6 cm above the eval-scene
  table, but that is the camera's depth/height ambiguity: the real fingertips at the grasp (0.814 m, pads ~0.787 m) put
  the rod centre on the user's measured 29.25 in table (0.780 m) to ~1 cm, while the eval scene's table (0.7256 m) is
  2.4 cm too low, so the old replay closed the fingers over the top of the rod. The rod-pick eval scene never had the
  29.25 in table (only the block/cup --real_setup scenes do). Refit: rod resting on the 29.25 in table (table_raise
  0.0174), board on, x/y/yaw only.
- 2026-11-14: aligned_v1 replay (7.5 cm rod at the 29.25 in-table fit, board, 110 ms delay): sim gripper stops match
  real (ep0 0.429 vs 0.420, ep1 0.434 vs 0.426), episode 2 now picked, rod shake gone (0.05-0.2 mm/step vs 4.7);
  remaining: rod rises tilted ~10 deg (right end up), real rises level. Suspect: the rod's position along its axis (y),
  which only the head camera sees, and the head camera was uncalibrated (rod IoU 0.37).
- 2026-11-14: fit_head_cam.py: head camera = real ZED lens (camera_info) + mount fitted from the arms' silhouettes in
  24 real frames (8 episodes): correction ~14 mm / ~1 deg, arm IoU 0.53 -> 0.64 (data_local/replay_test/head_calib2/).
  (Camera.set_world_poses put the camera inside the head: stale parent transform; the camera prim's own
  translate/orient ops are moved instead, as the DR camera jitter does.) With it, the rod resting on the 29.25 in
  table matches in all three cameras (ep0 head IoU 0.40 -> 0.78, overall 0.82, better than the free-height fit's
  0.80): the "rod 5 cm higher" was the uncalibrated head camera; the user's table measurement is right.
- 2026-11-14: rod length scan (fit_rod.py --lengths 0.85-1.0, 8 episodes, calibrated head cam, data_local/replay_test/
  rod_fit/length/): mean IoU 0.774 / 0.784 / 0.793 / 0.788, so the length doesn't matter.
  aligned_v2 replay (aligned_v1 + calibrated head camera + rod poses refit with it, rod_poses_head.json): arm RMS after
  shift 1.7 mrad (v1 2.1), head pixel diff 52 (v1 60), wrist cams unchanged (43 / 39); picked 24/26 (v1 25/26):
  ep 0 is a new miss (gripper closed to 1.10 on nothing; its rod moved 1.1 cm in y with the refit), ep 19 misses in
  both. Cause of the two misses not looked at yet.
- 2026-11-14: fit_rod_track.py: the real rod's pose during the lift from real frames (eps 0, 1, 5, 8, 12;
  data_local/replay_test/rod_track/). The real rod tilts too, ~4-10 deg right end up, not level as I thought before.
  The sim (aligned_v1) tilts a bit more, ~10-11 deg; height matches within ~1 cm. Ep 0's late frames fit poorly
  (IoU 0.42) and read 28 deg, don't trust them.
- 2026-11-14 evening, all three tasks (user: "fix it for all the tasks"):
  - Block and cup episodes extracted (data_local/replay_test/{block_pick,cup_basket}); replay.py `--task block_pick |
    cup_basket` (sim_scene.TASK_OBJECTS; objects placed twice a few steps apart, see below); compare.py per-task success
    (rod / block lifted, cup placed upright on the basket), gripper stop measured while the close command is held (the
    last-second rule measured the cup after its release), real reference = the real gripper closed (block ep 8 never does).
  - Head camera: the rod-episode calibration holds on block and cup frames (refit moves it 2-5 mm / 0.1-0.5 deg; IoU
    0.736 -> 0.739, 0.714 -> 0.723). Saved as assets/real_gripper/head_calib/head.json.
  - Object fits (fit_objects.py): block 5 cm confirmed (pooled IoU 0.70 vs 0.61 at 4.5 cm), mean 0.65 over 15 episodes
    (best of two runs per episode -> params/block_poses.json); cup + basket over 19 episodes: basket x1.05 (IoU 0.85),
    the cup fits best x1.15 wider than the user's 3.5 in (0.69 vs 0.66 at x1.10). The user is sure of the 3.5 in, so
    the replay decides (cup v3 vs v5 below). Basket IoU was capped at ~0.6 until the sim silhouette got the same gap
    closing as the real mask (the sim basket's weave has real holes).
  - Gripper timing: without a delay the sim gripper was 30 ms early, with the arms' 110 ms it is 60 ms late; the real
    gripper trails its command ~80 ms and closes <= 1.35 rad/s (sim limit 2.2) -> `gripper_delay_ms` 30 +
    `velocity_limit_sim` 1.35. The 1.10 command clamp is dropped (`gripper_max` 2.0): the real joint reaches 1.135.
  - Gripper force: the ruler (probe_gripper_gap.py, spheres) is the same at 6 and 30 N m. 6 N m (~ the real 661 mA
    current limit) loses grasps the real robot kept: rod v4 23/26 (two rods slip out after the lift), cups slip out of
    the rim pinch during the carry. The sim keeps 30 N m.
  - Foam block: a rigid 5 cm block stops the sim gripper at 0.68 (real 0.78-0.83). PhysX compliant contact on the block
    (SimParams.compliance, probe_gripper_gap.py --block_k): at 30 N m 10000 N/m gives stops centred on the real ones
    (6 episodes, +-0.05) with every pick kept (15000: 0.04 short; at 6 N m 2500 matched but 1000 let the fingers through).
  - Rod ep 0: not the rod pose. The first placement of a fresh sim leaves the rod rolling 1-3.5 cm; the same placement
    repeated stays put (probes/rod_roll_probe.py). replay.start() now places the objects twice, 5 steps apart.
    (Spawning the rod resting on the raised table did not change it, but is kept.) Rod ep 19 is a borderline real grasp
    27 mm off the usual hand-rod offset: the real finger rolls the rod in, the sim one pushes it out.
  - Cup collider: geometry.CUP_HOLLOW_WALL is 12 mm (real 1.5 mm, thickened for robust CaP pinches); the sim left pinch
    stops at 0.98 vs real 1.135 and the cup sits differently in the hand. build_usd.py `cup_handover_real <scale> <wall>`
    writes a thin-wall variant (3 mm) at a chosen footprint scale. Cup replays (19 episodes, placed on the basket):
    v1 x1.15 12 mm 6 N m 6/19; v2 x1.15 3 mm 6 N m 7/19 (left stop 1.08 vs 1.135); v4 x1.15 12 mm 30 N m 1/19.
    At 30 N m: v3 = the user's measured cup (3.5 in) with a 3 mm wall 7/19 (lifted 15); v5 = the same at x1.15 4/19 (the
    image fits over-estimate the cup: the user's measurement is right); v6 = v3 + cup friction 2.0 no better (3/7 vs 4/7
    on the same episodes). v3 failures: 5 dropped at the handover (the right hand does not hold the cup when the left
    opens), 4 never lifted (the left pinch tips the cup over), 2 slip out of the left pinch before the right closes, 1
    topples on the basket. Real vs sim frames (ep 1): at the handover the real cup's bottom sits deep between the right
    fingers, the sim cup passes above them: the cup sits differently in the left pinch. OPEN: track the real cup in the
    frames during the carry (as fit_rod_track.py does for the rod) to see how it hangs in the real pinch, then match the
    pinch contact (collider wall band, torsional patch) to it.
  - Block v3 (30 N m, foam 10000 N/m, all 15 episodes): picked 13/14 real grasps (ep 11: the fitted block pose puts it
    under the descending fingers), gripper stop +0.005 off real (rigid: -0.117), arm 0.9 mrad, hand 1.3 mm median.
  - Rod v5 (aligned_v5: v2 + gripper delay 30 ms, 1.35 rad/s, no clamp, 30 N m, objects placed twice): picked 25/26 (ep
    0 now picked; ep 19 the borderline grasp), gripper stop +0.006 off real, arm 2.1 mrad at +0 ms. Cup v6 (friction
    2.0) final 8/19 placed, 16/19 lifted (v3 7/19, 15/19): within noise, not adopted.
  - Final settings per task (params/): rod aligned_v5.json, block block_v3.json, cup cup_v3_measured.json.
- 2026-11-14 night, continued alignment:
  - Block v4 (block_v3 + poses from poses_from_grasp.py): picked 14/14 real grasps (ep 11 fixed: its image fit was
    23 mm off), gripper stop +0.010 off real, hand 1.3 mm median / 6.0 mm max. Block final: params/block_v4_grasppose.json.
  - Lighting: every camera in every task was ~25 % brighter in sim (real/sim mean RGB 0.78-0.87). Lights x0.7 (SimParams
    .light_scale, --light_scale, in --real_sim): pose-pass |diff| head 52 -> 47, left wrist 43 -> 38, right wrist 39 -> 25
    (rod eps 0/4/8/12; x0.6 no better). What is left: the lab behind the board (head) and the real wrist cameras' bluer
    white balance. Rod material at x0.7 (fit_rod_look.py, never run before): diffuse (0, 0.0019, 0.066), roughness 0.94,
    rod pixel |diff| 35 -> 23. Rod final: params/aligned_v6.json (aligned_v5 + lights + rod look).
  - Cup in-hand pose (fit_cup_track.py, eps 0/1/5/10/13/17): the real cup sits in the left pinch about like the sim cup
    (rim centre ~44 mm from the fingertips, sim 41; tilt within ~10 deg), but where the tilt differs by 15-20 deg the cup
    bottom swings 3-6 cm and the right hand closes beside it (6 cm off the cup axis) instead of around it.
  - Cup variants (placed / lifted of 19): v3 7/15, friction 2.0 8/16, angular damping 2 7/18, torsional patch 25 mm 8/15.
    Per episode: 5 always placed (0, 6, 7, 14, 16), 7 never (1, 2, 8, 10, 11, 12, 17), 7 depend on the variant: the
    handover is close to chaotic. 4 of the 7 "never" episodes have image-fitted cups 1.5-3 cm off the real pinch ->
    v9 (pinch-corrected poses) and v10 (+ damping).
  - Cup v9 (v3 + poses_from_grasp.py): placed 10/19 (lifted 15), the best; + angular damping (v10) 8/19. Never lifted:
    7, 10, 11, 12 (pads at the very top of the rim: mm-level). Cup final: params/cup_v11_final.json (= v9 + lights 0.7).
  - Final camera pass, all episodes, pose-pass |real - sim| head / L wrist / R wrist (before -> after lights + rod look):
    rod 52/43/39 -> 47/38/28, block 47/41/35 -> 44/28/21, cup 46/36/36 -> 41/32/25.
  - Smoke test, cup collector (program v6, 16 envs, seed 1): --real_setup 26 ok / 6 failed, --real_sim 22 / 10 (9 x
    NOT_ON_TRAY). The CaP program was tuned on the old sim (no command delay, 12 mm cup wall): with the real delays its
    placement lands off the basket more often. Collecting cup demos with --real_sim needs the program re-tuned first.
  - FINAL per task (params/): rod aligned_v6.json (25/26), block block_v5_final.json (14/14), cup cup_v11_final.json (10/19).
- 2026-11-15, cup:
  - Soft contact on the cup (SimParams.compliance, applied to the cup's USD material after the build; verified: the right
    hand's stop moves): 3000 N/m makes the right hand stop where the real one does (-0.011 off, rigid -0.047) and keeps
    10/19 placed (16 lifted); 15000 N/m 9/19. Baked into the asset (build_usd.py cup_handover_real 1.0 0.003 soft=3000
    -> cup_handover_real_x1.00_w3mm_soft3000.usda, now cli.REAL_CUP_USD for --thin_cup): same outcome as the runtime
    setting in 19/19 episodes. Cup final: params/cup_v13_final.json (10/19 placed, 16/19 lifted).
  - Sensitivity: the same replay with every cup moved 1 mm changes the outcome of 4/19 episodes (3 placed <-> not placed)
    and gives 9/19. The real cup episodes were teleoperated with the operator closing the loop by eye; replayed open loop,
    a millimetre decides several handovers, so an open-loop replay cannot be expected to reproduce all 19 real outcomes.
    The measurable parts match: arm 1.7 mrad, hands 0.8 / 1.1 mm median, left / right gripper stops -0.035 / -0.011, the
    cup's in-hand pose within ~3 mm / ~10 deg of the real one (fit_cup_track.py).
- 2026-11-16, look alignment (`look/README.md`): each camera's picture fitted to the real frames (real ceiling lamps
  from the table's reflections, real lens + re-fitted mounts for all three cameras, real-size table, lab background
  and far board from the real head frames, per-camera colour response and automatic exposure, object colours, closed
  basket weave). Mean |real - sim| over 36 views: head 47.6 -> 18.6, left wrist 39.6 -> 14.9, right wrist 36.5 -> 9.8.
  `--real_sim` now switches it on (`--real_look`, replacing `--light_scale 0.7`); `SimParams.real_look` for the
  replays and fits. Object poses re-fitted with the new cameras (`probes/chain_fit_look_v1.sh`: rod overlap 0.79 ->
  0.84, cup at the measured size 0.78, block 5.0 cm). Regression with the look and those poses (`params/look_v1_*.json`,
  runs `*_runs/look_v1`): rod 25/26, block 13/14, cup 10/19 placed and 17/19 lifted, all from the pixel-fitted start
  positions. Nothing committed.
