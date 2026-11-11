# Cup-to-basket task (real: `omkarpatil/pick-cup-and-place-on-basket`) in the simulator — development history

> Development notes and change log, kept as written. File paths are those of the time; `real2sim/MOVED.md` maps old paths to current ones, and removed scripts are at git tag `pre-cleanup-2026-11-11` (`git show pre-cleanup-2026-11-11:<path>`).

## 1. What the real demos actually do

19 episodes, 22.7–37.6 s each (median ~28 s), ROBOTIS mcap layout (not LeRobot), FFW-SG2 rev1, 4 cameras
(head 672×376, wrists 424×240 portrait), `/joint_states` at 100 Hz. Three episodes' joint states + videos are copied to
`data_local/real_demos/pick-cup-and-place-on-basket/{0,7,12}` (`joint_states.npz` via `real2sim/tasks/rod_pick/real_demos/extract_joint_states.py`).

**It is a bimanual handover, not a single-arm pick-and-place.** Joint-state timeline of episode 0 (ep 7 and 12 are the
same pattern, just slower):

| t (s) | left arm | right arm |
|---|---|---|
| 0–2 | reaches the cup (1.0 rad/s summed joint speed) | still |
| 2–4 | **gripper_l closes 0.135 → 1.135** (fully closed: it pinches the cup's rim from above, fingers pointing down) | still |
| 4–6 | lifts the cup and brings it toward the centre | moves to meet it; **gripper_r opens 0.245 → 0.00** |
| 8 | holds the cup at the meeting point | **gripper_r closes to 0.53** (≈ 63 mm pad gap = the cup body) |
| 9 | **gripper_l opens** (1.135 → 0.06) and retreats | holds |
| 10–15 | idle near its start | carries the cup right and down, sets it **on top of the inverted tray** |
| 16 | | **gripper_r opens** (0.53 → 0.13) |
| 17–23 | | retreats to its start pose |

Frames: `analysis/real_ep0_3_to_13s.png` (head cam, 3→13 s), `analysis/real_ep0_left_wrist.png`,
`analysis/real_ep0_right_wrist.png` (the cup between the right fingers), `analysis/real_ep0_placed.png`.

Why a handover: the tray sits at y ≈ −0.4…−0.6 (robot's right), which the left arm cannot reach (right-reach probe in
`can_tray/README.md`: the left hand stops near y −0.10…−0.12 with joint3 locked).

## 2. Objects and layout

| | Real | We have |
|---|---|---|
| Cup | the blue plastic tumbler: 3.5 in rim, 2.5 in bottom, 5.5 in tall | `data_local/can_tray_assets/cup.usda` (`can_tray/assets/geometry.py` CUP, built from the user's photo + measurements 2026-10-29; collision = taper + straight grip band) |
| "Basket" | the square woven bamboo tray (~28 cm, 5 cm rim) **turned upside down**; the cup is set on its upturned bottom | `data_local/can_tray_assets/tray.usda` (TRAY 0.280 top / 0.245 base, height 0.050, rounded corners). Inverted = rotate 180° about x, z = table + 0.05. `source/cyclo_lab/data/object/plastic_basket*.usd` is a different (ROBOTIS pick_place) basket and is not what the video shows |
| Table, board, lights | same lab table, white foam board at the far edge | `--board --table_in 29.25`, SG2 + CAD gripper + wrist calibration as in region10k |

Positions from the first head frame of every episode (`analysis/real_positions.json`; colour segmentation → the
`head_cam_region` homography, which is the *sim* camera at block-centre height, so ±3 cm):

| | x (m) | y (m) |
|---|---|---|
| cup base | 0.49–0.67, median **0.60** | 0.09–0.35, median **0.22** |
| tray centre | 0.36–0.57, median **0.46** | −0.60…−0.39, median **−0.47** |

Episodes 13–18 have the cup at the same spot (0.60, 0.22) and the tray at (0.46, −0.47): the second half of the set is
one fixed layout. `analysis/real_first_frames_19eps.png` shows all 19 starts.

The cup at x 0.60 is beyond the block region's far band (x ≤ 0.50 at top-down). It works for the cup because the hand
grasps 14 cm above the table (the rim) and the arm is far less extended there; to be verified in sim (plan step 2).

## 3. Plan

Folder `real2sim/tasks/cup_basket/`; reuse `can_tray/` assets and scene, `cap/` skills and scheduler. Steps, each
reviewable on its own:

1. **Scene** (`scene_cup_basket.py`, subclass of `can_tray/scene_can_tray.ObjectTrayScene`): cup at the real cup
   distribution (centre (0.60, 0.22), ±0.06 x, ±0.10 y, random yaw), tray inverted at (0.46, −0.47) ± 0.05, ±10° yaw,
   both arms at the yaml start (the real starts are off the yaml by 0.1–0.4 rad on the wrist joints; dr2 start-pose
   randomisation covers a little of that; decide later whether to use the real median start as for the right arm in
   the cylinder task). Success: cup bottom within the tray's upturned base (0.245 square − cup bottom radius, in the
   tray frame), bottom height = tray top ± 1.5 cm, tilt < 15°, both grippers open, cup at rest.
   Deliverable: preview strip from the three cameras, nominal layout + 8 random layouts.
2. **Reach checks** (reuse `can_tray/analysis/probe_right_reach.py` pattern): (a) left top-down rim pinch at the cup
   positions; (b) right hand reaching a meeting point and the tray top. Replay real episodes 0/7/12 in sim with
   `real2sim/tasks/rod_pick/real_demos/replay_episode.py` to read the real handover pose (both TCPs at t ≈ 8–9 s) and the real
   place pose, instead of guessing them. Deliverable: the three poses + a reachability table.
3. **Bimanual cap** (`cap/` extension, kept backward compatible): `api.left` / `api.right` sub-APIs over two `ArmIK`s,
   a `parallel(skill_left, skill_right)` skill that steps both per tick, per-arm tags recorded (two phase arrays), and
   `api.object("cup")` in place of `cube()`. New skills: `pinch_rim(cup)` (top-down grasp pose at the rim, close fully),
   `grasp_body(cup, height)` (horizontal side grasp, close to the body), `place_on(pose)`, `is_held(arm)`.
   The recorder already stores 16 actions / 22 states for both arms, so nothing changes downstream.
4. **Program** `programs/cup_handover_v0.py`: left reach → pinch rim → lift to the meeting point; right move to the
   mirror side of the meeting point → grasp body → `is_held(right)`; left open + retreat; right carry to tray top →
   lower → open → retreat; return. Then the retry variants (regrasp on a failed pinch, re-grasp on a failed handover)
   and the pushes/induced-miss knobs as for the block. Deliverable: yield on 64 random layouts, status histogram,
   preview video.
5. **Collection**: 1000 episodes with the region10k DR/dr2 recipe through `cap/run_parts.sh` (PROGRAM/EXTRA env), then
   LeRobot conversion. Task text: "pick up the blue cup with the left hand, hand it to the right hand and place it on
   the basket".
6. **Training/eval**: 3-cam DP as for the block; co-training needs the 19 real episodes in LeRobot form (the mcap →
   LeRobot path has not been built; the reverse direction `export_robotis_mcap.py` exists). Sim eval = success on
   random layouts + the fixed layout of episodes 13–18.

Open questions for the user:
- Single-arm variant too? A left-only pick-and-place is impossible at the real tray position; a right-only one would
  need the cup on the right. I'd collect the handover only, as in the real data.
- Start pose: yaml (as the block sets) or the real median (as the right arm in the cylinder task)?
- Is the inverted tray in the video the same 11 in tray we modelled, or a different basket? It looks identical
  (weave, rounded corners, ~28 cm); if you have the object, confirm.

## Change log
- 2026-11-02: analysis of the 19 real episodes (handover found from the joint states), object/layout measurements,
  plan steps 1–6. No sim code yet.
- 2026-11-02 08:17 UTC: step 1 done: `cup_basket_config.py`, `scene_cup_basket.py` (ObjectTrayScene subclass, tray flipped 180 deg
  about x at table + 0.05, table_raise honoured), `preview_scene.py`. 8 random layouts (GPU 4): tray rests on its rim at
  0.051 m, tilt 0; cup upright at the sampled spots; `analysis/preview_layouts.png` (head | left wrist | right wrist).
- 2026-11-02 08:50 UTC: step 2 (real key poses, `analysis/real_key_poses.py`, sim robot posed at the recorded joints, eps 0/7/12;
  env frame, table top at z 0.743): left pinch TCP ~(0.54, 0.20, +0.20 above table), approach tilted ~23 deg; handover: left
  TCP ~(0.51, 0.08, +0.35), approach (0.07, -0.86, -0.51) (cup hangs tilted ~55 deg), right TCP (0.525, -0.045, +0.27),
  approach (0.20, 0.76, -0.62), grips the body (0.53); release: right TCP (0.47, -0.33, +0.16), approach (1, 0, 0) (cup upright).
  Note: teleporting the arms to the handover joints makes PhysX report arm_l_joint7 at -2.6 instead of -0.72 (joint6 ~ 0,
  joints 5/7 collinear); the left pose was taken from the identical joints at the release instant instead.
  `analysis/real_key_poses.json`, head/wrist renders per event, `wrist_real_vs_sim_ep0.png`.
- 2026-11-02 09:20 UTC: step 3: hollow cup collider (`can_tray/assets/geometry.py cup_hollow_collision_parts`, floor +
  24 wall slabs 8 mm thick, `build_usd.py cup_hollow` -> `data_local/can_tray_assets/cup_hollow.usda`, `cup_cfg(hollow=True)`,
  default in `CupBasketScene`) so the left hand can pinch the rim across the wall; cap extended to two arms
  (`cap/skills.py`: `pinch_rim_pose`, `side_grasp_pose`, `place_pose`, `pose_from_axes`, `tray()`, `BiAPI.both()`;
  `cap/scheduler.py`: arms dict, object + tray in the snapshot); `programs/cup_handover_v0.py` (left pinch -> lift to the
  real handover pose -> right side grasp -> left releases -> right rights the cup, lowers onto the tray, opens -> home);
  `collect_cup_basket.py` + `run_cup.sh` (both arms recorded: tcp_pose/_r, tcp_target/_r, phase/_r; success = upright on the
  tray base, both grippers open, at rest). User (09:05 UTC): once it works, collect 1000 episodes with the region10k recipe.
- 2026-11-02 19:00 UTC: user: the basket is **3.25 in (8.26 cm) tall**, not 5 cm. New asset `data_local/can_tray_assets/basket.usda`
  (`geometry.BASKET` = TRAY with height 0.0826, `build_usd.py basket`; can-tray's tray.usda unchanged), `TRAY_HEIGHT` 0.0826, the
  scene loads basket.usda, the program reads the basket top from its pose (was table + 0.050 hard-coded).
- 2026-11-02 19:05 UTC: failure analysis of cup_pinch16c (per-phase cup motion from obs.npz): the left fingers open to ~95 mm and
  close onto the 12 mm collider wall; the first pad to touch shoves the 35 g cup 5-36 mm (it tips at ~0.08 N at the rim), so the
  pinch misses or is weak; at the handover the right pads arrive centred but their close knocks the cup out of the weak pinch
  (left finger 1.05 -> 1.10). Also: a good rim pinch reads ~1.10 on the finger joint, so held() (q < 1.09) cannot tell a pinch
  from an empty close.
- 2026-11-02 19:05 UTC: `programs/probe_pinch.py` (pinch -> lift -> carry -> hold, 8 variants, 48 eps, random layouts):
  no pre-close 0/10 carried; pre-close 0.80 (~35 mm gap, new `cap/skills.py set_gripper`) + close 1.14: 12/14; pre-close +
  close 1.40 (any depth 0.02-0.03, carry 3-4.5 s): 24/24. 48 envs per process crashes the renderer (descriptor sets); use <= 24.
- 2026-11-02 19:08 UTC: `programs/cup_handover_v1.py`: pre-close 0.72-0.85, depth 0.016-0.028, grasp checks = cup lifted and rim
  within 6 cm of the left TCP; collector `--grip_exec_l 1.40` executes the left full close at 1.40 but records 1.14 (real
  robot range). Test cup_v1_test_4/5 (48 eps, random layouts) running.
- 2026-11-02 19:40 UTC: cup_v1_test (48 eps): pinch fixed (46/48) but right close "failed" 37/48. cup_v1b (32 solver iters on
  the cup + straight band at 0.06-0.09 + right approach perpendicular to the cup axis): left got WORSE (30/48 lost) -> solver
  iterations reverted; band moved to 0.025-0.050 and the right grasp to BODY_H 0.031-0.041 (near the bottom, as the real hand).
- 2026-11-02 20:15 UTC: `programs/probe_handover.py` (8 right-grasp variants, 48 eps): the right hand HELD the cup in 38/39
  handovers; its finger_q reads 0.77-0.79 on a held cup at close 0.79, so held() reported failure. Right close -> 0.60
  (fingers stop at 0.49-0.55 = the real 0.53; 7/7 held); the handover check = cup lifted and with the right TCP after the left lets go.
- 2026-11-02 20:40 UTC: cup_v1d (48 eps, random layouts, 3.25 in basket): **12/48 full successes** (video
  analysis/videos/success_v1_basket325_ep2.mp4); 20 NOT_ON_TRAY: cups upright at basket height but 9-15 cm off centre ->
  the hand->cup transform was taken at the grasp, before the cup settles/swings in the right pads. Now measured after the left
  releases and re-measured twice above the basket (closed-loop correction). Test cup_v1e (same seeds) running.
- 2026-11-02 21:00 UTC: user: "the procedure is totally bad, do it all in one go" -> `programs/cup_handover_v2.py` written from
  scratch (6 phases from the real demos; checks = the cup moves with the hand; left pinch + 1 retry; right close 0.60 near the
  bottom; closed-loop placement): cup_v2_test 19/48. User: do NOT run the 1000-episode collection.
- 2026-11-02 22:00 UTC: placement failures traced (cup vs basket per tick): (1) REACH: the smallest-rotation righting left the
  right hand beside the cup pointing +y, wrist out over the basket: moves ended 8-15 cm short (NOT_CONVERGED), the cup was
  released ~12 cm above the basket -> place with the hand BEHIND the cup pointing forward (the real release, approach (1,0,0)):
  the cup is spun about its own axis (`place_quat`), place point offset toward the robot like the real releases, closed-loop
  lowering, PLACE_UNREACHABLE instead of dropping. After this the cup is set down upright (tilt 0) every time. (2) RETREAT: the
  open hand lifted straight up and (3) HOME: R_HOME was at table + 0.22 m = the rim height of a cup on the 3.25 in basket, so the
  hand came back down onto the placed cup and knocked it over/off -> slide back out along the hand axis, lift, then return to
  each arm's START pose (as the real demos).
- 2026-11-02 22:40 UTC: user: "write it directly using a motion planner, let the CaP code be there too" -> `cup_planner.py`
  (CupHandoverPlanner: explicit 23-phase table, goals computed on phase entry from the measured state, eased paths +
  convergence wait, branching checks; same geometry helpers as cap/skills) and `collect_cup_basket.py --planner`. Tests
  cup_mp_a (planner) and cup_v2d (CaP), same seed 804, both with the home fix.

### 2026-11-03 00:30 UTC: right fingers went THROUGH the cup at the handover (user, success_current_program_ep11.mp4)
- Probe `analysis/penetration.py` (collector `--pen_check`): every tick, the deepest point of the right gripper's CAD visual
  meshes and of its collision shapes inside the cup's outer taper. Visual depth = collision depth - 0.3 mm, so the CAD
  visual matches its collider; the fingers' COLLIDERS sank into the cup's.
- Cause: right close command 0.60, fingers stop on the cup at 0.52, the gripper drive (stiffness 100, effort 30) keeps
  squeezing a rigid 35 g cup -> 4-8 mm penetration. CaP v2, 8 eps each (seed 804): close 0.60 -> 3.7-7.8 mm,
  0.50 -> 1.4-2.4 mm, 0.45 -> <= 0.5 mm; success 7/8 in all three (the one failure is the same left-side episode).
- Fix: GRIP_CLOSE['r'] = 0.45 (collector, cup_planner.GRIP_CLOSE_R). The cup geometry/collider were not changed (the
  collider sits on/just outside the visual). Real right hand reads 0.53 because the real cup flexes; sim now reads ~0.45.
  `--grip_close_r` overrides it.
- Note: the CAD outer bars (gripper_*_outer_bar_*) have NO collider (visual only); they did not touch the cup here.
- 5 CaP demos: data_local/sim_demos/cup_cap_demo5 (episodes 0,1,2,5,6; 3 failures in cup_cap_demo5_failed: GRASP_LOST 2,
  NOT_ON_TRAY 1), max penetration <= 0.5 mm. Videos analysis/videos/cap_fixedgrip_demo5_ep0000.mp4, _ep0005.mp4.

### 2026-11-04 06:30 UTC: the user's three issues from a REAL rollout (video: Drive 1ONnwWXqxq2j8rdlrtrZxcc9T1M1WLlNf; the cup dropped right after the handover)
1. Premature left close: v3 pre-shapes to 0.74-0.84 at the pre-grasp (8 cm above the rim) and the DP copies it (demos pre-close at
   tick ~46 / close ~81; the cap1k policy at 41 / 68). The real operators close from fully open (0.135 -> 1.135 in ~2 s).
2. Handover: the sim copies the real geometry (left TCP 0.50, 0.09, +0.33; cup hanging ~55 deg; right grips the bottom 3-4 cm at
   y ~ -0.04), so the right arm reaches across the centre line and holds the narrow end of the cone: 26/100 sim rollouts drop the cup
   after the handover, the real rollout too.
3. Right grip too weak on the real (flexible) cup: the data records 0.50 (0.60 pushed the fingers 4-8 mm into the rigid sim cup);
   the real demos command 0.52-0.69. User: record **0.70**, the real robot's maximum.
Changes: `programs/cup_handover_v4.py` (fully open descent; two-stage close at the rim: 0.157 -> 0.80 in 0.3 s, then 0.80 -> 1.14 in
1.0 s, both pad-advance compensated; the grasp pose 18.5 mm deeper at full open so the pad tips end where v3's did; HAND_L
(0.50, 0.01, +0.36), R_PRE z 0.32); `collect_cup_basket.py --grip_rec_r 0.70` (right ramp recorded rescaled from [0.157, 0.50] to
[0.157, 0.70], executed unchanged; index.json carries grip_exec_l / grip_rec_r); `eval/rollout_cup.py --grip_rec_r 0.70 --grip_exec_r 0.50`
(inverse map). Test: cup_v4_test10 (10 envs, seed 807, GPU 4, 06:40 UTC).
- 2026-11-04 06:50 UTC: cup_v4_test10 (10 envs, seed 807): **6/10** placed, 542-604 ticks. Verified in obs.npz: the first left close
  command comes with the TCP within 5 mm of rim height in all 10 (v3: 8 cm above); right close recorded 0.700 (fingers stop at 0.49);
  the moved handover point reached every time (no NOT_CONVERGED on either arm there). Failures: CUP_TIPPED (ep 6: stage 2 pushed the
  cup 9 mm then it tipped) and GRASP_LOST (ep 8: slipped during the carry) = the two deepest PINCH_DEPTH draws (0.024, 0.025);
  NOT_ON_TRAY x2 (eps 3, 9): place point pulled to x 0.38 by the unreachable rule, back-off fell 5-11 cm short (NOT_CONVERGED
  retreat 50-92 mm), the lift with the 95 mm open pads around the cup caught the 89 mm rim and tipped it (cup lifted 10-11 mm first).
  Time budget (ep 0): left reach 45 + approach 22 + close 42 + lift 12; carry 45; right approach 44 + close 25; left release 11 +
  retreat; right lift 12 + carry 51 + lower 22 + open 10 + retreat 45 + 27; home 63 ticks. Videos analysis/videos/v4_test10/.
- 2026-11-04 06:54 UTC: `programs/cup_handover_v5.py` = v4 faster + fixed (docstring lists every change): v3 pinch pose with a fully
  open descent and an uncompensated 0.3 s first stage, PINCH_DEPTH 0.015-0.022, shorter moves everywhere (target ~400 ticks),
  PLACE_DX -0.02..0.005, unreachable rule pulls +y, closed-loop retreat (RETREAT_CLEAR 0.085 m before the lift). Test cup_v5_test24
  (24 envs, seed 807 = the v3 reference 19/24, GPU 4).
- 2026-11-04 07:05 UTC: cup_v5_test24: **17/24**, median 445 ticks (v4 ~545, v3 ~530). Pinch-phase failures 5/24 (GRASP_LOST x3 during
  the carry, CUP_TIPPED, PINCH_FAILED): the 1.0 s firm-close ramp dragged the cup 3-57 mm across the table (one pad leads; the
  tilted hand's advancing pads pull it toward -y) and the faster, longer carry swung it out of the pinch (ep 13 left-wrist frames).
  NOT_ON_TRAY x2: back-off 57-58 mm, clearance 85-86 mm (just at RETREAT_CLEAR), then the 1.3 s lift bowed 5-7 cm in -y and a pad
  lifted the rim 11 mm (ep 10 right-wrist frames) = v3's "bowed path" knock-over, brought back by the shorter lift.
  -> `programs/cup_handover_v6.py`: close ramp 0.5 s, carry 2.8 s after a 0.2 s settle, RETREAT_CLEAR 0.11 with a diagonal
  (-x, +y) second back-off, 0.3 s pause + 1.6 s lift. Test cup_v6_test24 (seed 807, GPU 4, 07:07 UTC).
- 2026-11-04 07:18 UTC: cup_v6_test24: **20/24**, median 456 ticks (OK episodes 459 = 30.6 s). Left: GRASP_LOST x3 (eps 11, 13, 19: the
  hanging cup rolls out of the rim pinch 3-17 ticks into the carry; eps 13/19 also failed in v5 = the same far-left layouts, cup y
  0.23-0.27), NOT_ON_TRAY x1 (ep 20: clearance 79 mm, both back-offs NOT_CONVERGED). Videos analysis/videos/v6_test24/ (24 x 3-cam +
  montage). -> `programs/cup_handover_v7.py`: carry in two legs (8 cm in 1.0 s, rest in 2.0 s) + collector --grip_exec_l 1.6.
  Test cup_v7_test24 (seed 807, GPU 4, 07:20 UTC).
- 2026-11-04 07:32 UTC: cup_v7_test24 (two-leg carry + --grip_exec_l 1.6): **18/24**, median 488 ticks: GRASP_LOST still 3 (other
  layouts: eps 3, 10, 19), NOT_ON_TRAY 2, MOVING 1 -> no gain, slower. **v7 NOT adopted; v6 (20/24, 459 ticks, --grip_exec_l 1.4)
  is the current program.** Summary of the day (same 24 layouts, seed 807): v3 19/24 @ ~530 ticks (pre-close in the air, right 0.50
  recorded) -> v4 6/10 -> v5 17/24 @ 445 -> v6 20/24 @ 459 -> v7 18/24 @ 488. Residual: the fully open rim pinch loses the hanging
  cup in ~12 % of carries (it rolls out sideways in the first second), 1/24 knock-over at the place when neither back-off converges.
- 2026-11-04 07:55 UTC: user: "for the left hand, make it grasp the closer edge of the rim" = the edge nearest the left arm (+y; the
  real demos and v3-v7 pinch the front edge, -x). `programs/cup_handover_v8.py` (PINCH_SIDE_DEG 90, PINCH_AZ 0 +-8): cup_v8_test24
  **12/24**: GRASP_LOST 8, CUP_TIPPED 2, TILTED 1, NOT_ON_TRAY 1. Every loss happened mid-carry at hand tilts of 29-41 deg while
  the hand rotated from ~12 to 59 deg toward -y: with the +y pinch that rotation is no longer the free hinge, so the cup's weight
  torque loads the pad friction. -> `programs/cup_handover_v9.py`: HAND_L_APPROACH (0, -0.26, -0.97), the cup hangs ~15 deg, the
  right hand approaches nearly horizontally from -y. Test cup_v9_test24 (seed 807, GPU 4).
- 2026-11-04 08:05 UTC: cup_v9_test24 (left-edge pinch, cup hung ~15 deg): **16/24**, median 508 ticks: GRASP_LOST 4, CUP_TIPPED 2
  (eps 8 and 22, the same layouts as v8: the left-edge approach tips the cup), NOT_ON_TRAY 2; the left carry never converged
  (33-42 mm short in all 24: the near-vertical hand at (0.50, 0.01, +0.36) is at the left arm's reach limit). Same 24 layouts:
  v6 (front-edge pinch) 20/24 @ 459 > v9 16/24 @ 508 > v8 12/24. **v6 stays the current program**; v8/v9 kept for reference.
  Videos analysis/videos/v8_test24/, v9_test24/ (montage + eps 0/5/11).
- 2026-11-04 08:15 UTC: **v6 2k collection launched** (user): `collect2k_v6/` (run_parts.sh PROGRAM=v6 + --grip_rec_r 0.70, seeds
  60001+ = the same layouts as cup2k_v3; queue data_local/sim_demos/cup2k_v6_queue "1 100"; 7 workers GPU 0 x2, 1 x2, 3, 4, 5 beside
  the two block-pick trainings; watch_topup.sh tops up to 2000 successes at 20/part). Rolling conversion convert_rolling.sh (6 parallel)
  -> data_local/lerobot/cup2k_v6_parts; pipeline.sh waits for ALL_DONE, merges -> pick-cup-basket-v6-2k-3cam (+ -plus-real-3cam),
  rsyncs to lab225 and trains dp-cupbasket-v6-2k AND dp-cupbasket-v6-2k-cotrain-real075 there, uploads all ckpts (patched uploader).
  Logs: data_local/sim_demos/cup2k_v6_{queue,watch,convert}.log, checkpoints_train/cup2k_v6_pipeline.log. Disk: scratch4 was at 13 GB
  free -> raw mp4s of cup2k_v3 / cap2k_v0 / 2k_withoutpush pruned to every 10th episode (npz/meta kept) -> 100 GB.
- 2026-11-04 08:18 UTC: user: "upload the datasets to huggingface from this server and clear space" -> real2sim/infra/hf/
  (upload_datasets.py: public padiredd/<set>, card, hash verification of every file, --delete; upload_and_clear.sh: 17 merged sets,
  then the 2k_withoutpush pair after their trainings end, then the parts dirs). cup cap2k / cap1k / cap1k-plus-real already on the Hub
  and deleted locally at 08:19 UTC. Log checkpoints_train/hf_datasets_upload.log.
- 2026-11-04 11:30 UTC status fixes: Sol job 460004 (dp-cupbasket-v6early-675) crashed at step 0 because the Sol venv has no
  torchcodec -> sol/dp-cupbasket-v6early-675.json video_backend=pyav, resubmitted as job 461291 (watcher restarted WATCH_ONLY).
  The 2k_withoutpush block-pick evals launched at 09:42 never ran (run_evals.sh not executable) -> chmod +x, relaunched 11:30.
  Raw mp4s of the 94 converted cup2k_v6 parts pruned to every 10th episode (59 -> 98 GB free) for the A40 merges + trainings.
- 2026-11-04 14:00-14:20 UTC, right-gripper STATE patch (user: "yeah the 0.7 is good"): the v6 sets record the right close as
  0.70 (action) while observation.state[15] kept the executed 0.48-0.50 reading; real demos' reading tracks the command
  (0.52-0.60). collect2k_v6/patch_state_grip.py remaps state[15] of the sim episodes with the action's linear map
  (0.157-0.50 -> 0.157-0.70, stats + per-episode stats recomputed, videos hard-linked) -> *-rstate070 sets; eval/rollout_cup.py
  gained --state_rec_r 1 (forward map of the observed joint). Runs: dp-cupbasket-v6-2k-cotrain-real075-rstate070 (A40 GPU 1,
  watch_local.sh), dp-cupbasket-v6-2k-rstate070 (lab225 after dp-cupbasket-v6-2k, lab225_rstate070.sh),
  dp-cupbasket-v6early-675-rstate070 (Sol job 463538, sol/launch_sol_rstate070.sh). The unpatched runs continue for comparison.
  INCIDENT: the first lab225_rstate070.sh copy kept the original variables (sed miss) and at 14:12 re-launched
  dp-cupbasket-v6-2k on lab225 + rm -rf'd its checkpoints (10k-40k lost); duplicate killed 14:17, original run continues
  (50k-100k will be saved/uploaded). Script fixed + pgrep guard added before the rm -rf.
- 2026-11-04 14:35 UTC: user does not need the rstate070 variants ("i do not need rstate70 then, if this has constant value
  of 0.70") -> all three cancelled (A40 GPU 1 killed, Sol 463538 scancelled, lab225 queue script killed), the *-rstate070
  datasets deleted locally / on lab225 / on Sol. patch_state_grip.py and rollout_cup.py --state_rec_r stay (unused).
- 2026-11-04 14:45 UTC: user: "train the fixed one on lab225 after this one is complete" -> pick-cup-basket-v6-2k-3cam-rstate070
  rebuilt, lab225_rstate070.sh (fixed, pgrep guard) queued: launches dp-cupbasket-v6-2k-rstate070 on lab225 once
  dp-cupbasket-v6-2k has uploaded (log checkpoints_train/cup_v6_2k_rstate070_lab225.log). Only this one; cotrain/675 variants stay cancelled.

### 2026-11-04 18:35 UTC: all v6 2k trainings done and on HF
- dp-cupbasket-v6-2k-cotrain-real075 (A40 GPU 0) finished 17:31 UTC, auto-uploaded 17:37 UTC (10 checkpoints).
- dp-cupbasket-v6-2k-rstate070 (lab225, hand-launched 15:48 UTC) finished 18:28 UTC; uploaded by hand from lab225 18:32 UTC
  (10 checkpoints, 72 files). Eval it with `--state_rec_r 1 --grip_rec_r 0.70`. Checkpoints still on lab225 (13 GB).
- Block-pick evals of 2k_withoutpush DPs (100 layouts): CaP-only 7/8/14/12, cotrain-0.75 28/12/18/10
  (ddim10 clean / ddim10 dr / ddpm clean / ddpm dr). Real robot: CaP 21/25.
