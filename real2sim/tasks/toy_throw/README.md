# Toy throw (dynamic task, plan stage)

Goal (user, 2026-11-19): throw a toy into a basket with one arm. A farther basket needs a harder throw. This folder holds a
scripted sim demo of what that would look like. There is no policy, collector or task code yet.

## Files

| File | What |
|---|---|
| `collect_throw.py` | scripted throw demo: pick up the panda plush by the head, aim, wind up, underhand throw; swing-speed sweep, per-basket calibration, video |
| `throw_safety.py` | safety gate: a throw is executed only if its plan passes, and kept only if the measured motion passes (see below) |
| `collect_throw_yb.py` | the same collector for the yellow foam block thrown into the blue slanted bowl (made by `sol62/eval_yb/make_collect_throw_yb51.py`) |
| `sol62/` | one-arm demo collection on ASU Sol (Isaac Sim 6.2) and the lab server, object builder, LeRobot converter, sim-eval protocol (its README) |
| `train/`, `eval/`, `handover_check/`, `yellow_more/`, `bowl_look/`, `varied/` | trainings, evals and experiments (each with a README) |

Assets: private copies in `data_local/toy_throw_assets/` (the plush from `softtoy_assets/`, the basket from
`can_tray_assets/`, each with its textures). Other sessions rebuild the shared files, and a texture rewritten under a
running sim crashed it.

## Safety gate (throw_safety.py)

Limits come from the real robot.
- Position: the URDF recorded with a real episode (`data_local/real_gripper_ref/armx2/0/robot.urdf`), intersected with
  the sim limits.
- Speed: 4.8 rad/s for every arm joint.
- Torque: the actuator effort limits in `FFW_SG2.py`: 61.4 N m (joints 1-2), 31.7 N m (joints 3-6), 5.1 N m (joint 7).
  The URDF's effort values are placeholders.

| Check | When | Rule |
|---|---|---|
| plan positions | before the throw | every 15 Hz command at least 0.05 rad inside the limits |
| plan speed | before the throw | every step between 15 Hz commands below 0.8 x 4.8 = 3.84 rad/s |
| measured positions | every physics step | at least 0.02 rad inside the limits |
| measured speed | every physics step | below 0.9 x 4.8 = 4.32 rad/s |
| torque | every physics step | inverse dynamics M(q) qdd + Coriolis + gravity on every arm link + the toy's load below 70 % of the effort limit (the sim robot has gravity off, so its PD torques cannot be used) |
| table | every physics step | every left arm / gripper body origin at least 4 cm above the table |
| torso | every physics step | forearm / wrist / gripper bodies at y >= 0.08 m wherever x <= 0.20 m |
| other arm | every physics step | at least 15 cm from the right arm's forearm / wrist / gripper |
| held toy | from the wind-up on | centre of mass at least 5 cm above the table |

A throw whose plan fails is not executed: the arm keeps holding the toy at the release pose. The calibration uses only
throws that passed every check. Each env gets a `[SAFETY]` line in the log and a `safety` entry in `results.json`.

Run (repo root): `real2sim/run.sh --gpu 4 --name toy_throw real2sim/tasks/toy_throw/collect_throw.py`
Outputs: `data_local/outputs/real2sim/tasks/toy_throw/` (`toy_throw_demo.mp4`, `results.json`).

## What the demo keeps of the real robot

- Arm joints capped at the URDF's 4.8 rad/s. The sim's robot cfg allows 15 rad/s, which would let the planner throw
  faster than the real arm can.
- Gripper at the real top speed of 1.35 rad/s; physics at 120 Hz.
- 15 Hz commands, linearly interpolated between ticks (the robot interpolates them to 100 Hz).
- Command delays, with two arm models:
  - `delay`: arm +110 ms, gripper +30 ms on top of the sim drives' ~50 ms. Measured in replays at teleop speed.
  - `smooth`: a 300 ms moving average on the arm commands (+10 ms). A stand-in for the servos' 500/250 ms
    time-based profile. It has the same lag on slow motion but slows fast swings.

## Not modelled

- How the real servo profile behaves at throwing speed. It has never been measured; the `smooth` model is a guess.
- Any velocity or safety limit in the robot's own control stack.
- The toy squashing, its floppy limbs, and air drag.
- The toy's size and mass. The 0.08 kg and ±20 % size come from photos (`assets/softtoy/README.md`).
- The basket's real size. The sim tray is 0.28 m wide; the real basket is 0.33-0.35 m. Here it stands upright as an
  open basket.

## How the throw is made

1. The planner moves the hand (TCP) to the release point: x `release[0]`, `release[1]` above the table, at the toy's y.
2. The arm Jacobian there gives the joint speeds `qdot` for the hand velocity v, aimed `angle` degrees above +x, with
   no hand rotation.
3. The arm winds back to `q_r - qdot*T_acc/2`.
4. The arm swings with joint speed `qdot*s(t)`. s rises 0 -> 1 over `T_acc` (a half cosine), so the arm passes `q_r` at
   full speed. It then falls back to 0 over `T_dec` (the follow-through).
5. The gripper open command reaches full open `open_ticks` after the peak.

Throw strength is set only by v, so "farther basket -> harder throw" is a one-number change.

## Change log

- 2026-11-19 v1: top-down head grasp kept during the throw; hand orientation held fixed (6-D Jacobian).
  Result: 0 throws. At every speed the toy came down at x 0.34-0.44 (release x 0.42), so it was dropped, not thrown.
  - Keeping the hand fixed made the wrist cancel the shoulder: 2.7 rad/s of joint speed for 0.67 m/s at the hand.
    From 1.1 m/s on, the wind-up hit joint limits and the joints sat at the 4.8 rad/s cap. Faster swings landed shorter.
  - With the fingers pointing down, the palm is in the way of a forward-and-up release.
- 2026-11-19 v2: the fingers turn to point along the throw before the wind-up (`--hand_pitch`, default = `--angle`). The
  palm then pushes the toy while the arm speeds up, and the toy leaves past the fingertips as the arm slows. The joint
  speeds come from a 5-D Jacobian: no hand roll or yaw, pitch free. Added `--sweep_video`.
  The run crashed: another session rewrote the plush textures under the running sim. Assets are now private copies.
- 2026-11-19 v3: safety gate (`throw_safety.py`). Plans are no longer clamped to the joint limits; an unsafe throw is
  not executed.
  Result: the gate flagged every env. The aim (fingers turned 130 deg to point 40 deg up) is unreachable: the IK ends
  35 cm / 108 deg off, the hand drops below table height and the toy falls off the table. Video:
  `sweep_delay_v3_aimfail.mp4`.
- 2026-11-19 `--probe_aim` (16 envs: finger direction x release x x joint 3; files `probe_aim*.json`).
  - Fingers horizontal or up (0, 20, 40 deg): unreachable (24-45 cm off).
  - Fingers down (-90 deg): reachable and safe, but joint 5 is only 0.17-0.20 rad from its limit.
  - Fingers -75, -60, -45 deg: reachable and safe at x 0.42 and 0.50, 0.4-0.75 rad from every limit.
  - Fingers -30 deg: reachable only at x 0.50.
  - Freeing joint 3 never helped.
- 2026-11-19 v4: fingers down, 15 deg throw. The gate rejected every plan: the wind-up pushed joint 5 past its
  margin. A URDF check showed the swing solve was aiming the wrist link's velocity, not the TCP's.
- 2026-11-19 v5: the swing solve aims the TCP velocity (J_v - [r]x J_w) and weights the wrist joints 4x, so the shoulder
  and elbow swing. Fingers -45 deg, 35 deg throw, release x 0.50; checked offline with the URDF before the run.
  Result: all 12 sweep throws safe (cmd joint speed <= 3.51 rad/s, >= 0.39 rad from the limits, torque <= 68 %), but the
  toy comes down at x 0.57-0.60 at every speed. The gripper needs ~200 ms to let go at 1.35 rad/s; opened at the
  peak, the grip loosens while the arm is still speeding up and the toy slips out backwards and drops. Video:
  `sweep_delay_v5_early_release.mp4`.
- 2026-11-19 v6: per-env open timing; `--open_sweep` first tries open offsets x speeds and keeps the offset that throws
  farthest (release while the arm slows down, so the toy keeps going).
  Timing at 1.2 / 1.7 / 2.2 m/s (rim-height crossing x, m), all 12 safe:

  | Open offset | 1.2 m/s | 1.7 m/s | 2.2 m/s | How the toy leaves |
  |---|---|---|---|---|
  | +0 | 0.59 | 0.59 | 0.59 | drops |
  | +1 | 0.74 | 0.85 | 0.96 | the opening gripper releases it 58-108 ms after the command |
  | +2 | 0.84 | 1.00 | 1.22 | flung out of the still-closed grip as the arm slows |
  | +3 | 0.82 | 0.95 | 1.06 | same, plus 3-11 cm sideways drift |

- 2026-11-19 DEMO (`open1/`). Command:
  `--hand_pitch -45 --angle 35 --release 0.50 0.33 --open_ticks 1 --scales 0.25 1.3 --baskets 0.62 0.75`.
  - Sweep: 0.38-1.95 m/s lands at 0.60-0.91 m, 12/12 safe.
  - Calibration: near basket (0.62) 0.52 m/s, far basket (0.75) 1.26 m/s.
  - Video run: 6/6 + 6/6 in the basket, 12/12 safe.
  - Worst case over the 12 throws: 0.37 rad from a joint limit, 2.04 rad/s commanded, torque 58 % (shoulder; the same
    at the slowest swing, i.e. the arm's own weight), arm >= 11.2 cm above the table.
  - With the `smooth` arm model, the same commands land 4-14 cm short and the distance stops growing with speed.
    The real arm's lag at throwing speed must be measured before any real throw.
  - The +2 run (baskets 0.81 / 0.86, old auto-placement) was also 12/12 in and 12/12 safe; kept as
    `toy_throw_demo.mp4` in the parent folder.
  - Page: https://claude.ai/artifact/KnzdXpKSQ8oHBaaNzp2kLp ; video file `reports/videos/toy_throw_demo.mp4`.
  - Fixed on the way: the basket auto-placement now clamps to the nearest point inside the safe range.
- 2026-11-19 REALISTIC SIM (`--real_sim`, `real_sim/`). Same command plus `--real_sim`. The run uses:
  - the head-camera lens on its fitted mount;
  - `assets/real_look/look.json`: lights, lab room, per-camera post, and the measured table (x 0.131-0.93,
    y -0.741..0.821, top 0.743) with the board at x 0.92;
  - the round opaque basket (private copy).
  The basket and the unused block are now parked on the real table.
  - Bug found: scene.table_top_z read 0.752, not 0.743. The env's episode timeout fires on the last settle tick of
    scene.reset and puts the parked block back at its spawn height. The table top is now TABLE0 + RAISE (0.7429).
    Earlier runs dropped the toy 9 mm high and under-reported table clearance by 9 mm (the safe direction).
  - Sweep: 0.38-1.95 m/s lands at 0.60-0.88 m, 12/12 safe. At 1.95 m/s the toy hits the board and bounces back to
    0.84.
  - Calibration: near (0.62) 0.54 m/s, far (0.75) 1.36 m/s, 4-8 % more than the default sim. With the `smooth` model,
    the same commands land 4.0 / 11.1 cm short.
  - Video run: 6/6 + 6/6 in, 12/12 safe. Worst case: 0.37 rad from a joint limit, 2.20 rad/s commanded, torque 60 %
    (j3; j1 at 58 % in every throw is the arm's own weight), arm >= 11.2 cm above the table.
  - Video: `reports/videos/toy_throw_demo_real_sim.mp4`; the page showed it as the main video.
- 2026-11-19 DIAGONAL + stricter arm rules. The user asked for a diagonal throw and for the arms never to come closer.
  - New options:
    - `--azimuth` (throw direction; the hand turns about the vertical, then pitches);
    - `--basket_dist` (baskets placed along the throw, where the calibrated throws come down);
    - the side camera looks across the throw, kept in front of the board.
  - New arm rules in throw_safety.py, measured over links 3-7 + gripper of both arms:
    - at least 25 cm apart, and never more than 1 cm closer than at the episode's start pose;
    - the moving arm at least 5 cm from the robot's centre line.
    - At the yaml start the closest points are the inner fingertips, (0.506, +-0.174, 1.03): 34.9 cm in the URDF,
      33.1 cm in the sim.
  - Across the body (`--azimuth -30`): flagged from 1.08 m/s on. The arms came 1-4 cm closer and the left arm got to
    4 cm from the centre line; j3 torque went over 70 % at the top speeds. Log `toy_throw_diag_across.log`.
  - Outward (`--azimuth 30`) from y 0.20: also flagged. The wind-up pulls the hand back toward the centre (~7 cm at
    1.36 m/s): arms 32.1 -> 29.3 cm. Log `toy_throw_diag_outward_y020.log`.
  - Even the straight realistic-sim demo came 1.3 cm closer than the start (31.8 vs 33.1), so it fails the new rule.
  - DEMO (`real_sim_diag/`): `--real_sim --toy_xy 0.36 0.32 --azimuth 30 --basket_dist 0.14 0.28` (rest as before).
    - Sweep: 7-36 cm along the diagonal, sideways -1.3..+1.5 cm, 12/12 safe (both arm models, 24/24).
    - Calibration: near 0.84 m/s at (0.615, 0.401), far 1.57 m/s at (0.743, 0.460).
    - Video run: 6/6 + 6/6 in, 12/12 safe.
    - Worst case over all 36 throws: arms 33.1 cm (= start, 0.0 cm closer), 16.6 cm from the centre line, 0.18 rad
      from a joint limit, 2.41 rad/s commanded, torque 58 % (j1 own weight; j3 <= 54 %), held toy >= 11.4 cm above
      the table.
    - With the `smooth` model, the same commands land 13-23 cm short (straight: 4-11).
    - Video `reports/videos/toy_throw_demo_diagonal.mp4`; page v3 main video.
- 2026-11-19 REAL-ROBOT REPLAY SET (user: upload 5 demos in the same format as before).
  - New options:
    - `collect_throw.py --fixed V X Y V X Y` (no sweep: speeds + baskets from the calibrated diagonal run);
    - `--jitter 0`;
    - `--record <set>` (collector format: obs.npz state/action at the 15 Hz tick ends, head/wrist/side mp4, meta.json).
  - Recorded data_local/sim_demos/toy_throw_diagonal_replay: 5 envs, 2 near (0.8353 m/s, basket (0.6152, 0.4005))
    + 3 far (1.5727 m/s, (0.7427, 0.4596)), toy exactly at (0.36, 0.32). 5/5 in the basket, 5/5 safe, 278 ticks each.
  - Exported with tools/export_robotis_mcap.py (new `toy_throw` branch in sim_layout); ref = the local
    cup_drawer_within_joint_limits_replay5/0.
  - `make_replay_upload.py` builds layout.png, first/last frames, sim_videos (head + side, + slow-mo overview) and the
    card. Run it with the lerobot-cyclo env python (system python3 has no numpy).
  - UPLOADED PUBLIC https://huggingface.co/datasets/padiredd/toy_throw_diagonal_replay5 (116 files, 46.6 MB, 5 MCAP
    sha256 verified).
  - Command check: min margin 0.24 rad, peak 1.95 rad/s (elbow, far), 1.03 (near). Repeats agree within 2 mrad.
- 2026-11-19 HARD GRIP (user: the toy slipped out on the real robot at close 0.79; grip harder; 5 new demos; show a
  head-cam placement image per demo).
  - The sim gripper is a stiffness-100 spring: 0.79 squeezes with ~4 N m, and 1.1 uncapped with up to 30 N m.
    Recording at 1.1 / 30 N m (`grip110/`): aim 27 mm off, far throws 2/3 in, one squirted 21 cm sideways.
  - Real-like grip: `--grip_close 1.1 --grip_effort 6` (the 661 mA current limit).
  - `--open_sweep 0 1 2` (`real_sim_grip110_e6/`):
    - open at the peak (+0) now releases 117-200 ms after the command and throws cleanly;
    - +1 drifts up to 13 cm sideways;
    - +2 flings the toy out of the closed grip.
    - The timing choice now requires release >= 40 ms after the open command (released by the opening).
  - `--basket_xy` keeps the user's baskets: near 0.81 m/s (throw 0.8 cm from the centre), far 1.13 m/s (2.5 cm).
    Sweep 12/12 safe; validation 12/12 in (+-1 cm jitter), 12/12 safe.
  - Recorded `data_local/sim_demos/toy_throw_diagonal_hardgrip` (2 near + 3 far, jitter 0): 5/5 in, 5/5 safe,
    release 167-258 ms, peak command 1.41 rad/s (was 1.95), min margin 0.31 rad.
  - Head-camera placement images (make_replay_upload.py `placement/`):
    - Bug: the camera's own pose data stays at the spawn pose (USD, not the live Fabric pose). head_cam_info now
      composes the live head_link2 pose with the camera's USD offset on that link; `--cam_probe` wrote
      `data_local/outputs/real2sim/tasks/toy_throw/head_cam_real_sim.json`. The projection matches the image within
      ~8 px (principal-point offset).
    - The first frames show a fading ghost of the basket at its reset spot (RTX temporal accumulation after the
      teleport), visible in frames 0-18. The placement images use frame 24 (1.6 s), before the arm starts its reach.
  - UPLOADED PUBLIC https://huggingface.co/datasets/padiredd/toy_throw_diagonal_hardgrip_replay5 (121 files,
    49.2 MB, 5 MCAP sha256 verified; leader gripper command 0.258 -> 1.100 -> 0.258).
- 2026-11-19 SIDEWAYS toward the right arm (user: "more dynamic", basket near the right arm, the left hand throws
  sideways; later: "throw from the left side, the arm is 7 DOF", "swing left to right completely", "smooth and within
  joint limits", "measure the maximum distance").
  - Reach probe (`--probe_azimuths`, joint 3 free, release x 0.46, y 0.42):
    - fingers down: throw -30 / -45 deg reached (1 mm); -60 deg reached (6 mm / 2 deg); -90 deg not (45 mm / 30 deg);
    - fingers -60 / -45 deg: reached only up to -45 deg; fingers -30 deg: none.
    - So the most sideways throw is about -60..-65 deg, with the fingers down and the hand turned (pads front / back).
  - New options:
    - `--free_j3`, `--swing_lock_j3`;
    - `--redistribute R`: re-weight the swing solve away from joints that would pass a limit (0.07 rad) or the speed cap;
    - `--joint_cost` (sidearm = a cheap joint 2);
    - `--toy_arm_clear` (throws passing < 5 cm from the right arm are not used for calibration);
    - `--cam_eye/--cam_target` (elevated front view over the board);
    - `--models`;
    - `--deformable` (FEM panda: nodal placement, centre = node mean, no physics replication).
  - New checks in the gate: the whole episode's 15 Hz commands, with acceleration <= 40 rad/s^2 (smoothness) and every
    command >= 0.02 rad inside the limits. The flight now records the release position and a ballistic range.
  - Results, release (0.48-0.50, 0.42-0.48), throw -65 deg, hard grip 1.1 @ 6 N m:
    - joint 3 locked: speeds >= 1.85 m/s refused; landing erratic, at most y ~0.0.
    - 7 joints + redistribution (h 0.40): distance grows to 0.46 m at 1.8 m/s and then levels off; 2.4+ m/s refused.
    - sidearm (joint 2 cheap, 0.47 s acceleration): safe up to 3.0 m/s commanded, but only 1.28-1.47 m/s release
      cleanly (0.28-0.34 m). Above that the toy slips out of the grip during the swing ("leaves 0 ms after the open
      command"): max 0.43 m.
    - Smoothness: commanded acceleration <= 21 rad/s^2, >= 0.07 rad inside every limit.
  - MAX FLIGHT DISTANCE sideways from the left side within the limits: ~0.45 m, coming down at the robot's centre line.
    A basket next to the right arm (~0.6-0.65 m) is out of reach in the air; the toy sometimes rolls there.
- 2026-11-19 IKEA TOY + SIDEWAYS REPLAY SET (user: the toy is the IKEA DJUNGELSKOG mini panda; "put the basket where
  the throw reliably lands").
  - Toy: no video of the toy online; IKEA pages give 108 mm (4 1/4 in), 1 oz package weight (~27 g), polyester hollow
    fibre. `build_ikea_panda.py [folder [contact N/m]]` builds it into data_local/toy_throw_assets/<folder> (rigid +
    deformable); `collect_throw.py --ikea [--toy_dir folder]` uses it.
  - Deformable IKEA toy + hard grip: every throw unsafe (soft-body contact jitter: measured speed spikes ~4.6 rad/s,
    joint 7 torque 79-92 %). Not used.
  - Rigid IKEA toy, grip effort 6 N m: in a 12-speed sweep 6-8 of 12 dropped the toy before the release (gate: "toy
    2.2 cm above the table while held"). A stiffer contact (ikea_k3000, 3000 N/m) did not help. Effort 4 N m: 12/12
    safe, 0.19-0.41 m along the throw.
  - Calibration (basket 0.38 m along the -65 deg throw) -> 1.43 m/s, basket (0.643, 0.153). Check with the toy start
    +-1 cm: 9/12 in, 1 on the rim, 2 grasps slipped (caught by the gate).
  - Recorded 5 demos (--fixed 1.4323 0.6430 0.1530 x2, --jitter 0, --grip_effort 4): 5/5 in + safe; commands agree
    within 25 mrad; peak command 3.16 rad/s (joint 2; joint 5 2.98), acceleration <= 18 rad/s^2, >= 0.08 rad inside
    the limits, torque <= 58 %, arms 33.1 cm (= start), midline >= 16.6 cm.
  - `make_replay_upload.py --style sideways` (one basket; card, layout, placement images). UPLOADED PUBLIC
    https://huggingface.co/datasets/padiredd/toy_throw_sideways_replay5 (121 files). Overview video
    reports/videos/toy_throw_demo_sideways.mp4 (panel labels relabelled: the run labels them near/far, same basket).
- 2026-11-19 FAR THROW, NO BASKET (user, after replaying toy_throw_sideways_replay5: "it is not able to go for much
  distance ... reach the other side of the table. Forget about basket, just focus on throwing").
  - Why the last throws were short (sim numbers): 1.43 m/s at the fingertips (the weighted solve kept most joints still),
    aimed 20 deg up, and the toy left 125-258 ms after the open command while the arm was already braking (no
    constant-speed phase). On the real robot the arm lags the gripper more (servo profile), so it opens even earlier.
  - `throw_reach.py`: upper bound on the fingertip speed with every joint <= 3.84 rad/s: 7-8 m/s in any direction (one
    instant, no room for the wind-up / stop). The joint speed cap is not what limits the distance.
  - `kin_probe.py` (Isaac, 30 s): sim body positions at 12 random arm poses. The real URDF in Pinocchio matches the sim
    arm links to 0.0 mm; TCP (fingertip midpoint) offset = 0.1661 m along link7 -z, as common/arm_ik.py.
  - `throw_opt.py`: offline swing optimizer (Pinocchio + SLSQP, 96 starts on 32 CPU cores, ~8 min). Joint-space swing
    q(t) = q_r + qd (S(t) - T_a/2): half-cosine acceleration T_a, CONSTANT top speed T_c (the gripper opens in it, so
    the toy leaves at full speed even when the release is early / late), half-cosine stop T_d. Objective: mean landing
    y over 3 release times (80/160/240 ms into the constant phase) + 1.0 x landing spread. Rules on every 1/60 s: joint
    margin 0.05, speed <= 0.95 x 3.84, command acceleration <= 40, RNEA torque <= 65 %, the gate's table / own side /
    torso / arms-gap rules, toy bottom >= 3 cm, release out of the open side of the fingers or past the fingertips,
    landing on the table; plus (not in the sim gate) head >= 25 cm, in front of the shoulders (x >= 0.05), fingertips
    <= 0.85 m / arm <= 0.95 m above the table.
    - run 1 (no head / front / height rules): reaches the right table edge (y -0.69) at 2.4-3.1 m/s, but the best
      plans swing BEHIND the robot and overhead (top speed at x -0.33, 0.8 m up): rejected, rules added.
  - `collect_throw.py --plan plan.json [--plan_scales lo hi] [--plan_open ticks..] [--move_speed 0.8]`: plays the
    plan (slow joint move to the wind-up pose, then the 15 Hz swing, gripper open N ticks after top speed); basket off
    the table, block in the far-left corner; landing = where the toy's centre comes down to the table.
    - run 3 (+ head 25 cm, in front x >= 0.05, fingertips <= 0.85 m up): 79/96 feasible; predicted landing y -0.56 to
      -0.69 at 2.2-2.7 m/s. Chosen: seed 87 (joint margin 0.17 rad, torque 41 %, peak joint 5 at 3.65 rad/s):
      throw_opt_v3/plan_seed87.json (`--from_all all_plan.json --seed 87`). Hand: wind-up low far left (0.40, 0.68,
      0.16 up) -> top speed (0.36, 0.74, 0.58 up) -> sweeps up and right -> end (0.40, 0.07, 0.74 up).
  - Sim, plan 87, IKEA toy, grip 1.1 @ 4 N m (plan87/, plan87_best/):
    - 12 envs (speed x0.7-1.0 x open +0/+1/+2 ticks after top speed): delay 12/12 safe; open +0 lands mid-table, x1.0
      open +1/+2 at the right edge. smooth: 3 grasp slips (gate), 2 toys stayed in the hand, the rest y -0.2..-0.86.
    - 8 envs, x1.0, open +1 / +2: delay 8/8 safe, lands (0.44-0.49, -0.72..-0.76) = the table's right edge (~1.2 m
      sideways), bounces off. smooth: 2 grasp slips, 4 of 6 toys wedged in the open fingers, 2 flew past the edge
      (y -0.85, -0.88). Release timing on the real arm is the open question.
    - The "toy left the hand" detector fires at the open (the rigid toy shifts in the fingers under the swing's
      acceleration first); landings are the reliable number.
    - Plan mode video: starts after the pick, on the first env of each open timing whose grasp held (sim grasp drops
      ~1 in 6; a 2-env run lost both).
  - Videos: reports/videos/toy_throw_far_delay.mp4, toy_throw_far_smooth.mp4; page v9.
- 2026-11-19 NATURAL THROW + BASKET ON THE OTHER SIDE (user on plan 87: "this looks very weird. try making it normal.
  try identifying how it would reach basket on the other side of the table").
  - What looked weird: a contorted wind-up (wrist twisted, hand low far-left with the fingers pointing left), the wrist
    joints doing most of the swing (j5 3.65, j6 2.9 rad/s), joint 3 turning 3.6 rad on the way, the swing ending with
    the hand in front of the face.
  - `throw_opt.py --natural` (class Natural): a forehand sidearm toss. Fingers within 35 deg of straight down the whole
    swing (as after the top-down grasp; the toy hangs and slides out of the open side of the fingers); wrist joints 5-7
    <= 1.2 rad/s (the shoulder and elbow swing); joints 3/5/7 within 1.2 rad of the start pose (no twisting, short
    move from the grasp); fingertips <= 0.60 m above the table (shoulder height). Random starts near the start pose.
  - `--target X Y [--target_tol 0.10]`: land within tol of the basket centre at every release time (objective: mean
    squared miss + 0.1 x spread^2).
  - Results (24 starts each, 8-10 CPU workers; the box was at load ~180):
    - natural, release window 80-240 ms, spread weight 1.0: farthest y -0.08 (0.6-1.0 m/s); basket (0.55, -0.50): 0/72
      feasible. Ablation (j3 free / arms gap 25 cm absolute / wrist 2.5 + fingers 50 deg / all + top 0.70): y -0.06 to
      -0.13 -> the rules were not the limit; the wide release window + spread penalty made it pick slow tosses.
    - `--rel 0.12 0.16 0.20 --spread_w 0.2` (+-40 ms window; in the sim one setting lands within 4 cm): natural
      lands y -0.43..-0.53 at 1.9-2.4 m/s (nat2_far/plan.json, seed 2: shoulder j1 -3.03 + elbow j4 -3.65 rad/s, wrist
      <= 1.0, torque 52 %, joint margin 0.105); all rules loosened: y -0.57..-0.69. Basket (0.55, -0.50) with tol 0.12
      at all 3 release times: 0/24 (the landing x moves ~17 cm per 40 ms).
  - Sim, natural plan (natural/): delay 8/8 safe, open +2 lands (0.54-0.56, -0.57..-0.59) (4 within 2 cm), open +1 the
    far-right corner (0.86-0.89, -0.63..-0.78); bounces off the table. smooth: 5/8 on the right side (y -0.51..-0.67),
    2 shorter (-0.12, -0.33), 1 stuck in the fingers, 1 grasp slip. Videos reports/videos/toy_throw_natural_*.mp4,
    page v10. Basket for this throw: ~(0.55, -0.58); the open tick must be tuned on the real robot.
- 2026-11-19 WRIST FLICK + TIMING-INVARIANT SWING (user: "the wrist also has to rotate ... wrist rotation adds a lot of
  force"; then switched the model and asked to solve the task).
  - `--flick` (Natural.flick): the fingers-down / no-twist rules hold for the wind-up only (first 30 % of the speed-up);
    in the swing the wrist joints run up to the general cap, the hand may turn up to 75 deg from straight down, joints
    5 / 7 stay within 1.8 rad of the start pose (joint 3 within 1.2). `--init plan.json` = warm start.
  - Why every plan so far was timing-sensitive: constant joint speeds at the release = the hand on an arc at constant
    speed, so the landing moves ~v^2/r x flight time x dt sideways (~17 cm per 40 ms). The landing L(t) = p + v T_flight
    is stationary in the release time when dL/dt = v + a T + v dT/dt = 0: a straight hand path that slows at about
    v / T_flight (5-6 m/s^2), or a path that follows the toy's own parabola.
  - `--swing quad` (class QuadSwing): x = (q_r, qd, qa). Constant joint ACCELERATION qa in the release window
    |tau| <= w (default 60 ms), cubic speed profiles from / to rest outside (C2, checked numerically). The landing is
    computed at tau = -w, -w/2, 0, w/2, w; objective = miss + spread (basket) or mean y + spread_w x spread (farthest).
    New rule `speed`: peak joint speed over the whole swing <= 0.95 x 3.84 (the peak can now fall before the window).
    Plans carry `cmd_15hz` + `t_release`; `collect_throw.py --plan` plays them (`--plan_lead 0.04`: the gripper opens
    in the tick that ends 40 ms before the nominal release) and `--plan_basket X Y` stands the basket at the target.
  - Optimizer results (natural wind-up; 20-24 starts each):
    - cruise + flick: release 2.5-2.8 m/s (was 1.9-2.4), reaches y -0.64..-0.69; joint 6 at 3.65, joint 5 2.8 rad/s.
      Landing x moves ~50 cm over +-40 ms; basket (0.55, -0.58): 0/24.
    - quad + flick, farthest (spread_w 1.5): y -0.32..-0.37, landing x constant (0.52) over +-60 ms.
    - quad + flick, basket (0.55, -0.55) tol 0.08: 10/20 feasible; best (seed 13) lands (0.57-0.61, -0.49..-0.57) for
      releases -60..+60 ms, 1.8-2.5 m/s, torque 59 %: quad_basket/plan_target_0.55_-0.55.json.
- 2026-11-19 TIMING SETS ON HF (user: "upload the previous two types of throwing ... I'll rollout and see").
  `collect_throw.py --plan ... --record DIR` records every env of the first model's run; `make_plan_replay_upload.py`
  packages one safe episode per gripper timing (no basket: layout = sim landings per folder).
  - PUBLIC https://huggingface.co/datasets/padiredd/toy_throw_far_timing5 (plan 87, distance-only, contorted):
    open +0..+4 ticks -> sim (0.59,-0.50) / (0.47,-0.77) off the edge / (0.72,-0.62) / (0.82,-0.51) / (0.33,-0.15).
  - PUBLIC https://huggingface.co/datasets/padiredd/toy_throw_natural_timing5 (nat2_far, natural sidearm toss):
    open +0..+4 ticks -> sim (0.75,-0.48) / (0.85,-0.69) / (0.57,-0.51) / (0.30,-0.27) / (0.30, 0.01).
    Both: 10/10 recorded envs safe, peak command 3.65 rad/s, toy (0.40, 0.48).
- 2026-11-19 QUAD PLAN IN THE SIM: REJECTED, MODEL CALIBRATED (quad/, plan quad_basket, basket at (0.58, -0.54), open
  -1..+2 ticks around the nominal release).
  - All 8 UNSAFE: sim torque j1 47.6 N m = 78 % (offline 59 %), arm 4.4 cm from the centre line (offline 7.0).
    Landings (0.54,-0.08) / (0.80,-0.50) / (0.62,-0.37) / (0.56,-0.13): no plateau. The plan met the timing rule with
    accelerations at the +-25 rad/s^2 bound in a 120 ms window; the sim joints reached 3.0 of 3.5 rad/s commanded.
  - Offline vs sim: shoulder torque x1.31 (start pose j1 27.0 vs 35.3 N m; natural 52 -> 69 %, plan 87 41 -> 58 %);
    centre line up to 2.6 cm less in the sim. Both timing sets on HF passed the sim gate (69 % / 58 %, 6.1 / 6.0 cm).
  - throw_opt.py now: TAU_FRAC 0.50, MIDLINE 0.10, QA_CAP 8. Re-run quad2_*: w 0.07 (+-70 ms), basket (0.55, -0.50)
    tol 0.10, and farthest with spread_w 1.5.
  - quad2 results: farthest robust plan (seed 13) lands (0.68-0.69, -0.26..-0.31) for releases -70..+70 ms at
    1.5-2.1 m/s, accelerations <= 8; basket (0.55, -0.50): 0/20 feasible.
  - quad2 in the sim (quad2/, basket at (0.68, -0.30)): gate passes (torque 62 %, centre line 8.8 cm: the calibration
    holds). No plateau: delay open -1 -> (0.73, -0.37) IN, open 0 / +1 / +2 -> y -0.03..-0.10; smooth: identical
    commands, one in the basket and one short. Cause: the toy needs ~100 ms to slide out of the opening fingers, and
    with the hand slowing through the release it catches on them. The point-release model is too simple for a
    decelerating release; the constant-speed (cruise) throws repeat within 2 cm at a fixed timing. Not pursued further
    until the real rollout of the two timing sets gives the real timing. Page v13.
- 2026-11-20 WRIST-FLICK DEMOS RECORDED, NOT UPLOADED. The user expected the uploaded demos to have the wrist motion.
  They did not: natural_timing5 = the pre-flick plan (wrist joints 5-7 <= 1.0 rad/s); far_timing5 = plan 87 (wrist
  spins, contorted).
  - Recorded the flick plan with the natural set's settings: `--plan flick_far/plan.json --plan_open 0 1 2 3 4 0 1 2 3 4`,
    `--ikea --grip_close 1.1 --grip_effort 4.0` -> data_local/sim_demos/toy_throw_flick (log toy_throw_rec_flick.log).
  - Robot: 10/10 SAFE (>= 0.12 rad from the limits, 3.65 rad/s cmd, torque 58 %, arms never closer, centre line 6.2 cm).
  - Toy: NOT usable.
    - The release point is at y 0.60-0.90 (the arm reaches past the table's left edge).
    - open +0: (1.32, -0.37) off the far edge vs (0.71, -0.13): same commands, 75 cm apart.
    - open +1: off the right or far edge.
    - open +2: off the right edge or near the robot.
    - open +3 / +4: land at x ~0, i.e. back at the robot, passing 8-10 cm from the right arm.
    - The flick release is chaotic even in the sim.
  - Next (asked the user): re-optimize the flick with the sim-calibrated limits plus toy-path rules (land on the
    table, stay >= 30 cm from the robot for every timing in the window), or upload only the forward timings.
- 2026-11-20 REAL ROLLOUT REVIEW + BASKET THROW WITH A HUMAN-LIKE WRIST (in progress).
  - User's phone video of a real rollout (scratchpad rollout_video/):
    - The arm ran the natural toss cleanly.
    - The panda left the fingers at ~12.95 s, below and behind the hand, while the hand was already slowing and
      rising into the follow-through. It dropped in a short low arc and rested mid-table, far short of the sim landings.
    - Cause: the slow, variable release (head held in two pads) plus a hand that slows through the release.
  - User: "fix the wrist orientation ... target a basket ... evaluate with the green block too"; "when humans throw
    something, they use their wrist to complement the force".
  - throw_opt.py `--plane` (Natural.plane, implies --flick): the wrist flick of a human throw, in the throwing plane.
    - The hand turns only about its closing axis: angular speed off that axis <= 0.8 rad/s.
    - That axis stays within 20 deg of level.
    - At every release time the wrist's turn adds >= 0.3 m/s to the toy along its flight.
    - The old free flick (flick_far) scored 5.3 rad/s off-plane, a 67 deg closing-axis tilt and a 1.1 m/s wrist share.
      Its off-plane twist is why identical commands landed 75 cm apart.
  - Runs: data_local/logs/throw_plane.sh -> plane_A (basket (0.55, -0.40)) then plane_B ((0.62, -0.20)), tol 0.10,
    releases 0.10/0.15/0.20 s into the top-speed phase.
  - collect_throw.py `--object block`: throws the green lime block instead (FOAM_BLOCK contact, block-pick grasp at
    its centre, the panda parked in the far-left corner). Use `--grip_close 0.79` (the real block-pick close).
  - Next: online refinement on GPU 4. `--plan` with the basket: 4 open ticks x 8 speed scales, both arm models. Keep
    the setting whose neighbours (+-1 tick, +-5 % speed) also land in the basket. Then the panda + block demos.
- 2026-11-20 RENAMED preview_throw.py -> collect_throw.py (user: the name should say what it does). It records the demos
  (`--record`) and also runs the sweeps, calibration and preview videos. Every reference in this folder, the exporter
  and the task memory now says collect_throw.py. The Hugging Face cards uploaded before today still say preview_throw.py.
- 2026-11-20 STRAIGHT-LINE RELEASE, BASKET THROW B, UNDERHAND THROW E1c, UPLOADED FOR THE REAL REPLAY.
  - throw_opt.py, new rules (all off by default):
    - `--line V`: through the +-w release window the toy's velocity changes by at most V (m/s) between samples, so an
      early / late release only moves the landing along the throw (quad swing).
    - `--min_speed`: release speed floor. `--toy_clear D`: the ballistic flight stays >= D m from the right arm.
    - `--low_high H --min_elev DEG`: underhand; the wind-up hand is >= H m below the release, the release >= DEG up.
    - `--toy_bottom / --toy_centre`: the held toy's bottom / centre stay this far above the table (E1 brushed it).
    - `--grip_g G`: cap on the outward pull on the toy along the fingers before release (g). Not used: the measured
      pull was 0.99 g (B) and 1.14 g (E1c), so my guess that the panda was pulled out at 2-3 g was wrong.
    - main() always prints per-rule violation counts and the closest start, and writes all_results.json.
  - Basket at (0.55, -0.40) is infeasible under --plane --line (0 of 32 starts). (0.62, -0.20) works: plan line_B
    (sidearm), sim delay 12/12 in, smooth 9/10 (+2 grasp drops). The block on B: all short (it drops out at once).
  - User: "make it swing harder", "keep the basket position the same", "from low to high with the same wrist
    technique". Underhand plans: E2 (>= 2.0 m/s) infeasible. E1 (sim: toy brushed the table, all UNSAFE) -> E1b/E1c
    with toy clearance. E1c (data_local/logs/throw_under2.sh): >= 1.45 m/s, 47-49 deg up, wrist adds 0.55 m/s,
    flight >= 20 cm from the right arm, joint margin 0.41 rad (commands), 2.42 rad/s, torque 63 %, arms 33.1 cm.
  - collect_throw.py `--trace`: per 1/30 s, the toy's position / turn in the hand frame, grip and wrist speed (envs
    0-2). On E1c the panda sits still in the pads until the gripper has opened to ~0.65, about 250 ms after the open
    command (the gripper opens at ~1.35 rad/s from 1.1). It leaves while the hand already slows: the release is set
    by the gripper opening, not by slip or pivoting.
  - Opening earlier (-5..-2 ticks): the panda leaves during the acceleration, slow; 0 of 24 in (lands y +0.0..+0.5).
  - `--grip_loosen 0.80` (ease the grip in the pause before the swing): worse, 3 of 30 in (needs +2 ticks; smooth
    model drops the panda). Kept as an option, off by default.
  - Final timings (sim, delay model): panda grip 1.1 / 4 N m, open -1..+3 ticks: 1/2, 2/2, 2/2, 2/2, 0/2 in.
    Block grip 0.79, open 0..+4: 0/3, 0/3, 3/3, 3/3, 3/3 (smooth model: +3, +4 only). All runs safe.
  - make_plan_replay_upload.py: `--object block`, `--basket X Y` (basket in layout + card, landing in words, per-timing
    in-basket counts over all recorded runs). Uploaded PUBLIC: padiredd/toy_throw_underhand_panda_timing5
    (folders -67..+200 ms after top speed) and padiredd/toy_throw_underhand_block_timing5 (0..+267 ms).
  - Next: the user's real replay + rosbag -> fit the real arm lag and the gripper's opening time, then retune.
- 2026-12-02 SOL CODE MOVED INTO THE TASK. The Sol / one-arm collection code written in `data_local/scratch_claude/sol62/` is now
  `sol62/` here (README there); path references in this folder updated. On GitHub this task folder is on the branch
  `one-arm-throw` (main has the shared code, incl. the realistic sim).
