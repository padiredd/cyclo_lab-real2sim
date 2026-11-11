# Real-gripper scene: SG2 robot, RH-P12-RN(A) Rev 1 fingertip pads, 29 in table

Makes the pick-cube sim match the real robot (2026-10-29, user's request "fix the gripper to match the real world
setup"). Everything is opt-in, so existing sets and checkpoints stay reproducible:

```bash
# collect / roll out in the real setup
real2sim/run.sh --gpu 4 real2sim/tasks/block_pick/collect.py --name <name> --board --robot sg2 --rev1_pads --table_29in ...
/isaac-sim/python.sh real2sim/tasks/block_pick/eval/rollout_policy.py ... --board --robot sg2 --rev1_pads --table_29in
```

## What was different and what changed

| | old sim | real robot | new sim |
|---|---|---|---|
| robot model | FFW_BG2.usd | ffw_sg2_rev1 | **FFW_SG2.usd** (`--robot sg2`) |
| gripper fingers | RH-P12-RN Rev 0 mesh (notch on the inner tip face) | RH-P12-RN(A) **Rev 1**: pad bonded on the tip (silver metal plate + dark grip face) | Rev 0 mesh + **pad boxes with collision** (`--rev1_pads`) |
| table top | 0.7256 m (28.6 in) | 29 in (user measured) | **0.7366 m** (`--table_29in`, +1.1 cm for table, board, tape, block) |

- **Finger revision.** docs.robotis.com/docs/systems/rh_p12_rn, "Hardware Revision History": Rev 0 stroke 0-109 mm,
  Rev 1 (pads) 0-106 mm. The finger meshes in both robot USDs are exactly ROBOTIS's `ffw_description/meshes/common/
  rh_p12_rn_a/r1.stl, r2.stl` (same vertices and extents to 0.1 mm), i.e. Rev 0. The "(A)" in RH-P12-RN(A) is the
  firmware (control table), not the mechanics.
- **Pads** (`make_pad_layer.py`): on each finger's tip inner face (finger link z 20-40.5 mm, 24 mm wide), a silver plate
  1.0 mm proud of the Rev 0 face plus a 0.5 mm dark face = 1.5 mm per side (the 3 mm stroke change). The ROBOTIS CAD
  links (robotis.com/service/download.php?no=740/741) were dead, so these are estimates: **measure a real pad and edit
  the constants at the top of make_pad_layer.py, then rerun it.**
- **SG2 vs BG2** (`analysis/probe_usd_layout.py`): same joints, gains, link heights and wrist-camera mount relative to
  link7; the SG2 arm column sits 2.5 cm further back (arm_base_link x -0.020 vs +0.006), its links sit directly under
  `ffw_sg2_follower` (no left_arm/right_arm/head scopes) with the fingers under left_gripper/right_gripper, and BG2 vs
  SG2 swap which finger is called r2/l2 (the finger link frames are the same). `scene.use_sg2` swaps the robot inside the
  pick-cube scene only (the shared rod/reach envs stay on BG2): FFW_SG2_CFG with the BG2 env's yaml start, rigid mimic
  gripper (`FFW_SG2_rigid_mimic.usda`, only joint1 driven), gripper armature, gravity off, base fixed, swerve wheels at 0;
  camera prim paths remapped. PhysX prints 3 `setLimitParams ... [-2Pi, 2Pi]` errors for the SG2's continuous wheel joints;
  harmless (the base is fixed and the wheels never move).
- **Not changed:** each side's two linkage bars are still one fused body with the finger kept parallel by the mimic joint
  (ROBOTIS mesh; behaves the same unless the mimic constraint gives under load, see armature).

## Files

| file | what |
|---|---|
| `make_pad_layer.py` | writes the three layers below (host python, no deps) |
| `FFW_BG2_rev1_pads.usda` | env's FFW_BG2_rigid_mimic.usda + pads (`--rev1_pads` without `--robot sg2`) |
| `FFW_SG2_rigid_mimic.usda` | FFW_SG2.usd with rigid gripper mimic joints (`--robot sg2`) |
| `FFW_SG2_rev1_pads.usda` | the above + pads (`--robot sg2 --rev1_pads`) |
| `preview_real_gripper.py` | static check: wrist/head/close-up images + fingertip height and gap at the yaml start |
| `compose_preview.py` | real vs old vs new sheet -> `preview/compare.png` (real frames in data_local/real_gripper_ref) |
| `analysis/probe_usd_layout.py` | BG2 vs SG2 prim layout, finger link frames |

Code touched outside this folder: `collect_config.py` (SceneConfig.robot / rev1_pads / table_raise, TABLE_29IN_RAISE),
`scene.py` (use_sg2, pad USD, table raise), `sampling.py` (reach check uses the raised block height), `collect.py` and
`rollout_policy.py` (`--robot`, `--rev1_pads`, `--table_29in`).

## Results

Static check at the yaml start (`preview/*/tips.json`, left arm; right is mirrored):

| | table top | fingertip midpoint (x, z) | above table | face gap at q 0.258 |
|---|---|---|---|---|
| old: BG2, Rev 0 | 0.7256 m | 0.564, 0.910 | 18.4 cm (7.2 in) | 87.1 mm |
| new: SG2, pads, 29 in | 0.7366 m | 0.539, 0.909 | 17.3 cm (6.8 in) | 86.1 mm (pad faces) |

`preview/compare.png`: the pads' silver edges now show as bright strips on the fingertips in the wrist camera, as in
the real wrist video; the old fingers were uniformly dark.

## Fix: SG2 finger names (2026-10-29)
The first SG2 demos rolled the wrist ~155 deg (arm joint5 2.02 -> -0.66 rad at the grasp). `arm_ik.ArmIK` builds the TCP
frame's closing axis from the finger links in name order (l2 -> r2); FFW_SG2 names the two fingers the other way round,
so the SG2 TCP frame was turned 180 deg about the approach axis and the IK rolled the wrist to match. ArmIK now uses
BG2's physical finger order on an SG2 model (`"SG2" in usd_path`). Re-collected pick_cube_lime_sg2_rev1pads_29in_16
(seed 11, 16/16): joint5 2.02-2.76 over the episodes and every arm joint within the 250-demo BG2 set's range.

## In progress (2026-10-29 night): pads per the official ROBOTIS drawing
- `data_local/real_gripper_ref/robotis_docs/RH-P12-RN.pdf` (ROBOTIS, 2020-02-21, true scale, Rev 1 pads drawn).
  `analysis/overlay_drawing.py` -> `analysis/drawing_overlay.png`, `drawing_overlay_tip.png`: the sim meshes match the
  drawing's outline to ~1 mm, and the Rev 0 mesh tip block already fills the pad's volume.
- Drawing pad: 20.0 mm tall (flush with the tip), full 26.0 mm finger width, 5.0 mm stack = 2.0 mm grip face + 3.0 mm plate,
  inner face 53.81 mm from the centre at full open (sim mesh face 53.46 mm, 0.35 mm further in).
- **The current pad boxes (1.5 mm proud of the mesh) are wrong** and narrow the gap by ~3 mm. Next: move the mesh tip face
  0.35 mm out to the drawing's pad face, show the plate/grip-face layers inside the tip with no protrusion, then re-check.

## Wrist camera vs real (2026-10-30)
User: the black gripper body along the bottom of the sim wrist image is longer than on the real robot (real body face
above the finger gap measures 1.75-1.8 in). `analysis/survey_real_wrist.py` surveys Omkar's real recordings
(/mount/scratch4/omkar/datasets, 7 tasks, 28 episodes, `analysis/real_wrist_survey/`): one robot (ffw_sg2_rev1,
SNPR48A1025), identical URDF mounts and wrist intrinsics everywhere; first-frame left wrist body band 29-30 px (right 34),
left fingertip tops at row ~312-317. Sim (yaml start, SG2, `preview/`): exact ROBOTIS mount (yaw 0) band 8 px, tips row 326;
current default yaw -4.5 band 38 px, tips 305; yaw -2.5 band 25, tips 314. One rotation of ~-3.3 deg fits both band and
tips, so the gripper mesh is not the cause; the real camera sits ~3.3 deg further toward the gripper than the ROBOTIS URDF,
and the -4.5 default overshoots by ~1.2 deg. Figure: `analysis/wrist_real_vs_robotis_mount.png`. No default changed.
`analysis/photo_compare.py` (Isaac, wrist yaw 0 = exact ROBOTIS mount) + `analysis/standard_compare.png`: user's photo vs a
straight-on sim render of the left gripper (camera side), scaled to the same 80 mm housing width, plus real (move-soft-toy
ep 0) vs sim left/right wrist. Same scale: housing 47 vs 48.5 mm (same); camera-box bottom -> housing top ~15 mm real vs
~24 mm sim (phone-photo perspective, rough); sim linkages are solid fused plates, the real ones two open bars. The earlier
"real gripper hangs 5-10 mm lower" guess from the wrist-band sweep is NOT supported by the photo (it points the other way).
`analysis/gripper_shape_compare.png` (near-orthographic render, 200 mm lens at 2 m): the sim gripper SHAPE differs from the
real one. Isaac's FFW_SG2.usd uses ROBOTIS's simplified rh_p12_rn_a meshes (`analysis/dump_usd_gripper_meshes.py`: r1/l1 124
triangles, r2/l2 152, identical to the ffw_description STLs): each 4-bar linkage is one filled plate instead of two thin bars
with pins, and the fingers are wide plates. Only the outer outline matches the drawing.

## ROBOTIS CAD gripper (2026-10-30)
User downloaded ROBOTIS's RH-P12-RN.stp (download no=742; the server's link was broken for us) to
data_local/real_gripper_ref/robotis_cad/. `cad/step_to_meshes.py` (OpenCascade via cadquery-ocp) -> `cad/step_meshes/`
(39 solids); `cad/make_cad_layer.py` -> `cad/rh_p12_rn_cad.usda` + `cad/FFW_SG2_cad_gripper.usda`: the CAD parts on the
SG2's gripper links as visuals (old visual meshes hidden; collisions/joints unchanged). Opt-in: SceneConfig.cad_gripper
(`photo_compare.py --cad`). The outer bar rides on link 1 (exact only fully open). Results:
`analysis/gripper_shape_compare_cad.png` (bars, pins, gaps, pads now match the photo), `analysis/wrist_compare_cad.png`
(exact ROBOTIS camera mount): the shapes match, but the sim gripper still sits lower in the wrist image (left fingertip
top row 333 sim vs 312 real; body band hardly visible in sim vs 29 px real).
Outer bars (2026-10-30, later): from the CAD pin holes (OpenCascade cylinder faces) the outer bar runs from the finger's
lower pin C (base y 68.1, z 65.66) to pin B (42.65, 23.04) on a separate crank part inside the housing's lower corner
(no body hole at B). With B fixed on the body, the four-bar would tilt the finger 17 deg at q 0.3 and jam at q 0.9 (both
candidate crank pivots); with the finger parallel (ROBOTIS URDF), no fixed crank pivot keeps the bar length constant
(best fit 24 mm error), so the crank's pivot/drive cannot be fixed from the static CAD. Model now: each outer bar is its
own rigid body (gripper_<side>_outer_bar_r/l) hinged on the finger at C by a mimic revolute joint (gripper_<side>_joint5/6,
gearing 0.8488 of joint1, fitted; max 2 deg) -- ring on the finger pin at every opening; the lower end sits ~7 mm short
of pin B at q 0.26 (the real one rides the crank). scene.py extends gripper_slave to joint[2-6] with cad_gripper.
Renders: analysis/gripper_shape_compare_cad2.png, analysis/wrist_compare_cad2.png (joint1 unchanged at 0.2577, so the
extra mimic joints do not disturb the gripper).

## Camera = ROBOTIS default (2026-10-30, user order)
wrist_yaw_deg default 0 everywhere (collect_config.py, real2sim/common/dsrl_env.py, rollout_diffusion_policy.py,
replay_episode.py, align_rod_to_real.py); earlier datasets/policies used -4.5. `preview_real_gripper.py --cad_gripper`
added. Sheet `analysis/robotis_camera_default.png`: real (move-soft-toy ep 0) vs sim, SG2 + CAD gripper, 29 in table.

## Wrist camera calibration from Omkar's frames (2026-10-30, user order)
`analysis/calibrate_wrist_cam.py`: CAD gripper (dark parts) posed at each real episode's recorded opening, projected into
the real camera (URDF mount, camera_info K + distortion), 6-dof camera_link correction fitted per side by Nelder-Mead on
the silhouette IoU over 10 first frames (handover-play excluded). Results `analysis/wrist_calib/{left,right}.json`
(+ overlay_*.png): left rot (0.87, 1.33, 0.10) deg, trans (-12.2, 0.6, 3.2) mm, IoU 0.50 -> 0.69; right rot (0.47, 0.55,
1.31) deg, trans (-8.5, 0.8, 1.2) mm, IoU 0.53 -> 0.69. Also found: the sim wrist lens was 87 deg (223 px focal) while the
real D405 calibration is fx 217.07 px (88.8 deg) -> sim_cameras.py apertures now give the real focal length (all pipelines).
Plumbing: SceneConfig.wrist_calib (dir), build_env_cfg(wrist_calib=), add_wrist_cameras(calib=), wrist_cam_offset(calib),
`preview_real_gripper.py --wrist_calib`. Verification in Isaac (`analysis/wrist_calibrated_final.png`, real edge drawn on
the sim): fingertips coincide on both cameras; the housing band is ~16 px in sim vs ~29-34 px real (the sim housing also
renders grey, above the dark threshold). NOT a default yet: pass --wrist_calib / set scene.wrist_calib.
Note: the pixel-row "tips" measure is biased ~10 px low in sim by the bright pad edge; use the edge overlays, not the rows.

## Cylinder policy rollout on the new gripper (2026-10-30)
`rollout_diffusion_policy.py --robot sg2 --cad_gripper --wrist_calib <dir>` added (SG2 swap via scene.use_sg2, head cam
remapped). Run: left-arm cylinder policy, seed 0, 240 steps, rod at (0.480, 0.048, 0.770) = the validated 0.506 minus the
SG2 arm column's 2.6 cm offset, calibrated wrist cams, 88.8 deg lens: picked, max lift 46.7 cm, held 148 steps to the
end. Videos + frames_sheet.png in rollouts/cylinder_left_seed0/.
Protocol eval on the new gripper (2026-10-30): run_rollout_seeds.sh with ALIGN_TAG=sg2_real_start_pose (per-demo rod poses
shifted x -0.026 for the SG2 arm column), yaml start, 52 seeds, --robot sg2 --cad_gripper --wrist_calib: **26/52 picked**,
21/52 holding at the end, lifts 10-30 cm (median 13.6) -- same as the best BG2 baseline (26/52), no levered end-grasps.
The 5 hand-placed-rod runs (0.480, 0.048, yaw 0) all grabbed the rod's END and levered it up: do not use hand-picked rod
poses; use the demo fits. Start pose verified = GitHub tabletop_manip_position.yaml (see memory start-pose-yaml).
Results: rollouts/pick-left-arm_sg2_cad_gripper/seed_NN/, sheet analysis/cylinder_protocol_seeds.png.
