# Look alignment: make each sim camera show what the real camera shows

Part of the replay test (`../README.md`). The replay test puts the sim robot and objects where the real ones were; this
folder makes the three cameras' pictures match the real frames, one camera at a time, for the three tasks with real
demos (rod pick, block pick, cup on basket).

## How it works

- `look_server.py` (container): one Isaac Sim process builds the replay scene with the objects of all three tasks and
  serves render jobs. A job is a "look" (json): lights, materials, renderer settings, camera mounts. For 36 fixed
  views (3 moments x 4 episodes x 3 tasks, all before the first grasp, so the objects stand where they were fitted) it
  sets the robot to the real measured joints and renders the 3 cameras plus a per-pixel class map (table / board /
  robot / rod / block / cup / basket / background). About 5 s per job.
- `../../common/look_apply.py`: applies a look to the stage and can undo it (so jobs do not leak into each other).
- `../../common/look_post.py`: what a real camera does to the picture after the lens: lens distortion, colour response, blur,
  noise. Also the real lens data (`REAL_CAMERAS`, from the recordings' camera_info) and the image numbers
  (`region_stats`: mean |real - sim| per region on 4x shrunk images).
- `look_sheet.py` (host): real | sim | difference sheets and the per-camera, per-region table of a job.
- `look_fit.py` (host): CMA-ES search over look parameters given by a problem file (`problems/*.py`); every candidate
  is a render job; the score is the difference to the real frames after fitting each camera's colour response.
- `ceiling_map.py` (host): finds the real ceiling lights from their reflections on the table (see below).
- `fit_mounts.py` (host): fits each camera's mount from the robot's silhouette in the real frames.
- `bake_room.py` (host): paints the real lab around the table and the far board's face onto simple surfaces, from the
  head camera's clean background picture (and the wrist cameras' frames where the head does not look).
- `assemble_look.py` (host): merges the fitted pieces, fits each camera's colour response on all views, bakes the
  rooms and writes the look file the scenes use: `real2sim/assets/real_look/look.json` (block / cup recording session)
  and `look_rod.json` (rod session).
- `../../common/real_look.py`: switches a look on in any scene (`--real_look`, part of `--real_sim`): applies it after
  the scene is built and runs each camera's lens distortion + colour response on the images the scene hands out.

Outputs: `data_local/replay_test/look/` (`jobs/`, `jobs_fit/`: one folder per job; `_sheets/`; `ceiling/`).

```bash
PY=/mount/scratch4/prabhath/venvs/replay_tools/bin/python
real2sim/run.sh --gpu 4 --detach --timeout 43200 --name look_server real2sim/replay_test/look/look_server.py \
    --jobs data_local/replay_test/look/jobs --views real2sim/replay_test/look/views.json
echo '{"warm": 4}' > data_local/replay_test/look/jobs/my_look.json      # any look; the server picks it up
$PY real2sim/replay_test/look/look_sheet.py data_local/replay_test/look/jobs/my_look --views rod00a cup05c
touch data_local/replay_test/look/jobs/STOP                              # stops the server
```

## Findings and change log

- 2026-11-16 baseline (the replay test's final scene, lights x1.0): mean |real - sim| head 47.6, left wrist 39.6, right
  wrist 36.5 (0-255, 36 views). Worst regions: far board (sim 184 vs real 105 grey), background behind the board (sim
  grid floor vs the dark lab), robot too light (47 vs 26), block and rod far too bright, every camera sees colours
  differently (the rod is violet-blue in the head camera, cyan-blue in the wrist cameras).
- Renderer: tone mapping set to linear (`/rtx/post/tonemap/op` 1) so pixel values follow the light and each camera's
  response can be fitted on top; reflections, indirect light and ambient occlusion on. After moving objects 4-6 extra
  frames are needed, and after changing a look (new textures, lights) about 30: without them the first picture lags
  behind (an emitted texture of grey 130 read 99). `look_server.py` does both (`warm`, `warm_look`).
- Ceiling lights (`ceiling_map.py`): 5,135 real moments, every table pixel's ray mirrored up to the ceiling: two bright
  lamps ahead of the robot, left and right. Fitted by `look_fit.py` (`problems/lights_table.py`, then
  `lights_table2.py` with the fitted cameras): two long thin lamps, 1.76 x 0.15 m, 3.17 m high, at (2.26, +0.91) and
  (1.72, -1.79) m, the right one at 0.82 of the left one's brightness; almost no all-round light (dome 18, was 2500);
  table grey 0.36, roughness 0.34. The old scene had two sphere lights elsewhere and a strong dome.
- Lens: the real optical axes are off-centre (head 7.4 px left, 5.5 px up; wrists 1-3 px) and the wrist lenses distort
  by up to ~1.3 % at the edge. The sim cameras were centred pinholes; the old head mount fit had absorbed the offset
  as a ~1 deg turn (wrong at the image edges). The renderer honours `horizontalApertureOffset` /
  `verticalApertureOffset` (checked: 1 mm = 32 px), Isaac Lab's `from_intrinsic_matrix` leaves them at 0. Now the real
  lens is set (`look_post.lens_attrs`) and the distortion applied to the render (`look_post.distort`).
- Camera mounts (`fit_mounts.py`, robot silhouette overlap, 36 views): head 0.69 -> 0.76 (4 mm, 0.8 deg), left wrist
  0.72 -> 0.86 (17 mm, 1.7 deg), right wrist 0.78 -> 0.91 (12 mm, 2.1 deg). The wrist gripper outline and the objects
  now sit on the real ones (`data_local/replay_test/look/mounts_m1.json`).
- Colour response per camera: a quadratic per channel fitted on the grey surfaces (table, board, robot), then a colour
  matrix in linear light whose rows sum to 1 (grey stays exactly grey) with a penalty on channel mixing. Two earlier
  forms were wrong: a matrix with an offset lifted the blacks into a coloured haze, and a free matrix let wrong object
  colours and a strange camera matrix cancel each other (a green "lime" block). Object colours (`problems/colors.py`):
  rod (0.010, 0.024, 0.283), block (0.267, 0.350, 0.014), cup (0.093, 0.210, 0.601), arm shells x1.2, gripper black
  0.008. Blur: the renders are already as soft as the real frames (edge strength), so none is added.
- Lab background and far board (`bake_room.py`): the head camera never moves, so its clean background picture of a
  session, projected from the fitted head pose onto a floor patch, three walls and the board's face, reproduces the
  real picture in the head camera exactly; the wrist cameras' own frames fill the directions the head does not see.
  Emitted (not lit), stored through the inverse of the head camera's response.
- Table size: measured in the head picture, the real table top's edges are at y +0.824 / -0.743 m (block and cup
  session) and +0.812 / -0.756 m (rod session: the robot stood 1.2 cm further left): 1.57 m wide. The env's table is a
  2 m draped cloth. The look hides the cloth and shows a flat top of the real size with the tape at the real places
  (`"hide"`, `"boxes"`); the collision table is unchanged.
- Automatic exposure: the real cameras brighten a picture that would come out dark (the dark rod filling a wrist
  view) and darken a bright one. Per view, the gain that brings the render's table pixels to the real ones follows the
  render's mean brightness with slope -0.69 (head), -0.96 (left wrist), -1.0 (right wrist; correlation -0.76 / -0.86
  / -0.93; -1 = the camera keeps the mean constant). Added to each camera's pipeline (`look_post.exposure_gain`,
  `"auto_exposure"` in the look's post): left wrist 20.0 -> 16.9, right wrist 11.9 -> 10.3, head unchanged.
- v1 (`real2sim/assets/real_look/`, 2026-11-16): mean |real - sim| over the 36 views: head 19.4, left wrist 16.9,
  right wrist 10.3 (baseline 47.6 / 39.6 / 36.5).
- Object poses re-fitted with the new cameras (`data_local/replay_test/probes/chain_fit_look_v1.sh`): rod overlap
  0.79 -> 0.84 (poses moved 7 mm median); block 5.0 cm confirmed over 5.3 cm (0.67 vs 0.64); the cup at the user's
  measured size now fits at 0.78 (15 of 19 episodes 0.8-0.9; with the old cameras the fit asked for a 15 % wider cup:
  that was the camera error); basket 0.84. The image fits (objects untouched, before the grasp) and the real grasp
  points still differ by 1-2.5 cm for the block and the cup: the real fingers push the object while closing. The image
  fits are the start layout; the replays now start from them.
- Standard scenes: `--real_sim` now includes `--real_look` (instead of `--light_scale 0.7`). Smoke test, block planner
  collector, 8 scenes, seed 5: 8/8 picks; the recorded images show the lab, board, real-size table and soft
  reflections; parallel scenes do not light each other (each scene's lamps are linked to that scene).
- Replay regression with the look and the re-fitted poses: rod 25/26 picked (as before), gripper stop -0.008 rad off
  real; camera difference over all pre-grasp frames about 18 / 29 / 14 (head / left / right wrist) before the automatic
  exposure was added, against 47 / 38 / 28 with the old scene.
- Final touches (2026-11-16 night): rod (0.035, 0.05, 0.27), block (0.30, 0.38, 0.09), cup (0.06, 0.19, 0.60) by
  hand from the per-region colour table; the far board's baked texture x0.75 (`room.gains`); the basket's weave closed
  (`data_local/can_tray_assets/basket_opaque.usda` = basket.usda without the see-through holes; the cup scenes use it
  whenever `real_look` is on): basket-region difference in the head camera 25 -> 18.
- FINAL v1, 36 views with the re-fitted object poses: mean |real - sim| head 18.6, left wrist 14.9, right wrist 9.8
  (baseline 47.6 / 39.6 / 36.5). Page with pictures: https://claude.ai/artifact/GMbsUfbW4fCpJHbqVkPP9M
- Replay regression (same real commands, open loop, v1 look, re-fitted start poses): rod 25/26 picked (unchanged);
  block 13 of the 14 real grasps picked from the pixel-fitted block positions (14/14 when the block is put where the
  real gripper closed on it: the real fingers push the block 1-2 cm while closing); cup 17/19 lifted, 10/19 placed from
  the pixel-fitted positions alone (with the old cameras the image fits gave 7/19 and 10/19 needed the pinch
  correction; the handover stays the limit, see the replay test README).
- Policy check (2026-11-17): the rod policy trained on the real demos
  (`checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion`, its own DDPM sampler, yaml start pose) in the
  aligned sim, `tasks/rod_pick/rollout/eval_batched.py --real_sim --poses data_local/replay_test/rod_fit/look_v1/
  rod_alignment.json --repeats 2`: 46/52 picked (88 %). The same protocol on the earlier sim gave 26/52. `--real_sim`
  there now means the real robot model (SG2 + CAD gripper + calibrated wrist cameras, was BG2), the 29.25 in table,
  the 7.5 cm rod, the real command delays and the rod session's look (`look_rod.json`), so the gain is not from the
  pictures alone. Cup collector with `--real_sim` (program v6, 16 scenes, seed 1): 11/16 (the same rate as before the
  look: 22/32).
- Table geometry (2026-11-17, `measure_table.py`): the v1 look only had the real table's WIDTH. Measured now:
  - Far edge: in the head camera the real board's foot sits 40-55 px lower than the sim's (rows 145-167 vs 110): the
    real board stands at x 0.92 (its face's 3.5 cm tape border ends at row 145, the 5 cm tape strip lying on the table
    in front of it at x 0.87-0.92 ends at row 167), not 1.245. Checked with the head camera's stereo pair (ZED Mini,
    63 mm, rectified): the tape patches on the table edges triangulate within 1-2 cm of the table plane the fitted head
    camera predicts (so the camera is right), and stereo on the real rod agrees with the fitted rod to -1.5 cm in
    depth. The board's plane itself cannot be triangulated well (horizontal stripes), so its lean stays 20 deg; its
    top edge (row 22.5) would ask for 0.375 m of board. The board keeps the user's 13.5 in (0.343 m, user decision);
    no lean brings a 0.343 m board's top to row 22.5 (20 deg comes closest, row ~36), and the rows between show the
    real board's top painted on the back wall from the same head picture.
  - Near edge: the left wrist camera looks across the table at the handover (cup episodes 14, 15, ...): the table top
    ends exactly on the line x = 0.131, and the right edge exactly on y = -0.741 (the earlier head-camera value).
  - So the real table top is x 0.131-0.93, y -0.741-+0.821 (rod session -0.756-+0.812), 0.80 x 1.57 m, top at 0.743:
    the ROBOTIS AI Worker table (0.80 m deep) at its original placement. The env's table was stretched to 1.30 m deep
    (x 0.03-1.34) and 2.28 m wide (collision), the board at 1.245.
  - One description for physics and picture: the look's `"table"` entry. `common/real_table.py` turns it into the
    scene's collision (the env's cloth table keeps its prim and material but loses its collision; an invisible static
    box of the real size; the board at its real place and size) wherever the look is on (PickCubeScene, the rod-pick
    env, the replay scene; `SimParams.real_table` for the look server); `look_apply.add_table` draws the top;
    `bake_room.py --table` puts the board's face and the tape strip (both painted from the head picture) on the
    measured surfaces and uses the measured table for its occlusion test. Rooms re-baked.
  - 36 views (jobs_t2/t3_final): head 18.6 -> 17.3 (board region 20.2 -> 15.4, table 19.0 -> 17.7), left wrist 14.9
    -> 14.7, right wrist 9.8 -> 10.6: the right wrist now sees the board's foot at the top of the picture in 21 of 36
    views, as the real one does (it saw plain table before); the band's crinkled tape is painted from the head view,
    so it does not match pixel for pixel. Board texture gain 0.75 stays (1.0: 17.7 / 15.1 / 10.8).
- Replay regression on the measured table (`table_t2`, same params as look_v1): rod 25/26 picked, block 13 of 14 real
  grasps, cup 11/19 placed (16 lifted) against 25 / 13 / 10 with the stretched table: the physics is unchanged where the
  objects are. (Block episodes 11-14 and a gripper-lock cup run crashed at 22:43 UTC when the re-baked room folders were
  moved in under the running sims; the block ones were rerun.)
- Rod policy, same protocol as the v1 check (seed 0): 39/52 on the measured table against 45/52 for the v1 scene rerun
  (46 originally; 2 of 52 episodes flip between identical runs). v1 picture + the measured table's physics: 42/52. The
  failures are lifts of 6-8 cm that do not stay above 5 cm for 1 s. A second seed is queued (probes/chain_rod_noise2.sh).
  The right wrist camera now sees the board's foot at the top of its picture as the real one does (it saw table before).
- Rounded basket (`geometry.BASKET_ROUND`: the upturned base curves into the walls with a 2.5 cm radius; colliders:
  smaller top + 45 deg chamfers; `build_usd.py basket_round`): basket region head 18.2 -> 17.0, left wrist 16.7 -> 16.3,
  right wrist 20.8 -> 18.7 (jobs_t4/t4_round). Cup replay with it: 10/19 placed vs 11/19 with the square one (3
  single-episode flips, within the replay's noise: a 1 mm cup shift flips ~4). Adopted: the cup scenes use
  basket_round_opaque.usda whenever the real look is on (tasks/cup_basket/scene_cup_basket.py).
- Collectors on the measured table (PickCubeScene path, --real_sim): block planner 8/8 (seed 5); cup program v6 24
  successes / 8 failures (16 scenes, seed 1; 22/32 before the table change).
- Table finish (`problems/table_finish.py`, 250 renders, CMA-ES): the real lamp reflections are sharper than one rough
  layer gives. Best: diffuse 0.29, roughness 0.31, ior 1.62 + a clear coat 0.36 with roughness 0.016; lamps 1.00 x 0.20 m
  (were 1.76 x 0.15) at 1.575x the power. Adopted with the object and robot colours x0.79 (the brighter lamps lit them
  ~27 % more): 36 views head 17.26 -> 16.70 (table 17.6 -> 15.9), left wrist 14.53 -> 14.35, right wrist 10.36 -> 10.31
  (jobs_t5/t5_tf1c; previous look files kept in data_local/replay_test/look/v1_backup/look*_t4.json). The robot in the
  head camera is a little worse (12.8 -> 14.2: brighter highlights on the black shells).
- Gripper hold (`common/gripper_lock.py`, `SimParams.gripper_lock`): the real gripper does not open once stalled
  (current-limited, 1181:1 gear). Lock = the stalled finger's opening-side joint limit moved to where it stands. Tested at
  the real force (6 N m) with object stiffness scaled to keep the stops: rod 25/26 (stops 0.031 rad more open than real:
  the rigid sim rod; at 30 N m the fingers sink into it instead), block 12/14 with the finger moving more while holding
  (12.6 vs real 2.7 mrad; 30 N m: 2.3), cup 1 of 7 placed vs 3 of 7 (cups stay in a hand). Not adopted; `compare.py` now
  reports the finger motion while holding (peak-to-peak over the squeeze window).
- Paper-standard check (2026-11-17/18, data_local/replay_test/policy_rank/): sim vs real-robot success over policies,
  Pearson r and MMRV as in SIMPLER / PolaRiS. Real robot /25 (block DR ablation): none 1, visual 25, physical 2, both 21.
  Old sim (nominal scene, DDPM): 62 / 3 / 0 / 0 % -> r -0.57, MMRV 0.87. The robot runs the policies differently from
  the sim evals (reply from the robot system, padiredd/real-robot-inference-question): DDIM 10 steps; async chunks
  (next requested while executing, 0.6-1.2 s inference, spliced at the step closest to the last queued action within
  0.3 s, 0.2 s blend, 32 kept); 15 Hz actions linearly interpolated to 100 Hz into the teleop path; gripper output
  unclamped; near-constant state dims neutralised (idle arm, head, lift, odometry); cv2.resize stretch to 240x240.
  `tasks/block_pick/eval/rollout_policy.py --deploy` does all of that (with `common/delayed_action.py` interp_next,
  `PickCubeScene.set_next_targets`). Aligned sim + --deploy, 25 positions: none 8 %, visual 8 %, physical 0 %, both 0 %
  -> r +0.07, MMRV 0.63. The CaP-trained policies do not steer to the block in sim (hand 3-18 cm off when they close;
  the planner DP gets within 1-2 cm), in their own training scene too (--real_setup: visual 1/12 DDPM, 2/24 DDIM), so
  the cause is an observation mismatch between the sim eval and their training data, not the look. Not found yet.
- Open: table reflections a little sharper than the real ones (the real table also has fine scratches); the basket's
  shape is still the old model (flat top, sharper corners); the rod's wrinkled wrap and the block's foam texture are
  plain colours; in the jump-between-moments renders of `look_server.py` a faint leftover of the basket's previous
  place can stay visible (not in continuous runs); `fit_cameras.py` in this folder is an unused earlier draft of
  `fit_mounts.py` (it still imports the old module path).

## Rebuilding the look

```bash
PY=/mount/scratch4/prabhath/venvs/replay_tools/bin/python; J=data_local/replay_test/look/jobs; L=data_local/replay_test/look
# a look server must be running on $J (see above); every step writes its result next to the jobs
$PY real2sim/replay_test/look/fit_mounts.py --jobs $J --tag m1 --base $L/mount_base.json            # camera mounts
$PY real2sim/replay_test/look/look_fit.py real2sim/replay_test/look/problems/lights_table2.py --jobs $J --tag lt2
$PY real2sim/replay_test/look/look_fit.py real2sim/replay_test/look/problems/colors.py --jobs $J --tag col3
$PY real2sim/replay_test/look/assemble_look.py --jobs $J --tag v1 --mix 0.01 \
    --pieces $L/lights_lt2.look $L/colors_col3.look $L/layout_cup.look \
    --room cup=$L/backgrounds/cup/cam_left_head_median_noarm.png,-0.743,0.824 \
    --room rod=$L/backgrounds/rod/cam_left_head_median_noarm.png,-0.756,0.812 --out real2sim/assets/real_look
```
`look_rod.json` = `look.json` with the rod session's table layout (`layout_rod.look`) and room. The hand-set final
touches above are edited directly in the two look files.
