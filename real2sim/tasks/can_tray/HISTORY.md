# Can-in-tray task: pick a full soda can and put it in a woven tray — development history

> Development notes and change log, kept as written. File paths are those of the time; `real2sim/MOVED.md` maps old paths to current ones, and removed scripts are at git tag `pre-cleanup-2026-11-11` (`git show pre-cleanup-2026-11-11:<path>`).

## Objects (user photos in `data_local/can_tray_photos/`)

| | Value | Source |
|---|---|---|
| Can | Pepsi 7.5 fl oz (222 ml) mini can, **full** | user |
| Can body diameter | 57.6 mm | Canpack 22.2 cl "fit" can spec |
| Can height | 103.8 mm (4.09 in) | Canpack, Ball/TricorBraun 7.5 oz spec |
| Can neck / base diameter | 52.3 mm / 45.5 mm | Ball/TricorBraun |
| Can mass | ~0.24 kg (222 ml drink + ~10 g aluminium) | estimate |
| Tray | square woven bamboo, ~28 cm (11 in, user measurement), rounded corners, open ~1 cm diamond weave | photos |
| Tray rim height | 5 cm | user |

## Gripper fit (from the earlier probe_real_grasp.py log, `analysis/logs/probe_real_grasp2.log`)

Inner pad gap vs gripper joint1: 0.0 -> 105 mm, 0.157 (real open) -> ~95 mm, 0.2577 (yaml open) -> 87 mm,
0.5 -> 66 mm, 0.6 -> 56 mm. The 57.6 mm can fits the yaml-open gripper with ~15 mm per side; the fingers stop on it at
joint1 ~0.58 (a rigid can: they cannot squeeze in further like on the foam block).

## Left hand's reach toward the right side (placing the can)

Question (user): when the LEFT hand carries the can to the tray, how far toward the robot's right (-y) can it still hold
the can above the tray? I.e. how far right can the tray be before the drop point is out of reach?

`analysis/probe_right_reach.py`: per env the left arm starts at the yaml start, grasps the can at the old block spot
(0.48, 0.19) (approach tilt 0/15/30/45 deg, direction -40 deg), lifts and carries it to a target (x 0.25-0.60,
y +0.10..-0.50 in 2.5 cm steps), first at the drop height (can bottom 10 cm up), then lowered to the place height (can
bottom 6 cm up = rim + 1 cm). The can is round, so the hand may turn about the can's axis while carrying: 8 hand
directions per target (45 deg apart); the tilt stays as grasped so the can stays upright. Reached = TCP within 1 cm /
5 deg (collector IK). Run twice: joint3 locked (as in the real demos and the collector) and joint3 free (the real
arm allows it). The first smoke test showed the hand stopping near y -0.10..-0.12 with joint3 locked, whatever the
direction, which is why the free run was added. Plot: `analysis/plot_right_reach.py`; video:
`analysis/video_right_reach.py` (grasp -> carry to the furthest-right drop point -> release into a tray outline
placed as far right as possible, rows = joint3 locked / free).

Results 2026-10-29 (8 runs in parallel, one per joint3 setting x tilt, GPUs 4+5, ~16 GB of 24 each, 25 min):
furthest-right y (m) where the left hand holds the can at the DROP height (can bottom 10 cm up), any hand direction.
y = 0 is the robot midline, negative = robot's right. The place height (6 cm) is the same or up to 2.5 cm less.

| x (forward) | locked 0 deg | locked 15 | locked 30 | locked 45 | free 0 | free 15 | free 30 | free 45 |
|---|---|---|---|---|---|---|---|---|
| 0.25-0.35 | -0.050 | -0.075 | -0.125 | -0.175 | -0.150 | -0.150 | -0.200 | -0.250 |
| 0.40 | -0.050 | -0.075 | -0.125 | -0.150 | -0.100 | -0.125 | -0.175 | -0.200 |
| 0.45 | -0.025 | -0.050 | -0.100 | -0.125 | -0.075 | -0.100 | -0.150 | -0.175 |
| 0.50 | 0.000 | -0.025 | -0.075 | -0.100 | -0.025 | -0.050 | -0.100 | -0.150 |
| 0.55 | +0.050 | +0.025 | -0.050 | -0.075 | +0.025 | 0.000 | -0.075 | -0.125 |
| 0.60 | - | - | +0.025 | -0.050 | - | +0.100 | 0.000 | -0.075 |

- With joint3 locked (the collector and the real demos), the left hand gets the can only 5-17.5 cm past the
  midline, and less the further forward the tray is (at x 0.55 it barely reaches the midline).
- The grasp tilt matters most: grasping the can 45 deg from vertical gains ~12 cm to the right over a straight-down
  grasp. The best hand direction while placing points the approach toward the robot's right (-85 deg) up to x 0.45.
- Freeing joint3 adds another 5-10 cm (up to 25 cm past the midline).
- The drop point only has to be inside the tray, so the tray itself can sit further right: the furthest-right 28 cm
  tray at x 0.40 has its centre at y -0.24 (locked, 45 deg) / -0.29 (free, 45 deg), with the can always dropped in
  its left part (9 cm left of the tray centre). With a 30 deg grasp (locked): drop -0.125 -> tray centre -0.215.
- Not checked: collisions of the arm with the torso or the right arm beyond what PhysX does in the run (the right arm
  stays at the yaml start), and whether the cameras see the tray. Plot: `analysis/right_reach.png`.

### Block-style grasp (user's choice 2026-10-29: joint3 locked, grasp like the block)

Same probe, grasp as in the pick-cube planner: tilt 12/20/31 deg, approach direction -70/-40/-10 deg (one run per
direction, `--grasp_az A --tilts 12 20 31 --n_dirs 1`), and the hand keeps that orientation while carrying (no wrist
turn). Furthest-right drop y (best tilt), joint3 locked; the wrist-turning limit for comparison:

| x | approach -10 | approach -40 | approach -70 | wrist may turn (best tilt) |
|---|---|---|---|---|
| 0.25-0.35 | -0.100 | -0.125 | -0.125 | -0.175 |
| 0.40 | -0.075 | -0.125 | -0.125 | -0.150 |
| 0.45 | -0.075 | -0.100 | -0.100 | -0.125 |
| 0.50 | -0.050 | -0.075 | -0.075 | -0.100 |
| 0.55 | -0.025 | -0.050 | -0.050 | -0.075 |
| 0.60 | +0.025 | 0.000 | +0.025 | -0.050 |

- The tilt sets the reach: 31 deg always reaches furthest (12 deg: -0.05..-0.075, 20: -0.075..-0.10, 31: -0.10..-0.125
  at x <= 0.40). Approach -40 and -70 are the same; -10 is 2.5-5 cm shorter.
- Block-style grasps reach 2.5-5 cm less than when the wrist may turn (best: -0.125 vs -0.175).
- Furthest-right tray at x 0.40: centre y -0.21 (drop at y -0.125, approach -40, tilt 31). Plot
  `analysis/right_reach_block.png`.
- Video `analysis/right_reach_block.mp4` (63 s; `video_right_reach.py --jsons right_reach_block_az-40.json
  right_reach_block_az-10.json`): rows = approach -40 / -10; the targets need both the drop AND the place pose, so they
  sit up to 2.5 cm left of the drop-only table (approach -40: x 0.30 -> y -0.125, 0.40 -> -0.10, 0.50 -> -0.05,
  0.60 -> +0.05).

## Assets: realistic can and tray (2026-10-29)

`assets/` builds both objects from the user's photos; files go to `data_local/can_tray_assets/` (can.usda, tray.usda,
textures/). Rebuild (container, repo root): `/isaac-sim/python.sh real2sim/assets/objects/textures.py`, then
`/isaac-sim/python.sh real2sim/assets/objects/build_usd.py`. Use in a scene: `assets.can_cfg(xy)`,
`assets.tray_cfg(xy)` (RigidObjectCfg; origin = bottom centre, placed on the table top).

| | Can | Tray |
|---|---|---|
| Shape | lathe of the real profile: body 57.6 mm, 103.8 mm tall, neck 52.3, standing ring 45.5, domed base, double seam, countersunk lid, pull tab | 28 cm square at the rim, 24.5 cm base, 5 cm tall, flared walls, rounded corners (r 4.5 / 3 cm), bent-bamboo rim 7 x 12 mm |
| Look | printed label (Pepsi blue, globe front and back, "pepsi", 100 CALORIES box, 7.5 FL OZ, nutrition panel); bare aluminium lid/base/tab | plain weave at +-45 deg, 7.8 mm spacing, 40 % strip width (measured from the photo, `analysis/measure_weave.py`), see-through holes (alpha cut-out), per-strip tone, fibres, over/under shading; grained rim |
| Finish | printed: metallic 0.6, roughness 0.16, clear coat; aluminium: metallic 1, roughness 0.28 (tab 0.35) | weave roughness 0.6, rim 0.45 |
| Physics | 0.24 kg (full), centre of mass at mid height, convex-hull collider, friction 1.0 ("max" combine, as the block) | 0.25 kg, floor box + 4 slanted wall boxes, friction 0.6 |

Colours = median photo colours (can blue sRGB (10, 60, 155), red (170, 40, 30)); the bamboo is used warmer than the photo
median ((196, 166, 116) strips, (182, 150, 104) rim) because the sim lights wash it out (first renders looked cream).
Preview `analysis/asset_preview.png` (`analysis/preview_assets.py`): photo vs render for the can, the tray from above and
at an angle, plus the head and left wrist cameras; both settle upright on the table (can z 0.7255, tray 0.7266, tilt
< 0.5 deg).

## Asset: BODYARMOR 28 oz bottle (2026-10-30)

User photo `data_local/can_tray_photos/bottle_bodyarmor_28oz.jpg` (Drive link, HEIC converted): BODYARMOR Zero Sugar
Fruit Punch, 28 fl oz (828 mL), full. Same pipeline as the can and cup: `assets/geometry.py` (profile, UVs, colliders),
`assets/textures.py` (`bottle_label.png`), `assets/build_usd.py` -> `data_local/can_tray_assets/bottle.usda`,
`assets.bottle_cfg(xy)`; `--object bottle` in `collect_can_tray.py` and `analysis/preview_assets.py`
(`can_tray_config.BOTTLE`).

| | Value | Source |
|---|---|---|
| Height x width | 210 x 84 mm (8.28 x 3.3 in) | Amazon (B0711M932R) and Rite Aid list the single bottle at 3.39 x 3.39 x 8.28 in; the photo's stocky proportions agree. No BODYARMOR spec sheet found online (2026-10-30 search); a 28 oz Gatorade is 240 x 79 mm for comparison. **Confirm with a ruler.** |
| Shape | clear PET base (70 mm standing ring, 16 mm tall) -> foot bulge + foot groove + 3 grip grooves (3.5 mm deep, 20 mm apart) -> smooth 37 mm grip panel (95-132 mm) -> rounded shoulder -> clear neck: support ring, tamper band (190-194 mm, stays on the neck), threads, open mouth at 208 mm (red drink visible down the neck) | photo |
| Cap | **separate asset** `cap.usda` (user, 2026-10-30): white 38 mm closure, 40.4 mm wide, 16 mm tall, hollow (visual cavity 14.8 mm over 14.4 mm thread crests); origin = bottom rim centre; `assets.cap_cfg(xy)` seats it at 194 mm on a bottle standing at xy, resting on the tamper band; held by gravity only (no joint), so it lifts off and goes back on. 3 g. Colliders: top plate + 24 convex wall wedges, inner chord 16.9 mm = **2.5 mm clear of the threads**, and the thread collider is **frictionless** (own material, friction 0 "multiply"), so a grip that shoves the cap sideways cannot jam it to the neck. The tamper band is 35 mm, well inside the cap. `ObjectTrayScene` spawns it with the bottle (`scene.cap`) and re-seats it at every reset | design; see the cap-off video below |
| Volume check | outer profile to the fill line (170 mm) = 855 mL | geometry (828 mL + PET wall) |
| Look | red shrink sleeve (sRGB 230,45,28; photo median 229,50,34), white vertical stripe with "BODYARMOR" reading upward, claims to its right (SPORTS DRINK ... 28 FL OZ), cherry/orange/pineapple art to its left, nutrition panel + small print + barcode at the back; white "crushed ice" shoulder band with ZERO SUGAR / FRUIT PUNCH; red drink visible through the clear base, air in the neck | photo; fonts Lato (OFL) in `data_local/can_tray_assets/fonts/` (the container has no system fonts) |
| Finish | sleeve roughness 0.22 + clear coat 0.6; PET opacity 0.12, ior 1.47, roughness 0.03; cap roughness 0.45 | glossy film / clear plastic |
| Physics | bottle 0.867 kg (828 mL + ~40 g PET), centre of mass 85 mm up, 4 convex colliders (body with the grooves filled, shoulder, neck + band, threads), friction 1.0 "max"; cap 3 g | estimate |
| Grasp config | pads on the grip panel (`pad_tip_height` 0.097), `gripper_open` 0.05 (~102 mm gap: the 84 mm body does not fit the yaml 87 mm or the real demos' 95 mm opening; the gripper's widest is 105 mm) | gripper gap table above |

Preview `analysis/asset_preview_bottle.png` (`preview_assets.py --object bottle`): photo vs render, then the cap lifted off
and standing beside the bottle; the bottle settles upright (z -0.2 mm, tilt 0.3 deg), the cap seats at 193.8 mm (1 mm
sideways play) and stands on the table when set down.

### Video: the left hand takes the cap off (2026-10-30)

`analysis/video_cap_off.py` -> `analysis/cap_off.mp4` (20 s, 15 fps; observer | head camera | left wrist). The can-tray
place planner with the CAP as the object: block-style grasp (tilt 25 deg, approach -40 deg), close, lift 12 cm, carry
level, lower, open at (0.40, 0.36), retreat, home. Result: cap set down 2 mm from the target, bottle untouched (tilt
0.3 deg). Three failed takes taught the asset and the plan:
- Take 1: the whole bottle came up with the cap. Pads closing 1-2 mm off the cap's axis pressed the cap against the neck
  (0.6 mm clearance, friction 1.0) and the clamp force held the 0.87 kg bottle by friction -> 2.5 mm clearance,
  frictionless threads.
- Take 2: the open hand swept the cap off during the reach: the planner's 8 cm pre-grasp passed 2 cm over a 21 cm
  bottle (fine for a 10 cm can) -> `--pregrasp 0.15`; and the planner's carry descends to lift_height above the table
  while moving sideways, into the bottle's shoulder -> the video carries level and lowers above the drop point.
- Take 3: bottle up again. Fingertip log: this linkage gripper's pads slide ~13 mm down the approach axis while closing
  (planned pad tips +8 mm above the rim, ended -5 mm), and with the cap shoved across its clearance the far pad sat
  17.7 mm from the bottle axis, inside the 19 mm tamper band -> grasp planned 21 mm above the rim (pads finish on the
  cap's top 8 mm), band 35 mm.
Lesson for any cap/lid task with this gripper: plan the pad tips ~13 mm higher than where they should end up.

Open points: the size is from a retail package listing, not a spec sheet; the cap is not screwed on (a tilted or inverted
bottle drops it: add a breakable fixed joint if a task needs a sealed cap); the cap's pose is not yet in the recorder's
arrays; the 0.87 kg bottle has not been carried in sim
yet (slip in the pads, 9 mm clearance per side on approach); the collector's block-style grasp has not been tried on it.

## Collector (2026-10-29)

`collect_can_tray.py` (+ `can_tray_config.py`, `scene_can_tray.py`, `place_planner.py`, `run_collect.sh`): same episode
layout as the pick-cube sets (obs.npz with state/action + can_pose/tray_pose/tcp/phase, three camera mp4s, meta.json,
index.json), so `../to_lerobot.py` and `../make_preview.sh` work on it. One shared-file change: `../recorder.py`
takes the list of saved arrays as an argument (default unchanged).
```bash
docker exec cyclo_lab bash -c 'real2sim/tasks/can_tray/run_collect.sh 5 can_tray_preview --episodes 8 --num_envs 8 --keep_failed --max_batches 1'
real2sim/tools/make_preview.sh data_local/sim_demos/can_tray_preview can_tray_preview 0 1 2 3 4 5 6 7   # host
```
- Scene: the pick-cube scene with the block invisible and parked on the far table corner; can at the old block spot
  (0.48, 0.19) +- 3 cm, any yaw; tray at (0.44, -0.06) +- 1.5 cm, +- 5 deg; drop point 6 cm left of the tray centre
  +- 2 cm (inside the hand's block-style reach, can 3.4 cm inside the floor edge).
- Motion (18.5 s): block-style grasp (tilt 20-31 deg: 12-20 cannot reach the tray, approach -70..-10 deg, pad tips 1 cm
  below the can centre, joint3 locked) -> lift 10 cm -> carry -> lower until the can bottom is 1.5 cm up -> open ->
  retreat 10 cm -> back to the start hand pose.
- Finding: closing the fingers rocks the can 5-25 deg about the line between the pads (the fingertips slide forward along
  the approach as they close and drag the can's top while the table holds its bottom). A can released at more than
  ~24 deg (its base edge) falls over: 6/8 first preview, 2 lying on their side. Backing the hand off 6 mm while
  closing (7/8), grasping 1 cm lower (7/8) or releasing lower (6/8) did not remove the rock. Fix: `straighten()` turns
  the hand after the lift so the can stands upright (as a teleoperator would) -> 8/8, every can upright in the tray
  (tilt 0.3-0.4 deg, rocks of 6-25 deg corrected). meta.json records `can_tilt_in_grip_deg`.
- Preview set `data_local/sim_demos/can_tray_preview` (8 episodes, seed 0, all successes), video
  `../analysis/videos/can_tray_preview.mp4` (head camera + left/right wrist cameras, 8 x 18.5 s).

## Change log

- 2026-10-29: folder created; reach survey probe + plot + video.
- 2026-10-29: first survey's logs/results/scripts deleted (user: the question is the left hand's extent to the right when
  placing); new probe_right_reach.py / plot_right_reach.py / video_right_reach.py.
- 2026-10-29: block-style grasp survey + video; realistic can and tray assets (assets/), preview sheet.
- 2026-10-29: collector + planner with straightening; preview set and video (8/8).
- 2026-10-30: BODYARMOR 28 oz bottle asset (geometry/texture/USD/config/preview `--object bottle`); `surface()` in
  build_usd.py takes opacity/ior for clear materials; Lato fonts staged in data_local/can_tray_assets/fonts.
- 2026-10-30: cap split off into its own rigid body (cap.usda, `assets.cap_cfg`, `scene.cap`); the bottle got a real neck
  (tamper band, threads, open mouth); preview shows the cap on and lifted off.
- 2026-10-30: cap-off video (`analysis/video_cap_off.py`, `cap_off.mp4`); from its failed takes: cap collider 2.5 mm clear
  of the threads, frictionless thread material, 35 mm tamper band; `ObjectTrayScene` takes a `cfg_hook`.
