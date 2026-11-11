# Bottle cap opening task — development history

> Development notes and change log, kept as written. File paths are those of the time; `real2sim/MOVED.md` maps old paths to current ones, and removed scripts are at git tag `pre-cleanup-2026-11-11` (`git show pre-cleanup-2026-11-11:<path>`).

## Real objects (user photos, `data_local/bottle_cap_photos/`)

| File | Shows |
|---|---|
| `bottle_lyte_28oz.jpg` | BODYARMOR LYTE Peach Mango 28 fl oz (828 mL), cap off |
| `neck_finish.jpg` | the neck: clear PET, the white tamper band left on the neck, a short 3-start thread |
| `cap_side.jpg` | the cap: translucent natural PP, fine vertical knurl, smooth bands at the rim and the top |
| `cap_inside.jpg` | inside the cap: the bore-seal ring, the embossed starburst, notches where the band broke off |

User measurement: the cap is **3/8 in (9.5 mm) deep**.

## Dimensions and where they come from

| | Value | Source |
|---|---|---|
| Bottle shape | body = same blow mould as the BODYARMOR Fruit Punch 28 oz (`../can_tray`, 2026-10-30): 4 grip grooves, smooth panel, clear base. **Shoulder top and neck measured separately** (next rows): the Fruit Punch profile pinched into a 28-35 mm stem, which is wrong for this bottle | photo comparison; user: "the structure below the cap is not that thin" |
| Shoulder top | steep cone measured row by row (`analysis/measure_shoulder.py`): r 32.2 / 28.5 / 24.1 / 20.6 mm at z 168 / 172.9 / 177.8 / 181.4; the sleeve ends at z 181.4 (coral ring 177.5-181.4) | bottle_lyte_28oz.jpg, scale 24.6 px/mm from the 38.0 mm thread crests (935 px); both silhouette sides agree within 0.3 mm |
| Neck | clear flare r 20.6 -> 18.1 over 2.9 mm, then **36.2 mm wide**, 8.5 mm straight (184.3-192.2); support ring **41.5 mm**, 1.6 mm (192.2-193.8) | same photo |
| Bottle width | **86 mm** (can_tray model 84 mm widened by 43/42 over the body, blended back at the neck) | single-bottle listings 3.39 in (Amazon, Rite Aid) and 3.42 in (Fleet Farm); 12-pack case 14.13 x 10.2 x 8.46 in |
| Bottle height | 210.5 mm to the mouth, **212.0 mm with the cap** | listings 8.28 in (210 mm) |
| Neck finish | 38 mm 3-start PET (4 mm pitch, 12 mm lead, crests 38.0 mm, root 36.0 mm: photo lip 36.3), ridges 201-208.5 mm, mouth 210.5 mm (thread zone 10.7 mm; photo 10.6) | can_tray SCREW (Cetie GME30.25 38/33-16.5); Bericap's 38 mm 3-start juice caps (SK 38/15.5 S 3T: ~15.5 mm with the band) fit a 9.5 mm shell + ~5 mm band |
| Tamper band (on the neck) | white ring 193.8-199.7 mm (**5.9 mm**), **41.5 mm** wide, right on the support ring | bottle_lyte_28oz.jpg close-up (145 px tall, 1021 px wide) |
| Cap | rim to ceiling **9.5 mm** (user), top 1.5 mm -> **11.0 mm** tall, **41.5 mm** over the knurl (= the band it was moulded with); screwed down, rim at 201.0 mm, ceiling on the mouth | user + photo ratio (height / width 0.30-0.36) + band width |
| Knurl | **114** ribs, 0.35 mm deep, between a 1.6 mm smooth band at the rim and 1.4 mm at the top | FFT of cap_side.jpg (25 px period, 910 px wide) |
| Inside | 3-start internal thread, bore-seal ring (15.4-16.4 mm radius, 3 mm), starburst decal on the ceiling | cap_inside.jpg |
| Colours (sRGB) | peach (215, 139, 98), coral (188, 98, 74), print (54, 37, 29); drink (205, 100, 62); cap PP (214, 218, 217) | photo medians, text removed (`analysis/measure_photos.py`) |
| Mass | bottle 0.869 kg full (centre of mass 85 mm up), cap 2.5 g | can_tray estimate + band; 38 mm caps 2.3-2.6 g (Coveris 2.3 g) |

## The screw (thread) model: `screw.py`

The cap is NOT held by contact threads. The can_tray SDF thread (2026-10-30) held and re-capped, but unscrewing was
erratic (rise 0.4-1.5 mm/rad instead of 1.91) and slow. Instead, `bottle_cap_screw.usda` is one articulation:

```
Bottle (root, self-collision off) --cap_lift (prismatic, 0..60 mm)--> Riser (2 g) --cap_twist (revolute, -2..340 deg)--> Cap (2.5 g)
```

`ScrewModel` (run before every physics substep via `attach(scene)`) drives the two joints:
- **twist**: a stiff hold spring (20 N m/rad) whose torque is capped at the turning torque **T = 0.40 N m** (the drive's
  effort limit, so PhysX clamps it inside the solver: Coulomb-like stick-slip). The hold point follows the cap to within
  T/K (1.1 deg), so a cap that is let go stays where it was turned.
- **lift**: target = 12 mm lead x angle / 2 pi (1.91 mm per rad), stiffness 20 kN/m; pulling straight up does nothing.
- **release** at **195 deg** (6.5 mm rise, the thread run-out from the can_tray probe): the lift goes limp and the twist
  torque drops to 0.005 N m. The cap then lifts off along the axis (up to 60 mm) and spins freely; set down, it rests
  on the mouth.

Verified (`analysis/probe_screw.py`, log `../analysis/logs/bottle_cap_screw_probe.log`; bottle A welded, B free):

| Check | Result |
|---|---|
| settle 2 s | cap seated (0 deg, 0 mm), bottles upright (tilt 0.0 / 0.3 deg) |
| 0.25 N m opening (below T) | 0.00 deg |
| hand turning at 1.5 rad/s | rise **1.910 mm/rad** (thread 1.910), released at **200 deg** (first 15 Hz tick past 195) |
| released, 0.2 N up, then let go | lifts to the 60 mm limit; falls back onto the mouth |
| reset | seated again |
| turned 86 deg, let go | stays at 85.94 deg |
| -0.25 N m closing | stays; **-0.60 N m** screws it back down to the seat |
| free bottle B | a sustained 0.6 N m on its cap spins the unheld bottle up to an unrealistic speed and the solver blows up -> **the bottle must be held** (fixture or the other hand) |

A constant torque above T is not a usable test: the 2.5 g cap has almost no inertia and spins to the joint limit
within one tick. That is why step (3) imposes the turn like a hand (`ScrewModel.force_turn`, tests only).

## Look: `analysis/lyte_preview.png`

`analysis/preview_lyte.py` renders, next to each photo: the bottle without its cap, the neck, the cap from the side,
the cap upside down; then the capped bottle, a view from above (as a wrist camera sees it), the head camera and the
left wrist camera at the yaml start.

**See-through parts are grey and translucent** (user, 2026-11-05: "make the white part transparent", then "make it
greyish transparent, this looks so bad"): cap + tamper band = grey, opacity 0.45 (milky natural PP); neck, flare and
threaded finish = light grey, opacity 0.25 (clear PET). Plain UsdPreviewSurface with fractional opacity, no refraction
(`build_lyte_usd.SEE_THROUGH`). `analysis/debug_grey.py` compared this with OmniGlass (clear, frosted, grey thin-walled):
glass rendered as cut crystal / dark smoked glass, while this matches cap_side.jpg (milky grey, knurl visible).
- **Every env that renders these assets must call `lyte_assets.enable_glass(env_cfg)`** in its cfg hook. It turns on
  `rtx.raytracing.fractionalCutoutOpacity` (without it, opacity < 1 renders as nothing but a shadow: the first previews)
  and RTX translucency (Isaac Lab's .kit files disable it).
- The clear bottom of the bottle (z 0-16) is drawn opaque: as an open thin-walled glass bowl, it rendered OVER the
  sleeve in front of it (a dark disc over the lower label; found by hiding parts one at a time, `analysis/debug_glass.py`).
  So it is drawn as the drink seen through PET: opaque coral, glossy clear coat.
- The drink reaches the flare at the top of the shoulder (183.5 mm, close-up photo); the neck above it is empty and
  clear, as on the real bottle.
- A 6 % brightening of the photo colours looked washed out under the sim lights, so the measured medians are used.
- The opaque starburst decal was removed: under the translucent top it showed as a white disc. On the real cap the
  starburst is only a faint relief.

## Robot grasp + twist tests (2026-11-05)

Real-robot scene (SG2 + CAD gripper, wrist calibration, 29.25 in table), bottle in a fixture (`fixed=True`) at
(0.48, 0.19), left hand top-down. Probes: `analysis/probe_grasp_twist.py` (full strokes), `analysis/probe_grasp_height.py`
(grasp height sweep; `--torques` / `--closes` per env; `--diag` joint forces), frames via `analysis/video_frames.py`.

| Finding | Numbers |
|---|---|
| Fingertips slide DOWN the approach while closing | 14.2 mm on the cap, every height: plan the pad tips **18-22 mm above the rim** -> they end 3.5-7.5 mm above it (on the cap, clear of the band). At +10 the pads end below the band top and grip the bottle; at +26 they close above the cap |
| Fingers on the cap | stop at 0.755 (cmd 0.79), tip-link gap 49 mm; closed on nothing: 0.790, 45 mm |
| Hand yaw range at the cap (open, continuous) | -190..+30 deg (220 deg), but near -180 the wrist wraps and the hand swings off: use ratchet strokes away from it |
| **Sim grip torque capacity** | close 0.79: ~0.05-0.08 N m (0.05 -> 54 of 60 deg; 0.10 -> 24); close 1.3 (drive at its 30 N m limit): ~0.10-0.15 (0.10 -> 59; 0.20 -> 9; 0.30 -> 0). About 2-4 N per pad, far below the real RH-P12-RN |
| Screw model under the gripper | correct: turns exactly up to its torque (diag: projected twist torque <= T, no joint friction), 1.99 mm rise per 60 deg |

**Root cause (not the grip):** contact sensors on the finger links (`analysis/probe_grip_force.py`) show the fingertip
links press on the cap with 31 N at close 0.79 (209 N at 1.0, 290 N at 1.3); only l2/r2 touch it. Materials are as
intended (fingers: PhysX default 0.5, cap 1.0 "max" -> 1.0). The **2.5 g cap link** (inertia 5e-7 kg m^2) under that
squeeze is a mass ratio the solver cannot carry friction through. `--variants` at 0.40 N m: baseline 0 deg; joint
armature twist 1e-5 / lift 0.05 -> 59 of 60 deg; armature 1e-4 / 0.2 -> **60 of 60**; cap + riser x20 mass -> 59;
friction 2.0 alone -> 0. **Fix: `lyte_assets` TWIST_ARMATURE 1e-4 kg m^2, LIFT_ARMATURE 0.2 kg** (the cap keeps its real
mass), dampings re-tuned to ratio ~0.7 (TWIST_D 0.06, LIFT_D 90; at the old ones the joints rang and released at 224 deg).
`probe_screw.py` passes again exactly (1.910 mm/rad, release 200 deg, holds both ways, re-seats).

**Fixture test after the fix** (`probe_grasp_twist.py --no_scan --stroke -150 -50`, tips +18/+20/+22): stroke 1 hand
+100 -> cap +99 deg (3.3 mm up), stroke 2 +99 -> total 197 deg RELEASED (6.4 mm), lift -> cap 59 mm off: **CAP OFF 3/3**,
IK miss <= 1.1 mm. (The open "turn back" after the last stroke swings the hand wide; cosmetic.)

## Files

| File | What |
|---|---|
| `assets/lyte_geometry.py` | profiles and meshes: widened bottle, drink in the neck, finish, tamper band, knurled cap shell, colliders |
| `assets/lyte_textures.py` | `lyte_label.png` (sleeve unwrapped, 270 mm around) and `cap_starburst.png` |
| `assets/build_lyte_usd.py` | writes `data_local/bottle_cap_assets/{bottle_cap_screw, cap_lyte, bottle_lyte}.usda` |
| `assets/lyte_assets.py` | Isaac Lab configs: `bottle_cap_cfg(xy, yaw, fixed=)` (articulation), `cap_cfg`, `bottle_cfg`, `enable_glass(env_cfg)` (required) |
| `screw.py` | `ScrewModel`: the thread model above |
| `analysis/measure_photos.py` | photo colours and knurl count |
| `analysis/measure_shoulder.py` | shoulder silhouette radius per height (scale from the thread crests) |
| `analysis/neck_grid.py` | gridded neck crops of both photos, for reading the neck / ring / band / thread sizes |
| `analysis/debug_glass.py` | renders the bottle with parts hidden one at a time (found the glass-bowl dark disc) |
| `analysis/debug_grey.py` | two capped bottles with candidate see-through materials side by side (picked SEE_THROUGH) |
| `analysis/probe_grasp_twist.py` | full grasp + ratchet-twist + lift test (fixture bottle) |
| `analysis/probe_grasp_height.py` | grasp height / cap torque / close command sweeps, one env each; `--diag` |
| `analysis/video_frames.py` | contact sheet of chosen mp4 frames |
| `analysis/probe_grip_force.py` | contact forces on the finger links while gripping the cap |
| `analysis/list_friction.py`, `list_gripper_bodies.py` | physics materials on fingers / cap; the gripper's rigid bodies |
| `analysis/probe_bimanual.py` | the user's procedure: left picks the bottle, brings it to the middle, right twists the cap off |
| `analysis/probe_screw.py` | physics check |
| `analysis/preview_lyte.py` | photo vs render sheet |

Rebuild (container, repo root):
```bash
/isaac-sim/python.sh real2sim/assets/bottle/lyte_textures.py
/isaac-sim/python.sh real2sim/assets/bottle/build_lyte_usd.py
real2sim/tools/run_probe.sh 4 real2sim/tasks/bottle_cap/analysis/probe_screw.py bottle_cap_screw_probe
real2sim/tools/run_probe.sh 4 real2sim/assets/bottle/preview_bottle.py bottle_cap_preview
```

## Open points

- **To measure on the real cap**: turn angle until it comes free (model: 195 deg), outer diameter (model: 41.5 mm, from the photo),
  and roughly how hard it is to turn (model: 0.40 N m, a re-closed hand-tight cap). Each is one constant
  (`ScrewModel(release_deg=, torque=)`, `lyte_geometry.CAP`).
- Not modelled: the starburst relief, the broken bridge stubs on the rim and the band (sub-mm),
  the back of the sleeve (not in the photos: a generic nutrition panel).
- The cap can only leave along the bottle axis (prismatic joint, 60 mm). Placing it elsewhere on the table needs a swap to
  the free `cap_lyte` body at lift-off; not built yet.
- Not yet tried with the robot gripper: grasp + twist (pad friction must carry 0.40 N m on a 20 mm radius: >= 10 N grip).
  The wrist reach for a twist about vertical was probed on the Fruit Punch bottle (`../can_tray/analysis/probe_twist_range.py`:
  hand yaw -180..0 deg within 2 mm at the cap).

## Change log

- 2026-11-05: folder created. User photos saved; dimensions from listings + photos; LYTE geometry, label, cap; screw
  articulation + `ScrewModel`; physics probe (all checks pass); preview sheet (4 render fixes: invisible glass cap/band ->
  opaque, starburst decal opaque, drink in the neck, finish bore trimmed so the opaque finish does not hide the drink).
- 2026-11-05: user: "the structure below the cap is wrong, it is not that thin". Measured the shoulder and neck on the
  close-up of bottle_lyte_28oz.jpg (thread crests = 38.0 mm scale): shoulder top replaced by the measured cone (sleeve
  ends at r 20.6, z 181.4), neck 36.2 mm (was 28 -> 35 mm), support ring + band 41.5 mm (band 5.9 mm), finish root 36 mm,
  cap 41.5 mm, drink to 183.5 mm; empty neck rendered opaque grey. Physics probe re-run: unchanged (1.910 mm/rad, release
  200 deg, holds, re-seats).
- 2026-11-05: user: "make the white part transparent, the diffusion policy can get affected by that". Neck, flare and
  finish = clear PET, cap and band = frosted PP, all OmniGlass MDL; `enable_glass()` turns RTX translucency on (Isaac Lab
  disables it, so glass rendered as nothing); the clear bottom is drawn as drink-through-PET (as glass it drew a dark
  disc over the label); starburst decal removed. Physics unchanged (materials only).
- 2026-11-05: user: "make it greyish transparent, this looks so bad" (the OmniGlass look). Compared grey thin-walled
  glass vs grey fractional opacity (`debug_grey.py`); switched cap/band (grey, 0.45) and neck/finish (light grey, 0.25)
  to fractional opacity, OmniGlass removed; `enable_glass()` now also sets rtx.raytracing.fractionalCutoutOpacity.
- 2026-11-05: robot grasp + twist tests (section above): pads slide 14.2 mm while closing (plan tips 18-22 mm above
  the rim); the sim gripper transmits only ~0.05-0.15 N m, so it slips on the 0.40 N m cap. User then set the procedure:
  LEFT hand picks the bottle up and brings it to the middle (like the cup handover), RIGHT hand removes the cap.
- 2026-11-05: the bottle is EMPTY (user): 45 g, no drink visuals (lyte_geometry.FULL = False), see-through grey base.
- 2026-11-05: grip "weakness" was the 2.5 g cap link (finger forces 31-290 N measured); fixed with joint armature
  (twist 1e-4, lift 0.2) + damping re-tune; fixture test CAP OFF 3/3. Two-arm demo probe_bimanual.py written.
- 2026-11-05: probe_bimanual.py runs (`analysis/bimanual.mp4`): left pick + carry WORK (side grasp on the neck, approach
  from the bottle's LEFT pointing -y tilted 20 deg down, closing-axis sign matched to the hand's current one; pointing
  forward is out of reach with joint3 locked, and a straight reach from the yaml start knocks the 45 g bottle over, so
  via a waypoint). Right twist NOT yet: at the middle (0.45, 0.02) the right wrist cannot turn about the vertical
  (yaw range +30..+30), and the bottle leans 5 -> 22 deg in the left hand while the right fingers press.
  Video page: https://claude.ai/artifact/1TUoM2Yt2p3Zzwy8jFp8Ws (analysis/demo_page/index.html).
- 2026-11-05: user: grasp the MIDDLE of the bottle, not the top. `probe_bimanual.py --left_only --grip_h 0.11`:
  fingertip-link gap fully open (cmd 0.0) 114.7 mm (~14 mm clearance per side on the 86 mm body); fingers stop at
  joint1 0.35 (gap 89 mm; neck 0.67, cap 0.755); the drive saturates at 30 N m (cmd 0.79 far past the stop). 30 deg
  approach: picked, leans 5.2 deg, steady 3 s at the middle, on target; 20 deg: carried but leans 15 deg (the fingers
  lifted the 45 g bottle 5 mm before the close). The arm stops 1-3 cm above the 0.11 target at these tilts (grasp
  ~0.12-0.135, still on the smooth panel). Defaults now grip_h 0.11, tilts 30/20. Real robot: needs cmd 0.0 (real demos
  open only to ~95 mm = 0.157) and a gentler close (the sim bottle is rigid, an empty PET bottle would crush).
- 2026-11-05: right twist SOLVED with the FOREARM ROLL. Findings: (1) `probe_right_yaw_map.py`: the right wrist alone can
  turn 260-290 deg top-down at y <= -0.08 but 0-20 at y 0 (the old middle), and the left hand in place blocks it; (2) even
  where the quasi-static scan said 240 deg, a continuous twist dragged the hand 250-600 mm off the cap: pointing down, the
  SG2 wrist has no vertical joint, so a top-down twist is a whole-arm swing; (3) `probe_roll_axis.py`: with joint6 =
  joint7 = 0, rolling joint5 spins the hand in place (TCP 0.0 mm, axis 0.0 deg, +-180 deg); with the wrist bent it moves
  the TCP 87-99 mm per 30 deg. `probe_straight_wrist_search.py`: right j1/j2/j4 = -95/-40/-100 puts the hand at
  (0.47, -0.08, +0.28) pointing 51 deg from vertical, and the left can hold the bottle along that axis (6.5 mm).
  `probe_bimanual_roll.py`: left mid-body pick -> right to that pose (joint space) -> left tilts the bottle and feeds the
  cap in along the right axis with closed-loop axis + rim alignment (0.2 deg / 0.5 mm) -> right closes (pads 12 mm past
  the rim: fingers 0.765) -> joint5 +210 deg while the left backs the bottle off by the thread lead -> left pulls away.
  Cap torque 0.15 N m: cap 200 deg, released, 60 mm off = CAP OFF (`roll_B.mp4`). 0.40 N m: the left arm gives way (up
  to 16 mm) and the bottle turns with the cap (`roll_A.mp4`). Page https://claude.ai/artifact/1TUoM2Yt2p3Zzwy8jFp8Ws.
- 2026-11-06: two-arm roll now opens HAND-TIGHT caps (0.40-0.60 N m). Diagnosis (`probe_bimanual_roll.py` logs the spin
  of right hand / cap / bottle / left hand about the roll axis, the bottle's slide in the left hand and the cap + pad tips
  in the right hand frame): at 0.40 the RIGHT PADS slipped on the cap, the left hold was fine (bottle -0.3 deg while the
  hand turned 30). Cause: the right close pushes the bottle around inside the left two-pad pinch (9-30 mm, 3-50 deg of
  pivot), leaving it tilted off the roll axis or pushed deeper so the pad tips ride on the tamper band (part of the
  bottle) -> pads slip; once slipping the cap rolls sideways between the flat pads (up to 33 mm off axis). Did NOT help:
  left translation compliance (--comply), a harder close (cmd 1.0 pops the 9.5 mm cap out), re-grasping toward the ideal
  pose (pushes the cap out of the right pads), other joint5 starts. Fix (now defaults): right closes fast to 0.70 then
  slowly (30 ticks) to 0.79; LEFT RE-GRASPS where the bottle now is (only if the right holds the cap); GRIP CHECK (bottle
  <= 2 deg off the roll axis, pad tips 2.5-8 mm above the rim, both hands holding), else right reopens to 0.70, left
  re-aligns, retry (up to 4); roll until the cap is free (up to 300 deg; pads slip ~15 % at 0.50, ~30 % at 0.60).
  Results: 0.40 at (0.48, 0.12) 1st try, (0.46, 0.13) and (0.47, 0.10) 2nd try, 0.50 and 0.60 at (0.48, 0.12), 0.60 at
  (0.46, 0.13): all CAP OFF (7/7 runs with a good pick). Left pick MISSES at (0.49, 0.14) and (0.50, 0.10).
  Videos `analysis/roll_final40.mp4`, `analysis/roll_final60xyA.mp4` on the page (v3).
- 2026-11-06 night: user: "the 51 deg roll is too risky, arms too close" -> lay it flat; then "the left arm should hold the LOWER
  end", "by flat I meant you can tilt and open", and finally the RIGHT HAND SHOULD COME IN SIDEWAYS (level) and twist in strokes.
  Findings on the way:
  - every earlier run's closest arm pair was the LEFT WRIST (arm_l_link7) vs the right gripper (probe_bimanual_roll.py now logs
    the body pair): 4 mm in the 51 deg pose. probe_flat_search.py scored body ORIGINS (165 mm) -> replaced by
    probe_meet_search.py (surface gap, --spin; probe_bimanual_roll.py has --spin). flat_B11 failure: the right close pushed the
    cap 15 mm sideways and the bottle slid out of the left fingertips (closing axes 27 deg apart).
  - low left grasp (grip_h 0.05) is out of REACH at x 0.48 (elbow straight; not table, limits, self-collision or the j3 lock:
    probe_low_grasp_reach.py); at x 0.38 it picks 4/4 (lowpick_x0.38_0.05.mp4).
  - SIDE OPEN: analysis/probe_side_open.py (left base grasp, lift 3 cm, closed-loop LEVEL; right level side pinch + strokes about
    the cap axis). Fixes, in order: pinch from 0.5 open, not fully open (URDF linkage FK, Sonnet sub-agent: the pads slide 26 mm
    forward from open to the cap, 6 mm from 0.5); pad centre = tip-link midpoint + 30.3 mm + the slide still to come (pad_off());
    closed-loop centring before every pinch; never twist an empty hand (re-pinch up to 3x); PARK the right hand first (at its
    yaml pose it hangs over a bottle at x 0.32-0.34: the tipped cap jammed under it and was dragged 13 mm up the thread);
    re-grip by backing out, rising 6 cm and returning in joint space to a recorded high pose (a direct joint move swept
    through the cap and screwed it back 28 deg); slow strokes (10 deg/s). Result side_open_l.mp4: CAP RELEASED after 227 deg
    in 11 x 45 deg strokes, bottle -0.1 deg, arms >= 77 mm apart -- but at release the cap squirted up out of the pads to the
    60 mm joint limit and fell back. Gentler squeeze (r_close 0.775) turns 29-41 deg per stroke early, stalls later when the
    arm's circle tracking drifts 8-12 mm -> closed-loop circle tracking (--track_gain) being tested.
- 2026-11-06 night, CAP OFF with the side pinch (side_open_p.mp4): the fix was PAD HEIGHT. The cap is 11 mm tall, the pad 26 mm
  wide (vertical when the hand is level); with the pad edge 6 mm above the rim only 5 mm of pad touched the cap, at its top
  corner (weak grip, upward squeeze -> the cap squirted out at release). Now --pad_clear 1.5 mm: at half-closure (0.70, not yet
  touching) the lowest pad point is measured against the rim and the hand re-set, then the final squeeze. Run: cap 20/35/37/30/
  22/45/7/45 deg per 45 deg stroke, released in stroke 8 (236 deg), lifted off in the right hand; bottle +0.1 deg; closest arm
  gap 101 mm (left wrist / right finger). Stroke = the hand's actual grasp pose rotated rigidly about the measured cap axis
  (IK lag 1-9 mm); per-tick model-based re-targeting fought the cap (run n) and is gone. Repeats at other spots: see below.
- 2026-11-06 night: repeats CAP OFF 3/3: (0.40, 0.10) 6 strokes / 212 deg (first pinch nudged the bottle 10 deg: the left base
  grip was looser, fingers 0.49), (0.36, 0.14) 7 strokes / 228 deg. probe_side_open.py defaults now = the recipe (speed 10,
  bottle kept in the air, 8 strokes). Next: CaP collector for this motion (programs/bottle_open_flat_v0.py is the OLD flat
  plan, to be replaced).
- 2026-11-06 night, user: "collect 5 demos, upload as open_bottle_replay, same format as before, replayable on the real robot".
  `collect_side_open.py` = the probe recipe with the standard recorder (state 22 / action 16 at 15 Hz, wrist L/R + head (+ observer)
  videos, obj/cap/screw/tcp/phase/arm_clearance arrays, meta.json with bottle xy/yaw, torque, strokes). Set
  data_local/sim_demos/open_bottle_replay: 5 OK / 7 attempts (71 %): fails = NO_GRIP and NOT_RELEASED, both with the pad edge 0-5 mm
  BELOW the rim after the squeeze (the squeeze pulls the hand down 1-6 mm, pose-dependent) -> pads on the tamper band. Fix in the
  collector (v2 set, seed 1): pad_clear 2.5 + re-measure after the squeeze, re-open/raise/re-squeeze if < 0.5 mm. Export:
  export_robotis_mcap.py (sim_layout now knows bottle meta) + make_replay_upload.py (first_frames.png, README card, HF upload).
- 2026-11-06 late: padiredd/open_bottle_replay UPLOADED (private; 5 demos of set open_bottle_replay, 246 MB, 108 files; MCAP checked
  with real2sim/tasks/rod_pick/real_demos/extract_joint_states.py: 25-joint states at 100 Hz, 4 cams at 30 fps). v2 set (re-squeeze fix):
  5 OK / 8 (62 %): PICK_FAILED 1, ARMS_TOO_CLOSE 1 (cap off, 3.3 cm), NO_GRIP 1 (right hand ran into the left gripper); no better
  than v1, so v1 stays on HF. Combined 10/15 = 67 % over random spots in the 4 x 4 cm box. Remaining failure modes: the right hand
  hitting the left gripper on the way in (2/15), left pick miss (1/15), arm gap < 5 cm (1/15), pads on the band (2/15, v1 only).
- 2026-11-07, user: TOP-DOWN version. Changes asked: left pick unchanged; the right comes TOP-DOWN (perpendicular to the cap
  top) instead of sideways; the bottle is held tilted in a random 15 deg cone (a hand-held bottle is never straight); the cap
  releases after 170-210 deg (randomised per demo, ~180 on the real cap); after the release the cap still climbs 2-3 mm, so
  keep turning a short tail (0-15 deg, randomised) while rising 3 mm before the lift. 5 demos -> HF, MCAP replay layout.
  - Reach maps (`probe_right_yaw_map.py`, the left at the LOW grasp this time, logs bottle_cap_yaw_low*): a downward right
    hand can turn 250-280 deg about the vertical at x 0.36-0.44, y -0.04..-0.12, rim 0.23-0.33 above the table when the left is
    parked, but only ~120-130 deg (yaw +20..+150 in the map's convention = closing-axis azimuth 110..240) with the left arm
    holding the base there; at y 0 or on the robot's left there is no top-down twist at all (20 deg). So after the lift the LEFT
    CARRIES the bottle to a station on the right and the right works there.
  - `analysis/probe_top_open.py`: left pick (unchanged) -> lift -> carry to --station -> closed-loop tilt to the target axis
    (pivot at the grasp) -> right comes down the bottle axis (hand_top: approach = -axis, closing axis at azimuth --psi0),
    pad TIPS --pad_clear above the rim (tip extent measured on the open hand + linkage slide, corrected at half-closure),
    squeeze, rigid 45 deg stroke about the bottle axis rising with the thread, re-grip = up the axis + joint-space return to
    the recorded pose above the cap; release angle --release_deg; tail turn + slow lift along the axis. --scan (per-azimuth
    sweep) is path-dependent and misled (the IK winds up after unreachable azimuths): use the reach map instead.
  - Station (0.42, -0.08, 0.10) / psi 60: arm at its reach limit, stroke tracking lag 9-13 mm, pads slipped (cap 0-28 deg per
    45 deg stroke; the one stroke with 3 mm lag turned 44). Station (0.37, -0.08, 0.08) / psi 150 (inside the 120 deg window):
    CAP OFF in 5 strokes (44/44/36/39/45, lag 1-2 mm, arms >= 106 mm) = top_a.mp4 (page v10). 15 deg tilt toward -y (right
    arm's side), station (0.36, -0.08, 0.14): CAP OFF in 7 strokes (15/15/22/43/44/44/40) = top_d.mp4. 15 deg tilt toward +y
    (left arm's side): the LEFT runs out of reach (IK miss 25-83 mm, bottle drifts 5 cm; shifting the station toward +y made it
    worse) and the right then cannot reach the cap -> testing tilt-before-carry (--tilt_first) + joint-limit report.
  - `collect_top_open.py` (new collector, same recorder/arrays/meta as collect_side_open.py + release_deg, tail_deg, tilt_deg,
    tilt_az_deg, tilt_deg_achieved, station_xyh, station_used_xyz, psi0_deg); `export_robotis_mcap.py` sim_layout passes the new
    fields; `make_replay_upload.py --recipe top` writes the matching card (tilt + release columns).
- 2026-11-07 evening, after the first real-robot replay of padiredd/open_bottle_topdown_replay (user): (1) "do not overdo" the
  twist: the hand turned 233-284 deg while gripping (5-6 full 45 deg strokes + tail) for a 170-210 deg release, because the
  stroke always finished its 45 deg. `collect_top_open.py` now ends the stroke the tick the cap reaches the release angle, then
  only the 0-15 deg tail; meta.json gains `hand_strokes_deg` and `hand_turn_deg`. (2) the real cap did not turn at close 0.79
  (sim fingers stop at 0.765 on the cap = ~0.025 of squeeze). Sim test `--r_close 1.0`: NO_GRIP 2/2 (physics blew up once,
  then the squeeze dragged the pads 4-7 mm down onto the band). So the sim keeps 0.79 and only the exported leader command
  is harder: `export_robotis_mcap.py --r_grip_remap 0.70 0.79 1.0` (right gripper values above 0.70 stretched so 0.79 -> 1.0;
  /joint_states unchanged); `make_replay_upload.py --r_grip_remap` passes it and notes it on the card. (3) user photo
  data_local/bottle_cap_photos/placement_2026-11-07/placement.jpg: bottle just in front of the left gripper's start pose
  (~x 0.55, y 0.18). Test `--area 0.54 0.56 0.17 0.19`: PICK_FAILED 2/2 (the low base grasp knocks the bottle over: out of
  the left's reach), so that spot needs a new left pick; the v2 set (open_bottle_topdown_v2) keeps the old area.
- 2026-11-07 ~20:00 MST: v2 sets (stop-at-release) open_bottle_topdown_v2 / _v2_b (+ _v2_c running). New finding: a SLIPPED stroke
  still turns the hand the full 45 deg, and the real robot (harder grip) would turn the cap with it -> pick demos by the extra
  hand turn (hand_turn_deg - cap_turn_deg): 10/16/28 deg good, 50-114 deg not. Merged set open_bottle_topdown_v2_upload
  (v2_b then v2); its episodes 0, 1, 4 UPLOADED PUBLIC padiredd/open_bottle_topdown_replay_v2 (3 demos, hand 218/230/244 deg,
  cap 207/214/216, right leader close 1.0 via --r_grip_remap 0.70 0.79 1.0; checked in the MCAP: right max 1.000, left 0.790).
  Rest to be added from _v2_c and the remaining v2 attempts.
- 2026-11-07 later: all three v2 collectors done (v2 5/8, v2_b 3/5, v2_c 5/5 = 13 OK). Good by extra hand turn (<= 28 deg): v2_b 0, 1;
  v2 1, 4; v2_c 0 (8 others over-turn 50-134 deg). Re-merged v2_b + v2 + v2_c into open_bottle_topdown_v2_upload (episodes 0 1 4 7 8)
  -> padiredd/open_bottle_topdown_replay_v2 now 5 demos (folders 0-2 unchanged, 3-4 new), public, right leader close 1.0 checked.
- 2026-11-07 night, bottle IN FRONT of the left gripper (user photo, ~0.55 0.18; user: "work on it quickly", "do not take short cuts"):
  `analysis/probe_front_pick_reach.py` = reach map of the open left hand at the grasp pose over approach azimuth (direction the hand
  moves: -90 = -y = the original pick, 0 = +x = from the robot's side) x tilt (0-45) x pad height (5-14 cm), 96 poses (run in 4 batches
  of 24: 96 envs with wrist cameras exhaust the GPU render descriptors and hang). Result at (0.55, 0.18): az -120/-90 unreachable 0/32;
  az -60 only at tilt >= 30 and h >= 11 cm; az -30 and 0 reachable at tilt 30-45 for ALL heights incl. 5 cm; az +30 at tilt 45.
  `collect_top_open.py`: new --l_az (default -90 = old pick), and a second bottle area --front_area x0 x1 y0 y1 with --front_l_az /
  --front_l_tilt used for the first --front_n successes (then --area, old pick); meta.json gains "pick" {spot, l_az_deg, l_tilt_deg, area}.
  Full pick+carry+open tests at the front spot (--front_area 0.53 0.57 0.16 0.20): az 0 tilt 30 -> pick HELD 3/3 but the CARRY to the
  station diverges (left IK miss 330-720 mm, bottle 0.6 m up) -> NO_GRIP 3/3; az 0 tilt 45 -> pick HELD, carry OK (2-10 mm), cap OFF
  192 deg but ARMS_TOO_CLOSE 3.6 cm (left wrist under the right finger at the pinch: the forward-pointing hand puts the left wrist
  beneath the cap); az -30 tilt 45 under test (swings the left forearm to the left side).
- 2026-11-07 ~22:00 MST, front spot continued: pinch azimuth --psi0 210/240 (fingers away from the left wrist) = 1/6 each, gaps still
  1.5-4.5 cm; also PICK_FAILED 3/6 at x 0.532-0.549 (bottle knocked flat, fingers closed on nothing) while every pick at x >= 0.549 held
  -> front area is x 0.55-0.575, y 0.16-0.20 (the photo spot). FIX = --front_spin_to -90 (default): after the carry the grasp is spun
  -60 deg about the bottle's vertical axis (pivot = grasp point, 10 deg steps, re-centre) so the hand approaches along -90 like the
  original pick, i.e. the station geometry that is known to work; the hand lands at -90 with < 1 mm IK miss every time. With tilt 45 the
  wrist is still high (gap 2.2 cm); with tilt 30 (carry no longer diverges at az -30) gaps 9.1 / 4.8 / 10.2 cm = like the old set.
  User: "go with tilt 30, collect and upload v3". Defaults now --front_l_az -30 --front_l_tilt 30 --front_spin_to -90; new left phase
  tag "spin" (appended, old indices unchanged). v3 collection: open_bottle_topdown_v3_a (seed 30, GPU 4) / _b (seed 31, GPU 5), 6
  successes each = 3 front then 3 side; upload = 3 front + 2 side with the smallest hand_turn - cap_turn, card shows the pick per demo.
- 2026-11-07 ~23:05 MST: v3 DONE. Collections open_bottle_topdown_v3_a (seed 30: 6 OK / 9) + _b (seed 31: 6 OK / 7) = 12 OK (6 front, 6 side);
  front picks held 6/7 at x >= 0.55, all front arm gaps 5.9-9.6 cm (spin fix works). Merged -> open_bottle_topdown_v3_upload (a then b).
  Slipping still frequent: 5/12 demos had hand - cap >= 65 deg (up to 313). Chosen by smallest excess: front b1 / a0 / a1 (28 / 38 / 47 deg,
  hand 226 / 258 / 236) + side b4 / a5 (18 / 46, hand 225 / 243); a3 rejected (hand 167 only: its first pinch nudged the cap 25 deg, which
  the real cap would not do). export_robotis_mcap.py sim_layout now passes hand_turn_deg / hand_strokes_deg / pick into episode_info.json;
  card explains the front pick + spin. UPLOADED PUBLIC padiredd/open_bottle_topdown_replay_v3 (5 demos, folders 0-2 front, 3-4 side,
  --r_grip_remap 0.70 0.79 1.0; MCAP check right max 1.000 / left 0.790 in all 5). Video page updated (v1 / v3 switch).
- 2026-11-08 v4 (user: bottle leans a random 0-15 deg CONE like a real hand-held bottle (photo data_local/bottle_cap_photos/tilt_2026-11-08);
  right comes down perpendicular to the cap; EXACTLY up to three 50 deg strokes; release 140-160 deg; in some episodes the cap FALLS
  (while the hand is up at its return pose, or slipping out during a stroke) and the robot must pick it up; goal = cap in the right
  hand, bottle in the left; user will verify and collect). `analysis/probe_tilt_cone_reach.py` (both hands static at the station,
  lean 15 deg in 8 directions, 3 stations): the LEFT reaches every direction (<= 1.7 mm), the RIGHT misses 43-80 mm (shoulder joint2
  at its limit) when the top leans toward azimuth 45-90 (the robot's left) -> v4 default --tilt_az_range 120 390 (mod 360 = the cone
  minus 30-120). `collect_open_v4.py` (copy of the v3 collector): defaults --stroke 50 --max_strokes 3 --release_range 140 160, no tail;
  free cap `cap_free` (lyte_assets.cap_cfg, parked on the floor behind the robot at --cap_park); a fall = CAP link hidden (UsdGeom
  visibility) + retracted into the bottle (screw.ScrewModel.retract, lift limit widened to -0.10 at start-up) and the free cap placed at
  its pose with a pop velocity (--pop 0.25 m/s): mode "stroke" = sideways out between the finger tips at the release tick, mode "up" =
  after the last stroke the hand lets go, returns to its pose above the cap, then the cap pops up/forward; mode "hold" = lifted off in
  the hand. Then settle_cap (on the table and inside x 0.28-0.62?) -> left carries the bottle --clear_move (+10 cm y, +8 cm z) ->
  right top-down pick of the cap (hand_top(--pick_psi 150, vertical), pad tips --pick_clear_mm 4 above the table, retry at +90) ->
  lift 10 cm -> OK when fingers < 0.785 and the cap is > 5 cm up. New arrays cap_free_pose / fall, meta "fall" {mode, fell, tick,
  cap_land_xyz_axz, pick_tries}, left tag "clear", right tags pop/clear_wait/to_cap/pick/lift_pick (appended). --fall_probs
  0.34 0.33 0.33 draws the outcome per episode; --fall_mode forces one (tests).
- 2026-11-08 v4 tests (--fall_mode stroke / up, side spot, lean 225-315): (1) with EXACTLY three 50 deg strokes the sim pads' slip
  (cap 50 / 86 / 127 deg after 3 strokes) never reached a 140-160 release -> the cap is now COUPLED to the hand during a stroke
  (screw.force_turn, default; --no_couple restores the old behaviour): a 50 deg stroke turns the cap 50 deg, as a firmly held real cap.
  (2) release 151 / 155 -> NOT_RELEASED after 150 deg of turning, as expected -> default --release_range 140 149 (user asked 140-160;
  > 150 cannot release in 3 x 50). (3) stroke-fall: pop 0.25 m/s flung the cap 25 cm, it landed ON EDGE, both picks missed ->
  gentle pop (0.125 m/s), settle up to 3 x 2 s, CAP_ON_EDGE = failed attempt. (4) up-fall: 0.25 m/s up + 0.12 sideways -> the cap
  sat back on the mouth (lean 2.6 deg) -> now 0.3 up + --pop 0.5 horizontal toward the right/front so it clears the neck. Cap turn
  frozen at the fall (the retracted link spins freely after it).
- 2026-11-08 ~03:50 MST v4 tests round 3: lift lower limit widened only at the swap (a released cap slid 10 cm into the bottle before
  the swap -> free cap spawned inside the neck, CAP_LOST); stroke-fall offset 45 mm at rim height (40 mm touched the finish collider
  -> launched 3 m); up-pop toward -y +- 30 deg. Results: up 2/2 (leans toward 199 / 148 fine), hold 1/1, stroke 1/4: the cap fell +
  was picked every time but BOTTLE_DROPPED 2x = the right hand still closed round the neck while the left carried the bottle clear
  -> open + back up before the clear; CAP_ON_EDGE 1x (hollow cap balanced on its edge: failed attempt). Final mixed runs
  (seeds 50 / 51, full cone, random outcomes) for the hand-over.
- 2026-11-08 ~04:20 MST v4 READY for the user to verify + collect. Final mixed runs (seeds 50 / 51, full cone, random outcomes): 6 OK / 9
  attempts (hold 2/4: 2 CAP_DROPPED = pad tips only 0.2-0.5 mm above the rim at the last pinch, the cap slid out during the lift-off;
  up 1/1; stroke 3/4: 1 CAP_LOST outside the reach box). Across all v4 rounds after the fixes: up 5/5, stroke 4/8 (CAP_ON_EDGE 1,
  CAP_LOST 1, BOTTLE_DROPPED 2 before the let-go fix), hold 3/5. Preview clips on the video page (v4 preview set). Test sets
  test_v4_* in data_local/sim_demos can be deleted (docker exec, root-owned). Hand-over command (two GPUs, 3 demos each):
    docker exec -e CUDA_VISIBLE_DEVICES=4 -e PYTHONUNBUFFERED=1 cyclo_lab /isaac-sim/python.sh real2sim/tasks/bottle_cap/collect_open_v4.py \
      --name open_bottle_v4_a --seed 60 --episodes 3 --max_attempts 8 --observer      (GPU 5: _b, seed 61)
  then merge_sets.py -> make_replay_upload.py --recipe v4 --r_grip_remap 0.70 0.79 1.0 --public --episodes <5 chosen>.
  (--front_area 0.55 0.575 0.16 0.20 --front_n 3 puts the bottle in front of the left hand for the first 3 successes, as in v3.)
- 2026-11-08 ~05:10 MST, user: "cap should fall off directly from the bottle, physics like the real world; fall in different places" ->
  REAL-PHYSICS FALL: no pop velocity, no offset. After the release the pinch lifts the loose cap clear of the thread (mode up:
  --drop_h_up 3-5 cm straight; mode stroke: finishes the interrupted stroke's rotation within the 50 deg while lifting
  --drop_h_stroke 0.5-2 cm), the free cap takes the link's exact pose + velocity (cap link hidden + its collider disabled via
  UsdPhysics.CollisionAPI collisionEnabled, no retract), the pads open and the cap drops onto the leaning bottle's mouth/shoulder
  and tumbles off. Landing spot = physics (lean, drop height, pinch azimuth --psi0_range 150-200 drawn per episode). If it stays
  on the bottle (<= 8 cm from the mouth) the right picks it from there (pick_from_mouth), else from the table. Test (seed 44):
  drops land 31-85 cm from the mouth in different directions; 2/6 bounced off the NEAR table edge (station x 0.36 = 8.5 cm from
  the edge) -> --station default 0.40 -0.08 0.14; psi0 130 put the right fingers 2-3 cm from the left wrist -> 150-200.
  NOT_RELEASED still happens when the pinch retries turn the cap back (sim quirk; failed attempt only).
  1000-EPISODE RUN launched 2026-11-08 ~05:15 MST: v4_1000/launch.sh (6 workers: 3 per GPU on 4 and 5, 167 successes each,
  seeds 1001-1006, --dr_visual = ablation visual DR: table/backdrop/block colour/DR2 room lights/spot lights, bottle look fixed, no
  gripper-cmd randomization, no observer cam), parts openbottle_v4_p001-p006 -> v4_1000/convert.sh (rolling LeRobot, 3 cams 240x240,
  TASK env added to region10k/convert_rolling_v3.sh) -> open-bottle-v4-visual-dr-3cam -> v4_1000/pipeline.sh trains
  dp-openbottle-v4-visual-dr on lab225 (frozen ablation recipe via train/make_config.py) + HF upload. status: v4_1000/status.sh.
- 2026-11-08 05:22 MST RELAUNCH of the 1000 run: first attempts of the 6 workers = 2 OK, 1 NO_GRIP, 3 CAP_LOST: the dropped cap landed on
  the bottle shoulder, bounced, landed on its edge and ROLLED off the near table edge onto the floor (1.1 m). Changes: station height
  0.10 (was 0.14), --drop_h_up 2-4 cm (was 3-5), the let-go opens the pads over 15 ticks (was 6: the fast open flicked the cap at
  ~0.2 m/s). Visual DR confirmed in the head cam (photo backdrop, table colour, lights). Parts p001-p006 wiped and restarted.
- 2026-11-08 ~06:15 MST RELAUNCH 3 (v4_1000/relaunch3.sh): run 2 gave 9 OK / 21 attempts (43 %): CAP_PICK_FAILED 4 = a false miss in
  pick_from_mouth (rise measured from the mouth, a cap picked off the SHOULDER read 47 mm) -> rise now = the cap's own rise;
  CAP_LOST 3 = the dropped cap landed on its edge and ROLLED 0.8-1.1 m off the near table edge. Far-station probe (h 0.10): x 0.44
  reachable for all leans but "top toward 0"; x 0.48/0.52 lose the left's reach -> station stays 0.40 (full cone minus 30-120);
  the roll is fixed physically instead: free cap angular damping 4.0 + linear 0.5 (--cap_ang_damping / --cap_lin_damping; a real
  knurled cap topples within a few cm). p002-p006 killed with their successes kept (logs marked done), dead p001 dropped, new
  workers p001 + p007-p011 (seeds 1001, 1007-1011, 166 successes each), run_all restarted with NPARTS=11.
- 2026-11-08 ~06:50 MST RELAUNCH 4 (v4_1000/relaunch4.sh): run 3 new workers 14 OK / 20 (70 %), floor loss 1/12 drops (damping works),
  table landings spread (x 0.30-0.42, y -0.23..+0.12) BUT 7/12 dropped caps settled back ON THE MOUTH (slow open + 2-4 cm drop on a
  near-upright bottle) and the pick from the bottle knocked one to the floor -> shed_cap(): a loose cap still on the bottle makes the
  left tip the bottle a further --shed_deg 15 (max 32) toward the robot's right so it slides off, then the table pick (mouth pick
  only if it still clings). THROUGHPUT: 3 workers/GPU share the render budget -> ~40 attempts/h on the two GPUs, ~28 OK/h -> 1000
  takes ~35 h (not the 12 h estimated); the user may prefer to stop at 500. Parts p012-p017 (seeds 1012-1017, 163 each) + the kept
  successes of p001-p011; run_all restarted with NPARTS=17. Other failure modes left as failed attempts: table pick on the robot's
  left side near the edge (right arm reach), NO_GRIP, ARMS_TOO_CLOSE, CAP_ON_EDGE.
- 2026-11-08 ~07:20 MST RELAUNCH 5 (v4_1000/relaunch5.sh): run 4 new workers 7 OK / 18: shed-tilt works (5/7 clinging caps slid off and
  were picked) but NO_GRIP 4 (right IK miss 100-190 mm at the pinch = yaw-window edge at psi0 up to 200, plus one physics blow-up
  with the bottle knocked flat) and CAP_PICK_FAILED 3 (table picks closing above caps that slid far, x > 0.5 / y > 0.1; one mouth
  pick knocked the cap to the table and gave up). Changes: --psi0_range 150-185, --cap_lin_damping 1.5 (caps stop nearer the
  bottle), a failed mouth pick re-settles and picks from the table. Parts p018-p023 (seeds 1018-1023, 160 each), earlier
  successes kept (p001-p017), run_all NPARTS=23. Runs 3+4 combined 55 % -> ~22-28 OK/h -> 1000 in ~35-45 h on GPUs 4+5.
- 2026-11-08 ~08:00 MST RELAUNCH 6 (v4_1000/relaunch6.sh): run 5 = 16 OK / 25 (64 %) but the cap LINEAR damping 1.5 also damps sliding:
  dropped caps stuck to the leaning mouth even after the shed-tilt (16 "still on the bottle" vs 2 table landings) -> most fall
  episodes ended as "picked off the bottle", not "fell to the table" as the user wants. --cap_lin_damping back to 0.5 (angular 4.0
  kept). Parts p024-p029 (seeds 1024-1029, 157 each), successes of p001-p023 kept (47), run_all NPARTS=29.
- 2026-11-08 ~08:50 MST RELAUNCH 7 (v4_1000/relaunch7.sh): run 6 = 15 OK / 31 (48 %); drops: 25 "still on the bottle" vs 5 table landings
  even with 16 shed-tilts -> PHYSICS: a cap let go on the axis drops back onto the neck and RE-SEATS its skirt round the finish, so
  no lean can shed it. Fix: in mode "up" the pinch now lets go at a random point (tick 6-21 of 40) of the hand's lateral swing to
  the return pose, so the cap drifts off-axis, misses the mouth and lands beside the bottle at varying spots; mode "stroke" lets go
  on the axis (the cap re-seats loose -> picked off the bottle, also real). Shed-tilt off (--shed_deg 0; it also pushed caps off the
  right side). Parts p030-p035 (seeds 1030-1035, 156 each), successes of p001-p029 kept (62), run_all NPARTS=35.
- 2026-11-08 ~09:35 MST RELAUNCH 8 = FINAL for the night (v4_1000/relaunch8.sh): run 7 (let go during the swing) = 12 OK / 33 (36 %):
  the up-mode caps DO land on the table (3/7, varied y) but ~35 cm forward (x 0.53-0.57) where the right's top-down pick is
  marginal (CAP_PICK_FAILED 3), 2 on edge, 2 lost; NO_GRIP 5 / ARMS_TOO_CLOSE 4 also up. Stopped tuning: back to the run-3
  physics (on-axis let-go in both modes, 70 % in run 3; loose cap mostly re-seats on the neck and is picked off the bottle, ~1/4
  fall to the table), kept: rolling resistance 4.0 / 0.5, psi0 150-185, mouth-pick fallback, shed off. The swing let-go stays as
  --letgo_swing for the user to choose. Parts p036-p041 (seeds 1036-1041, 154 each), successes of p001-p035 kept (74), NPARTS=41.
  Yield so far 74 OK / 152 attempts over all runs (mixed configurations); at ~45-50 % and ~40 attempts/h -> ~20 OK/h.

- 2026-11-08 ~20:10 UTC (user: "once it reached 200 demos, put it to train and keep collecting until 1000"):
  - FIX: parts p012/p014/p028 finished with 0 successes (no index.json), so convert_rolling_v3.sh retried them every minute
    and run_all would never reach the 1000 merge/training. convert_rolling_v3.sh now marks such parts `logs/pNNN.empty`
    (backup convert_rolling_v3.sh.bak_20261108); v4_1000/convert.sh counts .done + .empty. run_all restarted (NPARTS=41).
  - v4_1000/train200.sh (log data_local/lerobot/bottle_snap200/train200.log): waits for 200 successes, snap200.py takes
    exactly 200 (converted finished parts + round-robin from the running parts' index.json copies, symlinks only),
    converts + merges -> open-bottle-v4-visual-dr-200-3cam, then pipeline200.sh trains dp-openbottle-v4-visual-dr-200 on
    lab225 (same frozen recipe, config train/dp-openbottle-v4-visual-dr-200.json), HF upload + sha256 check, lab225 cleanup.
    Collection continues untouched; the 1000 run (dp-openbottle-v4-visual-dr) still trains automatically via run_all.
- 2026-11-09 01:01 UTC: collection PAUSED by the user (GPUs 4/5 to the cup 10k run): v4_1000/pause.sh, 300 successes kept
  (p036-p041 marked done, converting alone). Resume: launch.sh GPUS="4 5" WORKERS_PER_GPU=3 PART0=41 EPS=<n> EXTRA="--station 0.40 -0.08 0.10",
  then NPARTS=47 run_all.sh (merge + 1000 training).
- 2026-11-09 06:37 UTC (user: upload to HF): v4_1000/upload_all.sh merged the 300 (open-bottle-v4-visual-dr-300-3cam, 384,495 frames, 3.6 GB) and uploaded PUBLIC padiredd/Open_bottle_v4_300 + Open_bottle_v4_200 (hash-verified) + Open_bottle_v4_300_raw (1,579 files, 18.2 GB, VERIFIED). Nothing deleted locally.
