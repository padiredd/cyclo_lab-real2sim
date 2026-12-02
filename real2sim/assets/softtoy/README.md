# Panda plush (soft toy) asset

Started 2026-11-19 from the user's 2 photos (Google Drive HEIC, originals in `data_local/softtoy_photos/raw/`, converted
copies `data_local/softtoy_photos/img1.jpg` = front, `img2.jpg` = back; `*_small.jpg` = 900 x 1200). A small sitting
panda plush: white head with black eye patches, embroidered eyes and nose, black ears, arms, legs and shoulder band,
white belly and back, small white tail. **No dimensions were given: every size is read off the photos (see below).**

Two versions, same shape and looks (`data_local/softtoy_assets/`, + `textures/`):

| file | physics | spawn with | use |
|---|---|---|---|
| `panda_plush_deformable.usda` | **PhysX FEM soft body: squashes where the gripper closes, springs back** | `softtoy_deformable_cfg()` (Isaac Lab `DeformableObject`) | the default for the soft toy; needs 120 Hz physics and `replicate_physics = False` |
| `panda_plush.usda` | one rigid body with soft contact (the pads sink in, the shape never changes) | `softtoy_cfg()` (`RigidObject`) | cheap and robust; no visible squash |

## Files

| File | What |
|---|---|
| `softtoy_geometry.py` | the shape: parts as signed distance functions, smooth union, surface nets mesh (1 mm grid), look groups, collider point sets. numpy only; `python softtoy_geometry.py` prints the numbers |
| `softtoy_textures.py` | `fur_white.png`, `fur_black.png` (tileable plush noise), `face.png` (eye patches, eyes, nose). numpy + PIL only |
| `build_softtoy_usd.py` | writes the USD (uses `objects/build_usd.py` helpers) and the textures |
| `softtoy_assets.py` | `softtoy_cfg(xy, yaw_deg, z)` -> `RigidObjectCfg`; `HEAD_CENTRE`, `HEAD_WIDTH` for grasp targets |
| `preview_softtoy.py` | photo-vs-sim sheet, settle check, head and body grasp tests with the left arm (videos); `--deformable` = the soft body (adds the squash numbers and a close-up camera) |
| `probe_deformable.py` | the soft body alone on a ground plane: settling over time, `--squeeze` = two kinematic pads pressed into the head; `--dt --iters --res --youngs` override the settings (used to tune them) |

Build / preview (repo root):
```
docker exec cyclo_lab bash -c 'cd /workspace/cyclo_lab && /isaac-sim/python.sh real2sim/assets/softtoy/build_softtoy_usd.py deformable'
docker exec cyclo_lab bash -c 'cd /workspace/cyclo_lab && /isaac-sim/python.sh real2sim/assets/softtoy/build_softtoy_usd.py'   # rigid
real2sim/run.sh --gpu 4 --name softtoy_preview_deformable real2sim/assets/softtoy/preview_softtoy.py --deformable   # ~12 min
real2sim/run.sh --gpu 4 --name softtoy_preview real2sim/assets/softtoy/preview_softtoy.py
```
Outputs: `data_local/outputs/real2sim/assets/softtoy/` (`softtoy_preview[_deformable].png`,
`softtoy_grasp_{head,body}[_deformable].mp4` + `_strip.png`).

## Geometry

Asset frame: x = front (the face looks along +x), y = the toy's left, z up, origin = the floor under the body's centre.
`softtoy_cfg` defaults to yaw 180 (face toward the robot) and z = table top + 1 mm.

| | Value | Source |
|---|---|---|
| Height | 123 mm to the top of the ears (head top 122 mm) | photo estimate |
| Head | 52 mm wide, 46 mm front-to-back, 50 mm tall, centre 97 mm up; muzzle sticks out 5 mm, 30 mm wide | photo estimate |
| Footprint | 94 mm across the feet, 76 mm front to back (feet to tail) | photo estimate |
| Ears | flat discs 19 x 18 x 7 mm, on the upper back sides of the head, leaning out 45 deg | photos |
| Arms | capsules r 10 mm, shoulders (5, +-23, 66) to paws on the table (23, +-25, 10) | photos |
| Legs | capsules r 14 mm, hips (-4, +-19, 16) to feet (25, +-33, 14), sticking forward and out | photos |
| Colours | black: ears, arms, legs, the body above 53-57 mm (shoulder band, lower at the front); white: the rest | photos |
| Face | eye patches 8 x 16 mm at +-14.5 mm, leaning in at the top 16 deg, white ring + black pupil; nose 15 x 8 mm, two lobes | face close-up in img1 |

How the size was estimated: the keyboard behind the toy gives the scale (arrow-key pitch 19.05 mm = 292 px at full
resolution, 26 mm-equivalent lens, f = 4291 px), and the table plane through the key rows gives the toy's distance.
Two ways of fitting the plane disagree (camera pitch 36 vs 48 deg), so the sizes are good to about +-20 %.
**To correct it: measure the height (table to ear tops) and set `SCALE = measured_mm / 123.2` in `softtoy_geometry.py`,
or change single parts in `PARTS`, then rebuild.**

Mesh: smooth union of 11 parts (blend radii 2-8 mm), cut flat at the floor, surface nets on a 1 mm grid with vertices
projected onto the surface: 41k vertices, 82k triangles, split into 3 meshes by look (black / white / face). The face mesh
(front of the head + muzzle) uses a planar front projection onto `face.png` (68 x 68 mm, 15 px/mm); black and white use
box-mapped plush noise (20 mm tiles). Roughness 0.92.

## Physics: soft body (`panda_plush_deformable.usda`)

PhysX FEM soft body through the legacy `PhysxDeformableBodyAPI` (deprecated in Isaac Sim 5.1 but the one Isaac Lab's
`DeformableObject` uses). It must be ONE mesh: the black / white / face looks are GeomSubsets of `/SoftToy/mesh`. PhysX
cooks a voxel simulation mesh and a collision tet mesh from it and moves the render mesh (with its textures) along.

| | Value | Note |
|---|---|---|
| Simulation mesh | hexahedral resolution 16 (~8 mm voxels), 1470 nodes | 24 or 32: converges worse, falls over |
| Solver | 128 position iterations, **120 Hz physics** (`PHYSICS_HZ`; decimation 8 for 15 Hz control) | 24 at 60 Hz: sags 30 mm and falls on its back |
| Material | Young's modulus 1e5 Pa, Poisson 0.3, elasticity damping 0.02, friction 0.9 | 3e4..3e5 behave the same: the solver, not the modulus, sets the stiffness |
| Density | 286 kg/m^3 = 0.08 kg / 280 cm^3 (uniform: the centre of mass is 48 mm up, not low like a bean-filled toy) | estimate |
| Contact | contact offset 2 mm, rest offset 0.5 mm, no self-collision | |
| Collision mesh | 43k vertices (the 4000-triangle simplification target is not honoured) | heavy, works |

How it was tuned (`probe_deformable.py`, ground plane, 2 s): 60 Hz/24 it. falls (any modulus); 60 Hz/96 it. leans
15 deg, 8.5 mm sag; 120 Hz/96 it. 8.8 deg; resolution 24 or 32 falls; resolution 12 leans 6 deg but the head is only
~2 voxels wide; 120 Hz/128 it./res 16: leans back 4.7-5.3 deg, 4.4 mm sag. Two kinematic pads pressed 10 mm per side into
the head: the surface moves up to 19 mm, the toy stays seated (tilt 5.8 deg).
Still not like the real toy: it leans back ~5 deg (the real one sits upright on its pellets), arms and legs are as stiff
as the rest, no wrinkles in the fabric.

## Physics: rigid version (`panda_plush.usda`)

| | Value | Note |
|---|---|---|
| Body | one rigid body, 16 solver position iterations | not a deformable body: the shape never changes |
| Mass | 0.08 kg, centre of mass (-4, 0, 34) mm | estimate (bean-filled ~13 cm plush): **weigh it** |
| Colliders | 8 convex hulls (body + tail, head + muzzle, 2 ears, 2 arms, 2 legs), 64 vertices each | from the mesh vertices of each part |
| Contact | compliant (soft): 1000 N/m, 10 N s/m per contact point | the gripper pads sink into the plush |
| Friction | 0.9, average combine; torsional patch radius 10 mm (min 6 mm) | the toy does not spin between the pads |

Not modelled here: the toy squashing (its visuals stay rigid, the pads overlap the surface instead; use the soft body),
floppy arms and legs, the seams.

## Change log

- 2026-11-19 built from the 2 photos (sizes estimated from the photos). Sim check on GPU 4, real setup scene (SG2 + CAD
  gripper, 29.25 in table, board), toy at (0.46, 0.18), face to the robot:
  - settles sitting upright: bottom 0.5 mm into the table top (soft contact), tilt 0.8 deg, no drift;
  - head grasp (top-down, left arm, pad tips 12 mm below the head centre, close 0.79): HELD, lifted 11.5 of 12 cm, slid
    0.5 mm in the hand over the lift + 2 s, toy tilted 5-6 deg while held. The pads close to ~37 mm on the 52 mm head
    (closing on nothing ends at ~35 mm), i.e. they sink ~7.5 mm per side into the plush;
  - body grasp (pad tips 33 mm above the table): HELD, lifted 10.2 cm, but slid 25 mm in the hand and hung 28 deg tilted
    (the pads close to ~38 mm over the ~70 mm body + arms: 16 mm per side);
  - first version had the ears on top of the head (mouse ears) and a too speckled black fur; ears moved down/out, black
    noise halved.
  Open: real size and weight (ruler + scale), how soft the real toy is under the gripper (the compliance is a guess).
- 2026-11-19 (user: "it should get deformed when the gripper closes") soft-body version `panda_plush_deformable.usda`
  (`build_softtoy_usd.py deformable`, `softtoy_deformable_cfg`, `preview_softtoy.py --deformable`, `probe_deformable.py`).
  First try (24 iterations, 60 Hz, 3e4 Pa) fell on its back while settling, and so did 1e5 / 3e5 Pa and a 12 mm higher
  spawn: the solver was iteration-limited. Tuned to 128 iterations at 120 Hz (table above). Real-setup scene, GPU 4:
  - settles: 1.1 mm into the table, leaning 5.3 deg, 4.0 mm sag, no drift;
  - head grasp: HELD, lifted 10.4 of 12 cm; the pads close to ~37 mm on the 52 mm head and the head's surface moves up
    to 19.5 mm (squashed, visible in the wrist camera); the toy slid 15 mm down in the hand over the lift + 2 s, tilt 1-4 deg;
  - body grasp: HELD, lifted 8.6 cm; pads close to ~42 mm on the ~70 mm body + arms, surface moves up to 22 mm; slid 9 mm,
    tilt 11-12 deg;
  - a run takes ~12 min for both grasps (120 Hz, 128 iterations, 43k collision vertices; 1 env).
  Videos: `softtoy_grasp_{head,body}_deformable.mp4` (side | close-up | left wrist).
