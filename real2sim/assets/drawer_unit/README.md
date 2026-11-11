# Mesh drawer unit asset (white steel, 3 drawers, IKEA LENNART type)

Started 2026-11-08 from the user's 4 photos (Google Drive HEIC, converted to `data_local/drawer_unit_photos/img1-4.jpg`)
and dimensions: **length 13.5 in, width 11.75 in, height 22 in, drawers open up to 9 in**.

Deliverable: `data_local/drawer_unit_assets/drawer_unit.usda` (+ `textures/`), one Isaac Lab articulation with three
prismatic drawer joints, and `assets/drawer_assets.py:drawer_unit_cfg()` to spawn it.

## Files

| File | What |
|---|---|
| `assets/drawer_textures.py` | RGBA mesh tiles (holes = alpha 0): `mesh_diamond.png` expanded-metal top, `mesh_perf.png` perforated baskets |
| `assets/build_drawer_usd.py` | writes the USD (geometry from the table below; uses `can_tray/assets/build_usd.py` helpers) |
| `assets/drawer_assets.py` | `drawer_unit_cfg(xy, yaw_deg, z, fixed, open_m)` -> `ArticulationCfg`; joints `drawer_top/middle/bottom` |
| `analysis/preview_drawer.py` | photo-vs-render sheet + physics probe -> `analysis/drawer_preview.png` |
| `analysis/video_drawer.py` | 24 s orbit clip: each drawer pulled open (6 N) / pushed shut, block dropped in the top drawer and carried -> `analysis/drawer_unit.mp4` |

Build / preview (container, repo root):
```
/isaac-sim/python.sh real2sim/assets/drawer_unit/drawer_textures.py
/isaac-sim/python.sh real2sim/assets/drawer_unit/build_drawer_usd.py
real2sim/run.sh --gpu 5 --name drawer_preview real2sim/assets/drawer_unit/preview_drawer.py
```

## Geometry

Asset frame: x = front-to-back with the **front at +x** (drawers slide out toward +x), y across the front, z up,
origin = the floor under the unit's centre (the casters stand on z = 0). `drawer_unit_cfg` defaults to yaw 180 so the
front faces the robot, and z = 0 (on the floor); use `z=TABLE_TOP_Z` to stand it on the table.

| Part | Value | Source |
|---|---|---|
| Footprint (x depth, y width) | 0.3429 x 0.2985 m (13.5 x 11.75 in) | user |
| Height incl. casters | 0.5588 m (22 in) | user |
| Drawer travel | 0 .. 0.2286 m (9 in), prismatic joint limits | user |
| Posts / bottom rails | 16 mm square tube | photos |
| Top rim | 28 mm tall, 2 mm strip around the top; diamond mesh inside; one 28 mm slab collider | photos |
| Casters | BACK posts only, black (wheel + fork): 18 mm from the floor to the back posts, wheel r 8 mm; one 18 mm block collider each | photos + user 2026-11-09 |
| Front | no wheels: the two front posts run down to the floor and the front bottom rail lies on it; side and back bottom rails stay at the casters' height | photos + user 2026-11-09 |
| Drawer runners | 12 mm L-rails on the posts' inner faces under every basket | photos |
| Baskets (3) | 0.300 deep x 0.2385 wide x 0.125 tall, pitch 0.1506 m; floors at z 0.071 / 0.222 / 0.372 | fit to the zone between the bottom rails and the top rim |
| Handle lip | 22 mm tall flat strip across the front, 6 mm in front of the mesh, flush with the posts when closed | photos |
| Back X-brace | two 5 mm rods between the back posts (visual only) | photo 4 |
| Colliders | frame: posts, top slab, bottom rails, rails, casters; drawer: floor + 4 walls (4 mm boxes) + lip | |
| Mass | frame 3.3 kg, drawers 0.8 kg each (unit ~5.7 kg) | estimate |
| Friction | 0.6, average combine | |
| Drive | force drive, stiffness 0, damping 20 N s/m, max 200 N (the runners' drag); the cfg's `ImplicitActuatorCfg` sets the same | |

Materials: white powder coat (UsdPreviewSurface, roughness 0.42); the mesh panels are double-sided quads with the
alpha cut-out textures (st repeats at the real hole size: diamond tile 40 mm, perforated tile 27 mm), as the tray's weave.

Self-collision is off (the baskets overlap the rails); the joint limits bound the travel. The frame has the
`ArticulationRootAPI` (as the bottle-cap asset), so `fix_root_link=True` welds it where it is spawned: the real unit
is on casters and would roll when a drawer is pulled.

## Change log

- 2026-11-08 textures + USD built; preview on GPU 5: articulation loads (`drawer_top/middle/bottom`, limits 0..0.2286),
  frame fixed at its spawn pose, a block dropped into the open top drawer rests on its floor (+24 mm = 4 mm collider
  + half block), a 10 N pull slides the bottom drawer out at ~1.0 m/s and it stops dead at the 9 in limit (0.2286) in
  ~0.25 s. Note: 1.0 m/s is twice the 0.5 m/s the nominal damping 20 N s/m predicts (effective drag ~10 N s/m); not
  chased, double `DAMPING` in drawer_assets.py if the drawer should feel heavier.
  First preview had the drawers closed: the env's reset only resets the robot, so a task must write the drawer joint
  state itself (`write_joint_state_to_sim`) if it wants them open; the preview does that now.
- 2026-11-08 video `analysis/drawer_unit.mp4` (user asked to see it): orbit camera above the robot's arms, each drawer
  opens to the stop under 6 N and shuts; the block dropped into the open top drawer rides along (never falls through).
  The first ~0.5 s after a camera jump render as noise: the script now skips those frames.
- 2026-11-09 user correction: the front is fixed (no wheels) and the back wheels are black. `build_drawer_usd.py`: front
  posts extend to the floor, front bottom rail on the floor, front casters + their colliders removed; the two back
  casters use a new black material (`CasterBlack`). Drawer geometry, joints and heights unchanged. USD rebuilt (old
  one kept as `drawer_unit_4casters_2026-11-08.usda.bak`), `analysis/drawer_unit.mp4` re-rendered: drawers still
  open to 22.9 cm, block rests in the top drawer. Caster size (45 mm) not re-measured.
- 2026-11-09 user: back casters smaller, as in the photos. Photo crops show the caster about one tube width tall, so
  `CASTER_H` 0.045 -> 0.018, wheel r 0.016 -> 0.008 (w 8 mm), fork 12 mm, collider 18 mm. The back/side bottom rails
  drop with it; `ZONE0` is now the fixed 0.071 so the drawer floors (0.071 / 0.222 / 0.372) and the 22 in height do
  not move. USD rebuilt, video re-rendered (drawers 22.9 cm, block rests in the top drawer). Sizes are photo
  estimates, not ruler measurements.
