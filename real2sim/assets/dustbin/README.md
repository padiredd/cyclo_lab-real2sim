# Pedal dustbin asset (brushed stainless steel, round, ~5 L)

Started 2026-11-09 from the user's 5 photos (Google Drive HEIC, originals in `data_local/dustbin_photos/raw/`, converted
copies `data_local/dustbin_photos/img1-5.jpg`) and dimensions: **height 11 in, lid diameter 8 in, lid height 1 3/8 in,
pedal length 1 1/4 in, pedal width 2 3/8 in**.

Deliverable: `data_local/dustbin_assets/dustbin.usda` (+ `textures/`), one Isaac Lab articulation (body, lid, pedal)
where pressing the pedal opens the lid, and `assets/dustbin_assets.py:dustbin_cfg()` to spawn it.

## Files

| File | What |
|---|---|
| `assets/build_dustbin_usd.py` | writes the USD and the two brushed-steel textures (uses `can_tray/assets/build_usd.py` helpers) |
| `assets/dustbin_assets.py` | `dustbin_cfg(xy, yaw_deg, z, fixed)` -> `ArticulationCfg`; joints `lid`, `pedal` (radians) |
| `analysis/video_dustbin.py` | photo-vs-render sheet `analysis/dustbin_preview.png`, physics probe, video `analysis/dustbin.mp4` (+ `_strip.png`) |

Build / preview (container, repo root):
```
/isaac-sim/python.sh real2sim/assets/dustbin/build_dustbin_usd.py
real2sim/run.sh --gpu 5 --name dustbin_video real2sim/assets/dustbin/video_dustbin.py
```

## Geometry

Asset frame: x = back-to-front with the **pedal at +x** and the hinge at -x, z up, origin = the floor under the bin's
centre. `dustbin_cfg` defaults to yaw 180 (pedal toward the robot), z = 0 (floor; use `z=TABLE_TOP_Z` for the table)
and a FREE base (the real bin just stands there, ~1.1 kg); `fixed=True` welds it.

| Part | Value | Source |
|---|---|---|
| Height (floor to lid top) | 0.2794 m (11 in) | user |
| Lid | diameter 0.2032 m (8 in), height 0.0349 m (1 3/8 in), 6 mm rounded top edge | user + photos |
| Pedal tread plate | sticks out 0.0318 m (1 1/4 in), 0.0603 m wide (2 3/8 in), tilted 30 deg up at rest, inner edge 22 mm above the floor | user + photos (tilt estimated) |
| Body shell | radius 0.0986 m (3 mm inside the lid skirt), straight cylinder | photos |
| Base ring | black plastic, 14 mm tall | photos |
| Foot tab | black, 40 x 56 x 10 mm on the floor under the pedal (part of the body) | photo 4 |
| Hinge | black housing 30 x 50 x 58 mm on the body's back + 34 x 56 x 28 mm cap on the lid; axis 6 mm behind the lid | photos 2, 3 |
| Carry handle | steel wire loop 74 mm wide hanging 85 mm from the housing (visual only, does not swing) | photo 2 |
| Joints | `lid` 0..75 deg, `pedal` 0..15 deg; lid = 5 x pedal (PhysX mimic joint) | estimate |
| Colliders | body: base disc + 20 wall boxes (hollow) + housing + foot tab; lid: one cylinder; pedal: lever + plate boxes | |
| Mass | body 0.90, lid 0.15, pedal 0.05 kg | estimate |
| Friction | 0.6, average combine | |

Materials: the shell and lid use baked brushed-steel textures (`steel_shell.png` vertical streaks, `steel_lid.png`
radial spun finish) with metallic 0.35. A plain metallic-1 material rendered near-black in this scene (it mirrors the
dark surroundings) and a plain grey one rendered as white plastic.

Not modelled: the inner plastic bucket (not visible in the photos), the real push-rod (replaced by the mimic joint, so
lifting the lid by hand also moves the pedal), the swinging of the carry handle.

## Change log

- 2026-11-09 built from the 5 photos. Sim check on GPU 5 (bin free-standing on the table, pedal toward the robot):
  articulation loads (`lid` 0..75 deg, `pedal` 0..15 deg, free base); a downward force on the pedal plate opens the
  lid: 15 N does nothing, 20 N opens it fully (lid 75.0 / pedal 15.0 deg, ratio 5.00); released, the lid falls shut
  (0.0 deg) under its own weight; a block dropped through the open top rests on the bin floor and stays inside; the
  free bin did not move or tip (0.0 mm). Estimates to confirm with the real bin: opening angle, pedal travel, press
  force, masses, pedal tilt.
