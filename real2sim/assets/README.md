# assets: scene pieces shared by the tasks

Each folder builds or describes something placed in the scene. Built USD files and photos live in `data_local/`
(`data_local/*_assets/`, `data_local/*_photos/`), so rebuild them with the builders here after a fresh clone.
Previews and videos go to `data_local/outputs/real2sim/assets/...`.

| folder | what | entry points |
|---|---|---|
| `real_gripper/` | the real robot's gripper and cameras: SG2 USD layers (`FFW_SG2_rigid_mimic.usda`, Rev 1 pads, ROBOTIS CAD gripper in `cad/`), wrist-camera calibration from real recordings (`wrist_calib/{left,right}.json`, made by `calibration/calibrate_wrist_cam.py`), URDF forward kinematics (`urdf_fk.py`) | `preview_real_gripper.py`, `make_pad_layer.py`, `cad/make_cad_layer.py`; README.md |
| `surroundings/` | the real lab as the backdrop around the table (background extraction, texture baking, tone LUT, `Backdrop`) | `fetch_textures.py`, `extract_backgrounds.py`, `bake_backdrops.py --lut`, `preview_backdrop.py`; README.md |
| `objects/` | tabletop objects: the lime block with a hole (`hole_block*.py`), the blue cup, Pepsi can, woven tray and BODYARMOR bottle (`objects.py`, `geometry.py`, `textures.py`, `build_usd.py`), their dimensions (`object_specs.py`) | `build_usd.py`, `preview_objects.py` |
| `bottle/` | the BODYARMOR LYTE 28 oz bottle and its screw cap for the cap-opening task: geometry from photos, textures, USD builder, the thread model (`screw.py`) | `build_lyte_usd.py`, `preview_bottle.py` |
| `drawer_unit/` | 3-drawer steel unit (IKEA LENNART type), articulated | `build_drawer_usd.py`, `preview_drawer.py`, `video_drawer.py`; README.md |
| `dustbin/` | pedal dustbin, lid driven by the pedal | `build_dustbin_usd.py`, `video_dustbin.py`; README.md |
| `softtoy/` | small sitting panda plush from the 2 photos (sizes estimated): FEM soft body that squashes in the gripper (120 Hz physics), plus a rigid soft-contact version | `build_softtoy_usd.py [deformable]`, `preview_softtoy.py [--deformable]`, `probe_deformable.py`; README.md |

Isaac Sim scripts here run like any other: `real2sim/run.sh --gpu 4 real2sim/assets/<folder>/<script>.py [args]`.
