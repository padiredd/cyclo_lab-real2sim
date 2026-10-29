# Surroundings: the real lab as the backdrop around the table

What the head camera sees around the table and board (the strip above the board, the areas beside the board) is,
per episode, one of 8 real lab backgrounds instead of Isaac's grid floor. The table, board, block and lighting are
untouched. Enabled with `collect.py --surroundings` (`SurroundingsConfig` in `../collect_config.py`); off by default.

## Pipeline (run in this order; steps 1-4 only when the inputs change)

| Step | Script | Where | Output |
|---|---|---|---|
| 1. Real backgrounds | `extract_backgrounds.py` | host `/usr/bin/python3` | `data_local/backgrounds/<session>/cam_{left,right}_head_median_noarm.png` |
| 2. Head camera pose | `probe_head_pose.py` | container, `run_probe.sh` | `head_camera.json`, `head_nominal.png` |
| 3. Bake textures | `bake_backdrops.py [--lut tone_lut.json]` | host | `data_local/backgrounds/baked/<variant>/<surface>.png`, `variants.json` |
| 4. Tone calibration | `preview_backdrop.py`, then `fit_tone_lut.py`, then step 3 with `--lut` | container / host | `preview/stats.json`, `tone_lut.json` |
| 5. Check | `preview_backdrop.py` | container | `preview/images.npz`, `preview/stats.json` |

```bash
/usr/bin/python3 data_collection/surroundings/extract_backgrounds.py --session right_armx2=data_local/pick-blue-cylinder-right-armx2 \
    --session left_arm=data_local/pick-blue-cylinder-left-arm --session right_arm=data_local/pick-blue-cylinder-right-arm \
    --session handover=data_local/blue-cylinder-handover
docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/surroundings/probe_head_pose.py probe_head_pose'
/usr/bin/python3 data_collection/surroundings/bake_backdrops.py --lut data_collection/surroundings/tone_lut.json
docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/surroundings/preview_backdrop.py preview_backdrop'
```

## How it works

- **Backgrounds (step 1).** The head is fixed, so each recording session shows the same lab in every frame. A per-pixel
  median over 24 frames per episode removes what moves; the "noarm" median only uses samples that are not arm-black
  (the arms rest at their start pose much of the time). 4 sessions x 2 ZED lenses = 8 variants.
- **Surfaces (`geometry.py`).** Per env, a floor patch 3 mm above the grid ground plane and three walls (back at x 3.0 m,
  sides at y +-2.5 m, 2.5 m tall), all within +-3 m of the env origin (env spacing 10 m). Every head-camera ray that
  misses the table, board and robot hits one of them (checked by ray-casting the box: 0 pixels missed).
- **Head camera pose (step 2).** The camera's own `pos_w`/`quat_w` stay at the spawn pose (zero head joints, level),
  even with `update_latest_camera_pose`. The real pose is composed from the `head_link2` body (head_joint1 0.69 rad)
  and the mount offset: (0.148, 0.030, 1.409) m, 43 deg down. Check: the board's top edge projects to row 20.6, as rendered.
- **Baking (step 3).** Every texel's 3D point is projected through the sim head camera (sim intrinsics) and the real
  image is sampled there, so the head camera renders the real background on the same pixels as in the real video. The
  right-lens images are pasted from the left-lens pose (shifted by the stereo disparity, ~7 px at 3 m). Re-projecting the
  box reproduces the source image within 0.6 grey levels (texture resampling).
- **Material (`backdrop.py`).** UsdPreviewSurface, diffuse black, texture as emissive colour (unlit: the photo as it is),
  `invisibleToSecondaryRays` and `doNotCastShadows` (the table's lighting, shadows and reflections stay as without it).
  One material per variant and surface; an env's background changes by rebinding. `PickCubeScene` shows every variant
  once at start-up (textures load before recording), and `reset()` picks a variant per env (`off_prob` = share hidden).
- **Tone (step 4).** The renderer maps emissive texture values to pixels along an S-curve (darks darker, mid-tones up to
  18 % brighter, nothing above 231). The "ramp" variant measures it, `fit_tone_lut.py` inverts it, and the real images
  are baked through that inverse.
- Flat single-colour PNGs did not render (the env kept its previous texture); the calibration textures carry +-3 grey
  levels of noise, which fixed it.

## Results (2026-10-28)

- Backdrop = 20,879 of 252,672 head pixels (8 %): the strip above the board and the areas beside it.
- Rendered vs photo on those pixels, mean |difference|: 13-15 grey levels without the tone table, 4.5-6.7 with it.
- Table/board unchanged: outside the backdrop, mean |difference| to the env without it is 1.1-2.8 grey levels, the same
  between two backdrops (ramp vs magenta 1.6) and uncorrelated with the backdrop's brightness. The board's offset follows
  the env's place in the grid (up to -5.7 levels at env 10; neighbouring envs' ceiling lights), not the backdrop.
- Wrist cameras: no backdrop visible during approach, grasp and lift.
- Preview batch `data_local/sim_demos/pick_cube_surroundings_preview` (16 envs, `--board --surroundings --seed 2`):
  16/16 picks, all 8 variants used; video `../analysis/videos/pick_cube_surroundings_preview.mp4` (episodes 0 1 2 4 6 7 11 5,
  one per variant). The batch took 394 s vs 170 s for the first batch of the 250-demo board run, because a training job was sharing GPU 4 (user), not because of the backdrop.

Not done yet: random (non-real) textures for the rest of the episodes, floor/wall clutter shapes.
