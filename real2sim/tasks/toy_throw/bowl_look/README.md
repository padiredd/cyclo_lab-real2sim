# Blue bowl look (yellow-block throw)

User 2026-11-30: "fix the look of the basket ... the shape is good, but the color and finish is not accurate". The real
bowl (photos data_local/scratch_claude/sol62/object_photos/img/IMG_3382-3386.jpg) is clear, glossy, cyan-dyed plastic.
The local Isaac Sim 5.1 evals used an opaque pale-cyan stand-in (data_local/throw_objects/blue_bowl.usda), because a
see-through material rendered black: Isaac Lab's render presets switch /rtx/translucency/enabled off.

- `make_bowl_looks.py [name ...]`: bowl USDs with only the visual material changed (OmniSurface: specular transmission +
  a small cyan diffuse part; thin sheets `glass_*` or solid 2 mm plastic `vol_*`; `*_ns` = visual meshes cast no shadow)
  -> data_local/throw_objects/looks/blue_bowl_<name>.usda. Mesh and physics data byte-identical to blue_bowl.usda.
- `render_looks.sh`: head-camera start views (--eval_placement, real look, `points_look3.json`) per look ->
  data_local/outputs/real2sim/tasks/toy_throw/bowl_look/<look>/.
- collect_throw_yb.py got `--bowl_usd` and `--translucency` (both off by default).

## Change log
- 2026-11-30: measured the real bowl against the mat (through it: red 0.15-0.85 of the mat, green/blue 1-4x brighter =
  tint + cyan glow). Rendered current, sol (6.2 material, 35 % opacity), glass_a-e, vol_a and the no-shadow glass_d_ns,
  glass_e_ns, vol_a_ns. glass_a-c: solid teal (tint compounds over 4 surfaces); all shadowed looks: black floor (RTX
  real-time gives a translucent mesh a full shadow). Best match vol_a_ns (clear, cyan, saturated edges, lit floor),
  runner-up glass_e_ns. Comparison page https://claude.ai/artifact/XngC8dkeKKr9S2aqQ7CKPq. Not adopted yet (user picks);
  Sol 6.2 not checked; the 715 training demos used the sol material.
