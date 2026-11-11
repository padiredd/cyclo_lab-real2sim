# front_view: cup hand-over with an extra front camera (2026-11-04, 2026-11-09)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/front_view/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/front_view/`).

For slide GIFs only. `collect_cup_front.py` = copy of `../../collect_cup_basket.py` that also records a fixed camera in
front of the robot (`cam_front.mp4`); `render_front.py` re-renders a recorded episode from the front.
`sg2_prims.txt` = SG2 prim list used to hide parts. Rendered frames: `data_local/outputs/real2sim/tasks/cup_basket/experiments/front_view/`.
