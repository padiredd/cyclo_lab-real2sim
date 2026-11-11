# cup2k_dp: dp-cupbasket-cap2k (2026-11-04)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/cup2k_dp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/cup2k_dp/`).

DP on the 2,012 CaP cup-to-basket demos of the cup2k_v3 collection (`../collect2k/`): converts the remaining parts,
merges them with the cup1k parts, trains `dp-cupbasket-cap2k` on lab225 (`pipeline.sh`) and uploads with the patched
`upload_dp_runs.py`. Was `replay_check/train_cup2k/` in the `cap-replay-check` worktree. Model on HF: `padiredd/dp-cupbasket-cap2k`.
