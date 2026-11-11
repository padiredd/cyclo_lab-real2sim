# v4_dp: diffusion policies on the open-bottle v4 demos (2026-11-08)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/bottle_cap/train/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/bottle_cap/train/`).

Configs for DPs on the v4 collection (`../v4_1000/`, `../../collect_open_v4.py` with the ablation's visual randomization):
`dp-openbottle-v4-visual-dr.json` (all demos) and `dp-openbottle-v4-visual-dr-200.json` (the first 200 successes).
Made from the block-pick ablation recipe (`../../../block_pick/experiments/ablation_vp/train/recipe_base_dp-blockpick-2k-withoutpush.json`)
with the dataset swapped; today: `real2sim/tools/make_train_config.py`.
