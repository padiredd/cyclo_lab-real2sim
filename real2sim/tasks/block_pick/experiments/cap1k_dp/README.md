# cap1k_dp: diffusion policies on the first 1,000 code-as-policy block-pick demos (2026-11-02)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/cap/train/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/cap/train/`).

Data: `pick-cube-cap1k-retry-dr2-3cam` (1,000 successful CaP demos, program `../../programs/block_pick_retry.py`, dr2).
Configs (made from the region10k / cotrain_real recipes with the dataset swapped; today: `real2sim/tools/make_train_config.py`):

| config | what |
|---|---|
| dp-blockpick-cap1k-dr2.json | heavy image augmentation |
| dp-blockpick-cap1k-dr2-statenoise.json | + 1 deg joint-state noise |
| dp-blockpick-cotrain-cap1k-real075-statenoise.json | co-trained with the 15 real lime-block demos, alpha 0.75 |

Result (2026-11-03, sim closed loop): the CaP-trained DPs picked 0/100 (they creep and never close); the investigation is
in `../cap_vs_planner/`. On the real robot the CaP data works (real2sim/README.md, results).
