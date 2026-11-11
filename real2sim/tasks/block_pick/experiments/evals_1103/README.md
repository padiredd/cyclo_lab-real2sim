# Evals of the DPs trained 2026-11-02 night -> 2026-11-03 (block pick)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/evals_1103/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/evals_1103/`).

User (2026-11-03 21:20 UTC): "do the evals for all the trained checkpoints since yesterday night"; later "use GPU 2 if it is free".
Protocol = `region10k/eval/README.md` (100 fixed block poses, nominal collection scene, 25 envs, max_steps 400, success =
block >= 5 cm up for 15 ticks), so every number pairs with the earlier region10k / regiondr10k evals.

| short | checkpoint (100k) | data |
|---|---|---|
| y45 | padiredd/dp-blockpick-yaw45-2k | 2000 planner demos, yaw +-45 |
| y45co | padiredd/dp-blockpick-yaw45-2k-cotrain-real075 | same + 14 real lime-block eps, 75 % real |
| cap2k | padiredd/dp-blockpick-cap2k-yaw45 (was -cap2k-v0; local checkpoints_train/dp-blockpick-cap2k-v0) | 2000 CaP no-retry demos, yaw45 settings |
| cap2kco | padiredd/dp-blockpick-cap2k-yaw45-cotrain-real075 (was -cap2k-v0-...; local) | same + 14 real, 75 % real |
| r500a / r500b | padiredd/dp-blockpick-regiondr500-dr-dr2-statenoise (lab225) / -run2 (local) | 500-ep random subset of the DR 10K set |
| real | padiredd/dp-blockpick-real | 14 real lime-block eps only |
| r10k | padiredd/dp-blockpick-10k (fullregion-dr2) | baseline for the rotated-block test only |

Not evaluated: dp-cupbasket-real (no closed-loop cup-basket rollout script exists yet).

Matrix (`jobs.txt`, 40 runs): every model 100k x {DDPM, DDIM-10} x {clean, dr (train textures)}; y45/y45co/cap2k/cap2kco/r10k
x {DDPM, DDIM-10} on `points_region100_yaw45.json` (same 100 positions, yaw uniform +-45, seed 1; 79 have |yaw| > 10);
r500a/r500b DDIM-10 dr with held-out textures. No checkpoint sweep.

Running: `run_evals.sh <gpu>` workers share jobs.txt (counter `next`). GPU 2 x1 started 21:27 UTC (user OK'd GPU 2);
`launch_after_collection.sh` adds GPU 0 x3, GPU 1 x3, GPU 3/4/5 x1 when the cup2k_v3 collection prints FINISHED.
Results rollouts/pick_cube/region_eval/<name>/summary.json, log evals.log; tables with `../region10k/eval/analyse.py`.

## Change log
- 2026-11-03 21:27 UTC: downloads done (root = 100k only), configs' input/output features identical to the earlier models; first worker on GPU 2.
- 2026-11-04 00:50 UTC: 6 runs killed at the same second (probably another Claude session clearing Isaac processes in the container); re-queued (jobs.txt lines 41-46), 5 workers on GPU 0 x2, 1 x2, 3.
- 2026-11-04 00:58 UTC: the 00:49 stop was the USER's request (via the code-as-policy session: 'rotated blocks is done, just stop all these ones and evaluate block pick real'). My re-queue of the 6 runs was undone: killed by exact name, next = 999. Only e1103_real_* keep running.
