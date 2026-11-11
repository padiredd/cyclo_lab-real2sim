# Closed-loop evals of the visual / physical DR ablation DPs (block pick + cup to basket)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/experiments/ablation_eval/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/experiments/ablation_eval/`).

User 2026-11-07 ~21:30 UTC: "evaluate the 7 on the local GPUs" (the 8th, dp-cupbasket-abl-both, is still training on lab225).

| short | checkpoint (100k root, HF) | training data |
|---|---|---|
| blk none / visual / physical / both | padiredd/dp-blockpick-cap2k-{no,visual,physical,both}-dr | 2000 CaP block-pick demos each (real2sim/tasks/block_pick/experiments/ablation_vp) |
| cup none / visual / physical | padiredd/dp-cupbasket-abl-{none,visual,physical} | 2000 v6 cup demos each (cup_basket/ablation_vp) |

## Protocol (existing ones, so numbers pair with earlier evals)
- Block: `evals_1103` / `region10k/eval` protocol, 100 fixed poses `points_region100_yaw45.json` (same positions as region100,
  yaw +-45 = the ablation's `--yaw_abs_range 0 45`), nominal scene, 25 envs, max_steps 400, success = block >= 5 cm up 15 ticks.
  Conditions: **clean** and **dr** (`--dr`, train texture split: backdrop / table / block colour / lights / camera mounts).
  DDPM (checkpoint sampler).
- Cup: `cup_basket/eval` protocol, 100 layouts `layouts100.json`, clean scene, 900 ticks, DDPM, `--grip_rec_r 0.70`
  (training recorded the right close as 0.70, executed 0.50). Left close executed 1.40 (= mean of the training 1.3-1.5).
  Headline = placed (rescore.py). No DR test condition exists for the cup eval.
- Caveat: CaP block-pick DPs under-score in this sim eval (2k_withoutpush ~10 % here but works on the real robot), so read
  the block numbers as relative between the four cells.

## Running
    for g in 0 0 0 1 1 1 2 3 4 5; do docker exec -d cyclo_lab bash -c "real2sim/experiments/ablation_eval/run_evals.sh $g"; done
Log `evals.log`; results rollouts/pick_cube/region_eval/<name>/summary.json and rollouts/cup_basket/<name>/summary.json.

## Results (100k, DDPM, 100 episodes each)
Block pick, picked / 100 (points_region100_yaw45):

| model | clean | dr |
|---|---|---|
| none | 62 | 34 |
| visual | 3 | 1 |
| physical | 0 | 1 |
| both | 0 | 0 |

Cup to basket, clean, rescore.py (placed / lifted / handed over / strict); cap1k_100k_ddpm for reference 33 / 74 / 59 / 8:

| model | placed | lifted | handed over | strict | main failure |
|---|---|---|---|---|---|
| none | 9 | 95 | 68 | 9 | 59 dropped after handover |
| visual | 0 | 17 | 6 | 0 | 80 never lifted |
| physical | 29 | 87 | 76 | 6 | 47 dropped after handover; 20 placed then gripper re-closed |
| both | 1 | 27 | 20 | 0 | 72 never lifted |

Block visual/physical/both ~0 even on the clean scene while none = 62: not a plausible DR effect -> diagnose before reading
the ablation (not done yet).

## Change log
- 2026-11-07 ~21:40 UTC: 7 checkpoints downloaded (100k root), input/output features identical to dp-blockpick-yaw45-2k /
  dp-cupbasket-cap1k. 11 runs launched, 10 workers (GPU 0 x3, 1 x3, 2/3/4/5 x1).
- 2026-11-07 21:36 UTC: eval_both_when_uploaded.sh (host) waits for 'both: pipeline done', downloads dp-cupbasket-abl-both, appends job 12, starts a GPU 0 worker.
- 2026-11-07 23:32 UTC: the 11 runs done (results above). cup both 100k finished on lab225 23:32, uploading; its eval auto-starts after.
- 2026-11-08 04:13 UTC: cup both had NOT run. Bug: after the list ran out each idle worker still bumped `next` (reached 22),
  so the appended line 12 was skipped and the GPU 0 worker exited at 23:35. Reset next=12, started one GPU 0 worker by hand
  (abl_cup_both_100k_ddpm, ~1-2 h). Fix for later (not while a worker runs): only increment `next` when the line exists.
- Correction: block physical dr = 1/100 (not 0).
- 2026-11-08 05:05 UTC: cup both done (placed 1/100, 72 never lifted). All 8 ablation policies now have the clean eval: same 100 positions/layouts, policy seed 0, DDPM for every run.
