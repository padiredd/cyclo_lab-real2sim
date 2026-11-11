# Visual-wide cup DPs: 8k (wide + ablation visual) and 500 (wide only)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/visual_wide_train/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/visual_wide_train/`).

User 2026-11-09 ~08:05 UTC: "stop this run [the visual10k_wide collection]. you can add the remaining demos 2k visual dataset from
before and train a diffusion policy on lab225 consisting of 8k demos. also train a policy consisting of 500 demos only too from this
6.3k demo dataset. same diffusion policy heavy data aug".

## What is built
| dataset (data_local/lerobot) | content | HF |
|---|---|---|
| pick-cup-basket-visual-wide-c4-3cam | partial chunk 4 of the stopped 10k run: all successes of parts 432-479 | padiredd/Cup_visual_wide_4 (+ _raw) |
| pick-cup-basket-visual-wide-6k-3cam | chunks c1 + c2 + c3 + c4 (wide placement only, ~6.6k) | not uploaded (= Cup_visual_wide_1..4) |
| pick-cup-basket-visual-8k-3cam | c1..c4 + pick-cup-basket-abl-visual-2k-3cam (padiredd/Ablation_Cup_visual, narrow placement) | padiredd/Cup_visual_8k |
| pick-cup-basket-visual-wide-500-3cam | 500 random episodes (seed 0) of the 6k set (episodes_500.json) | padiredd/Cup_visual_wide_500 |

"8k" = everything collected (~6.6k, the run was ahead of the 6.3k the user quoted) + the 2k ablation visual set = ~8.6k demos; I kept
every demo rather than cutting to exactly 8,000.

## Training (lab225, RTX 4090)
Recipe = the frozen ablation base (`real2sim/tasks/block_pick/experiments/ablation_vp/train/recipe_base_dp-blockpick-2k-withoutpush.json`: DDPM-100
diffusion policy, resnet18 per camera, heavy image augmentation, batch 32, 100k steps, checkpoints every 10k); `make_configs.py`
changes only data/output names (asserted). Both runs train together on the 4090 (as the block-pick ablation pair did, ~4.9 steps/s
each, ~5.5 h). Checkpoints -> padiredd/dp-cupbasket-visual-8k and padiredd/dp-cupbasket-visual-wide-500 (all 10 steps, sha256-verified),
then the run dirs + datasets are deleted on lab225.

## Files
- `build_datasets.sh` (log data_local/lerobot/vwt_build.log): waits for the last collector parts, c4 merge + HF upload (raw deleted after
  verification), rsync of the ablation visual set back from lab225, 6k + 8k merges, 500 subset, `vwt_DATASETS_DONE`, HF uploads of 500 + 8k
  (log vwt_uploads.log).
- `pipeline.sh` (log checkpoints_train/vwt_pipeline.log): rsync to lab225 (count + bytes checked), launch both runs, prune optimizer
  states every 10 min, upload + verify + delete on completion.
- `make_configs.py` -> dp-cupbasket-visual-8k.json, dp-cupbasket-visual-wide-500.json; `make_subset.py` -> episodes_500.json;
  `upload_vwt.py` (dataset cards). Model cards: entries added to region10k/train/upload_dp_runs.py.

## Change log
- 2026-11-09 08:10 UTC: 10k run stopped: controller.sh, watchdog.sh, chunk_pipeline.sh killed, queue closed at next = 480,
  vw10k_ALL_DONE touched; the 10 parts in flight (p470-p479) were left to finish (~25 min) instead of being killed. convert_rolling.sh
  kept running to convert them. 6,314 successes at 07:44 UTC + parts 432-479 pending; chunks 1-3 (6,000) already on HF.
- 2026-11-09 08:17 UTC: build_datasets.sh + pipeline.sh launched (background). Expected: datasets ~09:30 UTC, rsync ~40 GB to lab225
  ~10:00 UTC, training done ~15:30-16:00 UTC, uploads after.
- 2026-11-09 08:36 UTC: last collector part done (648 successes in parts 432-479); c4 merged 08:43 (648 eps), Cup_visual_wide_4 + _raw on HF,
  raw deleted 08:49. 6k merge 6,648 eps / 25.4 GB; 8k merge 8,648 eps / 32.8 GB (08:44). 500 subset 09:37 (236,033 frames; split_dataset
  took ~50 min). Cup_visual_wide_500 + Cup_visual_8k on HF 09:38 (8k "upload" took 43 s: its video/parquet blobs already exist on the
  Hub from the chunk repos, LFS dedup; hash-verified).
- 2026-11-09 10:56 / 10:58 UTC: dp-cupbasket-visual-8k and dp-cupbasket-visual-wide-500 LAUNCHED on lab225 (rsync 10:05-10:55),
  ~5.0 steps/s each together -> both done ~16:30 UTC, then checkpoint upload + deletion on lab225.
- 2026-11-09 ~14:16 UTC (found by a parallel session): dp-cupbasket-visual-8k DIED at step 50k (hung 28 min in the 50k checkpoint save,
  exited without a Traceback, cause unknown); wide-500 then ran alone at 10.4 steps/s and finished 16:18 UTC (on HF 16:19, verified,
  deleted on lab225). The 8k run was RELAUNCHED from scratch 21:26 UTC (alone, 10.4 steps/s, 2 h 42 min), finished 00:12 UTC Nov 10;
  pipeline.sh uploaded it (padiredd/dp-cupbasket-visual-8k, 10 checkpoints, sha256-verified) and deleted run dir + dataset on lab225
  00:14 UTC. The dead run's dir (dp-cupbasket-visual-8k_died50k) deleted on lab225 00:20 UTC. Final train loss 0.002 for both.
- DONE. Not evaluated. Local datasets kept: visual-wide-6k (24 GB, derivable from Cup_visual_wide_1..4), visual-8k (31 GB), wide-500,
  c4, abl-visual-2k (7 GB, also on HF); scratch4 is at 97 % (122 GB free).
