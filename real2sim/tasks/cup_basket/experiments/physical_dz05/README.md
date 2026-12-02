# Physical randomization with the table height narrowed to +-0.5 cm (cup to basket)

User request 2026-11-15: "For the physical randomization, collect 2000 trajectories and train a DP just like before, but this
time the table height will vary by 0.5 cm only." Task = cup to basket, range = +-0.5 cm (both confirmed by the user).

## What is the same and what changed

Everything is the recipe of the physical set of the ablation (`../ablation_vp/README.md`, `padiredd/Ablation_Cup_physical`,
`padiredd/dp-cupbasket-abl-physical`) except one thing:

| | old physical set | this set |
|---|---|---|
| table height offset, one value per collection part, cycled | -2, -1, 0, +1, +2 cm | **-0.5, -0.25, 0, +0.25, +0.5 cm** |
| start pose +-2 deg (both arms) | yes | yes |
| camera mount + FOV jitter (DR2_CAMERAS) | yes | yes |
| gripper randomization (`--cup_gripper_rand`) | yes | yes |
| program, seeds (60000 + part), layouts, program params (`--split_rng`) | v6, same | v6, same |
| looks, lights, cup colour | nominal | nominal |
| DP training recipe | frozen ablation recipe | the same file, only dataset / run names differ (checked) |

Because the seeds and `--split_rng` are the same, episode (part, env) of this set has the same cup / basket layout, program
parameters, start pose and gripper values as in the old physical set; only the table height differs.

## Names

| | |
|---|---|
| raw parts | `data_local/sim_demos/abl_cup_physical_dz05_pNNN` (logs `data_local/logs/abl_cup_physical_dz05_pNNN.log`) |
| LeRobot set | `data_local/lerobot/pick-cup-basket-abl-physical-dz05-2k-3cam` (exactly 2,000 successes) |
| policy | `dp-cupbasket-abl-physical-dz05` -> https://huggingface.co/padiredd/dp-cupbasket-abl-physical-dz05 |

## Files

- `collect.sh <gpu> ...`: starts collection workers (shared queue, `real2sim/tools/collect_parts.sh`). The full collector
  command is in it.
- `pipeline.sh`: unattended rest of the run: keeps the queue long enough for 2,000 successes, converts parts as they finish,
  cuts at exactly 2,000 and merges, trains on lab225, uploads the policy to Hugging Face (sha256-checked) and deletes the
  run folder on lab225. Log `data_local/logs/abl_cup_physical_dz05_pipeline.log`.
- `dp-cupbasket-abl-physical-dz05.json`: training config, made by `real2sim/tools/make_train_config.py` from the frozen base
  `block_pick/experiments/ablation_vp/train/recipe_base_dp-blockpick-2k-withoutpush.json`.
- `model_card.md`: the Hugging Face model card.

Shared-tool change: `real2sim/tools/collect_parts.sh` got an optional `PART_TIMEOUT` (seconds, passed to `run.sh --timeout`)
so that a hung Isaac Sim start cannot hold a worker for 4 hours. Unset = behaviour as before.

## Change log

- 2026-11-16 04:12 UTC: collection started on GPUs 4 and 5 (1 worker each); 04:14 UTC the user allowed GPUs 0 and 1: 3 workers
  each, 8 workers in total. Queue starts at 126 parts (what the old physical set needed).
- 2026-11-16 04:19 UTC: `pipeline.sh` started. Checked before: training config differs from `dp-cupbasket-abl-physical.json`
  only in the 4 name fields (155 fields compared); lab225's lerobot-cyclo source is identical to the local fork (487 files,
  md5); cup and basket USD files unchanged since 2026-11-03.
- 2026-11-16 04:41 UTC: first 10 parts finished (161 successes / 240, 16.1 per part; old set 15.9). Check against the old
  physical set (raw parts 1, 3, 8 downloaded from `padiredd/Ablation_Cup_physical_raw`):
  - parts 3 and 8 (table offset 0 in both sets): every episode's `obs.npz` is **bit-identical** to the old set (23/23 and
    21/21 episodes, max difference 0) -> the collector, assets and scene are unchanged since 2026-11-07;
  - part 1 (old -2 cm, new -0.5 cm): table top 0.7229 -> 0.7379 m; cup and basket layout, program parameters, start pose and
    gripper values identical for all 24 episodes; 17 successes (old 19).
  Speed: ~11 min per part on an A5000 (1 worker), ~25 min on an A40 (3 workers) -> ~25 parts per hour, collection ends
  about 09:20 UTC; the pipeline has extended the queue to 130 parts.
- 2026-11-16 09:24 UTC: collection DONE: 2,156 successes in 129 parts (16.7 per part; no part failed or timed out), queue
  closed at 2,041. Cut at part 120 (its first 4 successes) and merged 09:34 UTC:
  `pick-cup-basket-abl-physical-dz05-2k-3cam` = 2,000 episodes, 925,941 frames, 6.6 GB (old physical set: 932,734 frames).
- 2026-11-16 09:52 UTC: dataset on lab225 (40 files, 6,646,518,062 bytes, match; the copy took 17 min) and
  `dp-cupbasket-abl-physical-dz05` training there: 2,000 episodes, 925,941 frames, 287,504,496 parameters, 10.4 step/s,
  ETA ~12:35 UTC.
- 2026-11-16 12:33 UTC: training finished on lab225 (100k steps in 2 h 41 min, 10.4 step/s, final loss 0.002, no errors).
  12:37 UTC: all 10 checkpoints uploaded to https://huggingface.co/padiredd/dp-cupbasket-abl-physical-dz05 (public; root = step 100k,
  `step-10000` ... `step-90000`), every `model.safetensors` sha256 matches, run folder deleted on lab225 (training log kept at
  `~/cyclo_lab/checkpoints_train/dp-cupbasket-abl-physical-dz05.log`). Pipeline DONE.
  Still open: the policy is not evaluated; the dataset is local only (raw parts, per-part LeRobot dirs, merged set here + a
  6.2 GB copy of the merged set on lab225), not on HF.
