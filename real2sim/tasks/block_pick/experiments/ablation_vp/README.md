# Visual vs physical randomization ablation (CaP block pick)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/ablation_vp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/ablation_vp/`).

User request 2026-11-06: two 2,000-demo CaP block-pick sets, identical block placement / yaw 45 / motion, one with only
visual randomization, one with only physical randomization. "It should just be like the CaP 2k-withoutpush."
Pairing option B (user): the two new sets match each other per (part, batch, env); they are NOT paired with 2k_withoutpush
beyond each part's first batch.

## Recipe (both sets) = 2k_withoutpush
- program `cap/programs/block_pick_v1_nocomp.py` (copied from the cap-replay-check worktree; close_gripper compensate=False)
- `--noise_scale 0 --p_miss 0` (no pushes, no induced misses), 40 parts x 50 successes, seeds 40001-40040, 16 envs
- full region `--area 0.275 0.50 -0.08 0.64 --reach_profile ... --max_shoulder_dist 0.9 --reach_centre 0.006 0.228`,
  `--yaw_abs_range 0 45`, `--max_ticks 300`, SG2 + CAD gripper, wrist calib, board, table 29.25 in, 3 cameras
- `--gripper_rand` in both (open 0.157-0.258, close 0.75-0.83)

| Randomization | 2k_withoutpush | V `abl_visual` | P `abl_physical` |
|---|---|---|---|
| gripper open/close | yes | yes | yes |
| room lights DR2_LIGHTS | yes | yes | - |
| spot lights 0-3 | yes | yes | - |
| table look (nominal / colour / texture, train split) | - | yes | - |
| backdrop (real lab bakes / textures / grid) | - | yes | - |
| block colour jitter | - | yes | - |
| start pose +-2 deg | yes | - | yes |
| camera mount + FOV (DR2_CAMERAS) | yes | - | yes |
| table height -2..+2 cm (cycled per part) | yes | - (0) | yes |
| pushes | - | - | - |

## Code changes (collect_cap.py, all opt-in)
- `--dr_visual`, `--dr_physical`: the two presets above.
- `--split_rng`: one generator per stream: placement (seed), program params (seed+7919, as before), gripper, start pose,
  noise, and each scene randomizer (OwnGen wrapper). The placement reach check uses the table without `--table_dz`, so all
  table heights get the same placements. meta.json gets `pair_key = [seed, batch, env]`.

## Files
- `run_parts.sh <gpu> <queue> <V|P>`: queue worker (inside the container). `launch.sh`: host launcher.
- queues `data_local/sim_demos/abl_{visual,physical}_queue` (+ `.log`), parts `data_local/sim_demos/abl_{visual,physical}_pNNN`.

## Change log
- 2026-11-06: plan agreed (B pairing, no pushes); code + pairing check `abl_check_V` / `abl_check_P` (seed 40005, P dz +0.02, 2 batches).
- 2026-11-07 01:18 UTC: check passed (32/32 OK each, 0 pair mismatches, P table +2 cm, start pose 27/32 randomized). Full run
  launched on all 6 GPUs (user): 16 workers, GPU 0/1 x4, GPU 2-5 x2, half per set. Rolling LeRobot conversion `convert.sh`
  -> `pick-cube-cap2k-{visual,physical}-dr-yaw45-3cam`. No training until the user says.
- 2026-11-07 ~01:50 UTC: user freed GPU 5 (bottle-cap work). Its two workers were killed mid-part 12 (both sets); partial
  dirs deleted, logs kept as `logs/abl_*_p012.killed.log`. `redo.sh` (log `data_local/sim_demos/abl_redo.log`) re-runs
  part 12 of each set on the first A40 whose worker drains its queue. Now 14 workers (GPU 0/1 x4, GPU 2-4 x2).
  Parts take ~16 min (not ~26), p008 V and P both 61 ok / 3 failed.
- 2026-11-07 03:39 UTC: DONE. Both sets 40/40 parts (part 12 re-run on GPU 0), merged:
  `pick-cube-cap2k-visual-dr-yaw45-3cam` (2000 eps, 337,435 frames, 1.9 GB) and
  `pick-cube-cap2k-physical-dr-yaw45-3cam` (2000 eps, 337,850 frames, 1.5 GB). Not on HF, no training yet.

## Training (FROZEN recipe for the ablation)
`train/recipe_base_dp-blockpick-2k-withoutpush.json` = the exact config of `padiredd/dp-blockpick-2k-withoutpush`.
`train/make_configs.py` writes `dp-blockpick-cap2k-{visual,physical}-dr.json` and asserts that only dataset root/repo_id,
output_dir and job_name differ from it. Recipe: LeRobot diffusion (lerobot-cyclo fork), ResNet18 per camera (ImageNet init),
3 cams 240x240 + 22-dim state, horizon 64 / 32 executed, n_obs_steps 1, DDPM 100 steps, 100k steps, batch 32, Adam 1e-4
cosine (500 warmup), seed 1000, heavy image aug (brightness/contrast 0.6-1.4, saturation 0.3-1.7, hue +-0.1, sharpness,
affine +-10 deg / 10 % / 0.9-1.1, perspective 0.2, blur, erasing, grayscale; up to 5 per sample), no state noise.
Any further ablation run must be generated from the same base with make_configs.py (do not edit the recipe).
`train/pipeline.sh` (log `checkpoints_train/ablation_vp_pipeline.log`): rsync + launch both on lab225 (4090, together),
watch, upload all checkpoints to padiredd/<run>, sha256 check, delete on lab225. Card entries in region10k/train/upload_dp_runs.py.
- 2026-11-07 ~03:50 UTC: launched (user: "launch these on lab225 for Diffusion Policy with heavy data aug; recipes fixed").
- 2026-11-07 03:52 UTC: pipeline's launch check matched its own ssh command (no run started); both runs started by hand (fixed in pipeline.sh). Training at ~5 step/s each, ETA ~09:25 UTC. Watch/upload part of the pipeline unaffected.
- 2026-11-07 ~04:05 UTC round 2 (user): two more sets, same recipe/seeds/--split_rng: **B `abl_both`** = --dr_visual
  --dr_physical + table dz cycling (same per-episode visual draws as V and physical draws as P), **N `abl_none`** = no
  visual/physical DR (gripper randomization only, table 29.25 in). 14 workers on GPUs 0-4 (GPU 5 = user's bottle cap).
  `SETS="both:B none:N" launch.sh`, `SETS="abl_both abl_none" convert.sh` (log data_local/lerobot/ablation_vp_round2_convert.log)
  -> `pick-cube-cap2k-both-dr-yaw45-3cam`, `pick-cube-cap2k-no-dr-yaw45-3cam`.
- 2026-11-07 04:07 UTC: V/P LeRobot sets uploaded PUBLIC as padiredd/Ablation_Block_visual and padiredd/Ablation_Block_physical (user names), every file hash-verified, local copies kept; in HF collection 2026-11-06 (AZ). upload_datasets.py got --repo_names.
- 2026-11-07 04:15 UTC: raw parts uploaded PUBLIC as padiredd/Ablation_Block_visual_raw (10,616 files, 18.2 GB) and padiredd/Ablation_Block_physical_raw (10,616 files, 14.4 GB), size-verified (upload_raw.py groups), local raw kept.
- 2026-11-07 04:27 UTC: the pipeline's watch loop had died (pipeline.sh edited while running -> bash syntax error); restarted with WATCH_ONLY=1. Never edit a running bash script.
- 2026-11-07 06:20 UTC: round 2 DONE: pick-cube-cap2k-both-dr-yaw45-3cam (2000 eps, 337,834 frames, 1.9 GB), pick-cube-cap2k-no-dr-yaw45-3cam (2000 eps, 337,368 frames, 1.5 GB). Not on HF, not trained yet.
- 2026-11-07 ~07:45 UTC (user): both/none -> HF (Ablation_Block_both / _none + _raw) via upload_round2.sh, local copies deleted once
  verified; TRAINING ON SOL now: dp-blockpick-cap2k-both-dr (job 653516), dp-blockpick-cap2k-no-dr (job 653517), grp_hbenamor A100,
  train/train_dp_sol.sbatch. Same frozen config JSON (user: "the training recipe has to stay the same across platforms"):
  lerobot-cyclo source identical on lab225 and Sol (all 487 .py files, md5), torch 2.11 / torchvision 0.26 / diffusers 0.35.2 /
  av 15.1 on both (cu128 vs cu130 builds); Sol lacks torchcodec -> sbatch passes --dataset.video_backend=pyav; pyav and torchcodec
  decode bit-identical frames on these datasets (max |diff| 0.0, 3 cams). Datasets rsynced, file count + bytes checked.
- 2026-11-07 07:50 UTC: sol_upload.sh watches the two Sol runs; on completion copies all checkpoints (pretrained_model only) back, uploads to padiredd/<run>, sha256-verifies, deletes the local copy (Sol copy kept).
