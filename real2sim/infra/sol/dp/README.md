# Diffusion-policy training on ASU Sol (2026-10-31)

User: "launch more diffusion policies on the A100, utilize it more". Sol's public partition has A100 80 GB nodes and two
nodes of A100 20 GB MIG slices (16 each); a DP run needs ~6 GB, so each run gets its own 20 GB slice.

Layout on Sol: `/scratch/padiredd/cyclo_dp/` = `src/` (fork tarball at 240b4a0, fork.patch, req.txt = the local lab env
pins minus torch/torchcodec), `lerobot-cyclo/` (patched fork), `.venv/` (Python 3.12, torch 2.11 cu128 or 2.10, pyav
decoding, no torchcodec), `repo/` (a minimal repo layout: `data_local/lerobot/<sets>`, `real2sim/infra/sol/dp/configs`,
`checkpoints_train/`), `sbatch/` (job scripts + `build_job_id`). Slurm logs in `/scratch/padiredd/slurm_logs/dp_*.out`.

| file | purpose |
|---|---|
| `build_dp_env.sbatch` | CPU job: unpack + patch the fork, build the venv, check the state-noise patch loads |
| `train_dp.sbatch` | `sbatch --job-name=<run> [--dependency=afterok:<build>] train_dp.sbatch <config>`; 1 MIG slice, 8 CPUs, 12 h |
| `make_sol_configs.py` | writes `configs/*.json` from the top-down heavy-aug base config (100k steps, batch 8, ckpt 20k) |

Runs (configs/<name>.json -> checkpoints_train/sol-<name>-dp on Sol):

| run | demos | image aug | 1 deg state noise | question |
|---|---|---|---|---|
| dr_hvy_sn1 | DR set (timing + visual randomization) | heavy | yes | does adding aug + noise to the 100 % model hurt or help under randomization |
| dr_noaug_sn1 | DR set | none | yes | the 41/41 recipe plus state noise |
| rt_hvy_sn1 | fix set (randomized timing, clean visuals, area x 0.28-0.48) | heavy | yes | the combination of both fixes |
| rt_noaug | fix set | none | no | does heavy aug matter once the timing is fixed (vs the lab225 rt heavy-aug run) |

## Change log
- 2026-10-31 00:15 UTC: build job 67038360 submitted (sc007); dr_hvy_sn1 = 67038362, dr_noaug_sn1 = 67038364 queued with
  `afterok` on the build. The rt runs are submitted by `data_local/scratch_claude/sol_rt_chain.sh` once pipeline E's v3
  conversion finishes (log `sol_rt_chain.log`). Datasets copied: clean (329 MB), DR (461 MB); rt follows.
- GR00T DR run (Sol 67032178) reached its first steps at 00:12 UTC: 0.68 s/step with 16 CPUs / 8 workers (smoke test
  was 4.9 s/step) -> 100k steps ~19 h, not 5.6 days.
- 00:20 UTC: build 67038360 FAILED: after torch 2.11.0+cu128 / torchvision 0.26.0+cu128, a req.txt dependency re-resolved
  torch to 2.12.1 (PyPI, CUDA 13 runtime) -> "operator torchvision::nms does not exist". Fix: install torch + torchvision
  LAST with --reinstall --no-deps from the cu128 index. Resubmitted as 67039734; DP jobs re-queued behind it:
  dr_hvy_sn1 67039735, dr_noaug_sn1 67039736, rt_hvy_sn1 67039771, rt_noaug 67039772 (the rt chain had submitted
  67039622/67039625 against the failed build; those were cancelled by Slurm). rt set (500 eps, 83,472 frames) is on Sol.
- 00:30 UTC: build 67039734 FAILED too (torch cu128 reinstalled with --no-deps -> libcudart.so.12 missing). Fix: reinstall
  torch + torchvision WITH deps from the cu128 index as the last step. Resubmitted on the htc partition (faster CPU
  scheduling) as 67039992: COMPLETED (torch 2.11.0+cu128, torchvision ops OK, state-noise patch present).
  DP jobs behind it: dr_hvy_sn1 67039993, dr_noaug_sn1 67039994, rt_hvy_sn1 67039996, rt_noaug 67039997.
- 00:43 UTC: dr_noaug_sn1 67039994 died at dataset load: two jobs on the same dataset raced on the shared HF datasets
  parquet cache (FileNotFoundError on a .inc temp file, then an offline Hub lookup). train_dp.sbatch now sets a per-job
  HF_DATASETS_CACHE ($D/ds_cache/<job>). Resubmitted dr_noaug_sn1 = 67041222, rt_noaug = 67041223 (the pending 67039997
  was cancelled). dr_hvy_sn1 67039993 (sg048) and rt_hvy_sn1 67039996 (sg049) are running.
- 00:50 UTC: rt_noaug 67041223 cancelled (user: no point training the clean-visual set without image augmentation).
- 03:45 UTC (user: "upload only if the whole run is complete"): `upload_completed_runs.py` runs detached on the host
  (log data_local/scratch_claude/upload_completed_runs.log, state uploaded_runs.json). Every 10 min it checks each run;
  only a COMPLETED run (all 100k steps) is copied back and uploaded, all checkpoints at once. Repo names:
  DP dr_hvy_sn1 -> dp-blockpick-dr-statenoise, rt_hvy_sn1 -> dp-blockpick-varied-timing-statenoise,
  dr_noaug_sn1 -> dp-blockpick-dr-noaug-statenoise; GR00T 67032178 -> groot-blockpick-dr-defaultaug,
  clean_hvy_sn1 -> groot-blockpick-clean-run2, rt_hvy_sn1 -> groot-blockpick-varied-timing, dr_hvy_sn1 -> groot-blockpick-dr;
  the local GPU-1 GR00T run -> groot-blockpick-clean (adds 40k-100k beside the existing step-20000).
  Sol checks need the ssh socket; failed rounds are retried.
- 04:40 UTC (user): the two DR-set GR00T 20k checkpoints uploaded now (exception to the complete-run rule) as
  padiredd/groot-blockpick-dr-statenoise (heavy aug + 1 deg state noise) and padiredd/groot-blockpick-dr-defaultaug (repo default
  aug, no noise), step-20000/ + modality_config/, card in the groot-blockpick-clean format. GR00T repos with state noise now carry
  `-statenoise` (as the DP repos): groot-blockpick-varied-timing-statenoise, groot-blockpick-clean-run2-statenoise. Watcher restarted
  with the new names and card (skips steps already in a repo).
- 19:14 UTC (user: "arrange the checkpoints on huggingface by a folder by date"; chose Collections, Arizona dates, public):
  `hf_collections.py` creates one public HF Collection per Arizona (MST) date titled `YYYY-MM-DD` and adds every padiredd
  model/dataset repo created that day (from 2026-10-28 on) with a note (recipe + eval numbers, `NOTES` dict). Idempotent.
  Created 2026-10-28 (1), 2026-10-29 (7), 2026-10-30 (12). Runs detached with `--watch` (every 10 min, log
  data_local/scratch_claude/hf_collections.log), so new uploads land in their day automatically; the upload watcher was
  left untouched (it was mid-upload). Private repos in a public collection stay hidden from others.
- 19:16 UTC (user: "make new runs public by default too"): all model upload scripts now `create_repo(private=False)`
  (upload_completed_runs.py + data_local/scratch_claude/upload_*.py; the running watcher keeps its old code until restarted).
  hf_collections.py also flips any private model repo (from 2026-10-28 on, not in KEEP_PRIVATE) to public each round, so the
  watcher's next GR00T repos go public within 10 min. Made public now: groot-blockpick-dr-defaultaug and the three
  dp-blockpick-*-statenoise. Datasets untouched (pick-cube-topdown-25cm-500-3cam stays private).
- 2026-10-31 22:04 UTC: deleted local data_local/sol_ckpts copies of the 4 Sol GR00T runs (71 GB); verified every file is on HF (padiredd/groot-blockpick-*, all 5 steps each). Re-download from HF for evals.
- 2026-10-31 22:12 UTC: disk cleanup. Deleted local DP checkpoints that are on HF (13 folders in checkpoints/ + checkpoints_train/, file-by-file size check; two train.logs recovered from lab225 into data_local/dp_train_logs/), optimizer.pt of local GR00T checkpoint-20000/40000, and git's staged-data copies (git reset + gc + lfs prune, .git 73 GB -> 0.5 GB). Disk 133 -> 263 GB free. Re-download checkpoints from HF for evals.
- 2026-11-01 08:55 UTC (user: "put two Diffusion Policy to train with data augmentation"): two runs on the full region10k set
  (padiredd/pick-cube-topdown-region10k-full-dr2-3cam, 11,710 eps, 1.98M frames, rsynced to repo/data_local/lerobot/):
  reg_hvy (heavy image aug) and reg_hvy_sn1 (heavy aug + 1 deg left-arm joint-state noise, the training-time reading noise
  deferred from dr2). Same DP recipe as before (resnet18, n_obs 1, horizon 64, 32 action steps, DDPM, lr 1e-4) but batch 32,
  100k steps (3.2M samples = 1.6 epochs), 16 workers, save every 10k. New `train_dp_a100.sbatch`: a FULL A100 (MIG slice too
  slow for batch 32), 16 CPUs, 96 GB, 16 h (class QOS refuses longer), resumes from checkpoints/last if present; each run
  has one afterany follow-up job that resumes if 16 h was not enough. Submission: data_local/scratch_claude/sol_reg_submit.sh.
- 2026-11-02 (user): renamed HF repos: fullregion-dr2 -> dp-blockpick-10k, fullregion-dr2-statenoise -> dp-blockpick-10k-statenoise, cotrain-real075-statenoise -> dp-blockpick-10k-cotrain-real075-statenoise, fullregion-dr-dr2 -> dp-blockpick-10k-table-texture, fullregion-dr-dr2-statenoise -> dp-blockpick-10k-table-texture-statenoise, cotrain-dr-real075-statenoise -> dp-blockpick-10k-table-texture-cotrain-real075-statenoise (cards + hf_collections NOTES updated, watcher restarted).
