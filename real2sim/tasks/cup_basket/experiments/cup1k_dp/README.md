# cup1k_dp: two DPs on the first 1,011 CaP cup-to-basket demos (2026-11-03)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/cup_basket/experiments/cup1k_dp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/cup_basket/experiments/cup1k_dp/`).

User (21:44 UTC): "put these 1000 episodes to train on lab225. Just like the CaP policy for the block pick" -> the same pair as
cap2k_dp: (1) DP with heavy image aug on the sim demos, (2) co-training DP with the real demos at alpha 0.75.

| run (HF padiredd/<run>) | data |
|---|---|
| dp-cupbasket-cap1k | pick-cup-basket-cap1k-3cam: 1,011 successes from the 60 cup2k_v3 parts finished at 21:44 UTC (parts.txt) |
| dp-cupbasket-cap1k-cotrain-real075 | pick-cup-basket-cap1k-plus-real-3cam: same + 19 real demos (omkarpatil/pick-cup-and-place-on-basket, 240 set), alpha 0.75 real, split 1011 |

Recipe = real_only_dp/dp-cupbasket-real.json (fullregion-dr2: heavy aug, no state noise, 100k steps, batch 32, ResNet18 x 3 cams
240x240, DDPM 100, horizon 64 / 32, seed 1000), data swapped (make_configs.py). User (21:46 UTC): sim run on lab225, the co-training run on ASU Sol (needs `ssh -fN sol` login with Duo first).
Task string as the real set: "pick up the blue cup with the left hand, hand it to the right hand, and place it on the basket".

pipeline.sh (log checkpoints_train/cup1k_pipeline.log): to_lerobot.py per part (12 parallel, failures left out) -> merge_parts.py
-> cotrain_real/merge_sim_real.py -> configs -> rsync -> launch on lab225 -> prune / upload all checkpoints / sha256 verify /
delete on lab225. Card text: CUP1K entries in region10k/train/upload_dp_runs.py.

## Change log
- 21:44 UTC: format test on p007 (20 eps, 3 min): features, shapes and names identical to the real 240 set. Pipeline started.
- 21:46 UTC: user: dp-cupbasket-cap1k on lab225, dp-cupbasket-cap1k-cotrain-real075 on Sol. pipeline.sh now launches only the sim run
  (the merged sim+real set is still built locally for Sol). A restart briefly ran two converters at once; both were killed,
  half-written parts removed, pipeline restarted 21:46:45 UTC (only p007 kept).
- ~22:10 UTC: Sol set up for the co-training run: the existing env /scratch/padiredd/cyclo_dp/.venv (lerobot-cyclo, editable,
  state-noise patch) got the co-training patch (4 files from real2sim/infra/lerobot-cyclo; originals in
  /scratch/padiredd/cyclo_dp/src/pre_cotrain_backup). sol/train_dp_hbenamor.sbatch = the old train_dp_a100.sbatch with
  account grp_hbenamor / QOS public, 1 A100, 24 h. sol/launch_sol.sh (log checkpoints_train/cup1k_sol.log) waits for the merge,
  rsyncs the merged set to /scratch/padiredd/cyclo_dp/repo, submits, polls every 10 min, uploads all checkpoints from Sol.
- 22:20 UTC: Sol job 391703 died after 3 min: torchcodec is not in the Sol env (built for pyav). The Sol config now uses
  video_backend pyav (as the earlier Sol runs); resubmitted as job 392256; launcher restarted with WATCH_ONLY=1.
- 23:40 UTC (another Claude session on this machine): cancelled 392256 (data loading on /scratch fell to 11 smp/s),
  sbatch now stages the dataset on node-local /tmp (21 s) -> job 397959 resumed from 010000 at ~250 smp/s (~8 steps/s).
- 23:53 UTC: launch_sol.sh had quit on an empty squeue reply; now reads the state from sacct, follows job_id changes; restarted.
