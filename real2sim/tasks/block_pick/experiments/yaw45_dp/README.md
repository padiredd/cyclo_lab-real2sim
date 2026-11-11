# yaw45_dp: DPs on the 2000-demo yaw +-45 motion-planner set (2026-11-03)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/yaw45_dp/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/yaw45_dp/`).

User: "upload those checkpoints [real-only runs] to huggingface ... Then make space on lab225, and launch: 1. Diffusion Policy
with heavy data aug for the 2000 motion planner data, 2. Co train DP with 2000 episode data and real world pick cube data with
alpha = 0.75 for the real world demos".

| run (HF padiredd/<run>) | data | sampling |
|---|---|---|
| dp-blockpick-yaw45-2k | data_local/lerobot/pick-cube-topdown-yaw45-2k-full-dr2-3cam (2000 eps, 343,765 frames) | uniform |
| dp-blockpick-yaw45-2k-cotrain-real075 | data_local/lerobot/pick-cube-yaw45-2k-full-dr2-plus-real-lime-3cam (2000 sim + 14 real = 2014 eps, 346,418 frames, real = eps 2000-2013) | CotrainMixSampler, alpha 0.75 real |

Sim data: 40 parts yaw45_p001-040 (data_local/sim_demos), full region, dr2, table dz cycling, block |yaw| uniform 0-45 deg with
random sign (collect.py --yaw_abs_range 0 45). Real data: omkarpatil/pick-lime-block minus aborted ep 8, in sim format
(cotrain_real/real_to_sim_format.py). Merge: cotrain_real/merge_sim_real.py --sim <yaw45 set> --out <merged>.

Recipe for both = region10k/train/dp-blockpick-fullregion-dr2.json (heavy image aug, no state noise, 100k steps, batch 32, save
every 10k, ResNet18 x 3 cams at 240x240, DDPM 100, horizon 64 / 32, seed 1000), data swapped by make_configs.py.
State noise is OFF in both (it hurt at 10K scale, see the 2026-11-02 region eval), so the two runs differ only by the real data.
Note: the earlier co-training runs (dp-blockpick-10k-cotrain-real075-statenoise etc.) had 1 deg state noise; this one does not.

## Files
- make_configs.py -> dp-blockpick-yaw45-2k.json, dp-blockpick-yaw45-2k-cotrain-real075.json
- launch_and_upload.sh (local bg, log checkpoints_train/yaw45_upload.log): rsync both sets to lab225, wait for the real-only
  watcher to upload dp-blockpick-real, sha256-verify dp-blockpick-real / dp-cupbasket-real on HF and delete them on lab225,
  launch both runs together on the 4090, prune optimizer states, upload ALL checkpoints when a run completes, sha256-verify,
  delete the run on lab225.
- Card text for both runs: entries added to region10k/train/upload_dp_runs.py (YAW, YAW_HW).

## Change log
- 2026-11-03 09:08 UTC: merged sim + real locally (OK: 2014 episodes, split 2000). Configs written. Launcher started 09:12 UTC.
- 09:17-09:19 UTC: both sets on lab225; both runs launched together (each ~5 step/s with the GPU shared, ETA ~5.5-6 h,
  17 GB GPU total). Sampler log: pool A (real, eps >= 2000) 2,555 frames p 0.75 | pool B (sim) 329,765 frames p 0.25.
- 09:17 UTC BUG: verified_on_hf fed the hash list via `<<<` AND the Python script via a heredoc on the same stdin, so Python
  never saw the hashes and always said "no" (nothing was deleted; the hashes did match HF). Fixed (hashes passed in env
  REMOTE), tested (both real-only runs -> yes, an un-uploaded run -> no); first launcher stopped after both launches and
  restarted with WATCH_ONLY=1 (skips data/launch). 09:20 UTC: dp-blockpick-real and dp-cupbasket-real verified and deleted
  on lab225 -> 150 GB free. (cap/train/lab225_space.sh has the same `<<<` + heredoc pattern.)
