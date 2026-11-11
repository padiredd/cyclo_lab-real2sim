# Diffusion policies on the regiondr10k set (2026-11-02)

User: "start training DPs on the DR dataset", "launch one with data aug and state noise too", "launch two training on
GPU4 and other one on GPU 3". Data: data_local/lerobot/pick-cube-topdown-region10k-dr-dr2-3cam (= HF
padiredd/pick-cube-topdown-region10k-dr-dr2-3cam, 10,000 eps, 1,695,003 frames, dr2 + backdrop/table/block DR).

Each run copies an evaluated run's recipe and only swaps the data (`make_configs.py`), so it compares one-to-one:

| run (GPU) | recipe copied from | image aug | state noise | data |
|---|---|---|---|---|
| A dp-blockpick-fullregion-dr-dr2 (3) | dp-blockpick-fullregion-dr2 | heavy | none | DR set |
| C dp-blockpick-fullregion-dr-dr2-statenoise (4) | dp-blockpick-fullregion-dr2-statenoise | heavy | 1 deg left arm (from DR-set min/max) | DR set |
| B dp-blockpick-cotrain-dr-real075-statenoise (4) | dp-blockpick-cotrain-real075-statenoise | heavy | 1 deg left arm (from merged min/max) | DR set + 14 real eps, alpha 0.75 real |

B's data: `cotrain_real/merge_sim_real.py --sim data_local/lerobot/pick-cube-topdown-region10k-dr-dr2-3cam --out
data_local/lerobot/pick-cube-region10k-dr-dr2-plus-real-lime-3cam` (10,014 eps, real = 10000-10013, split episode 10000).
All: 100k steps, batch 32, save every 10k, DDPM, 288M params. Launch:

    CUDA_VISIBLE_DEVICES=<gpu> WANDB_MODE=disabled HF_HUB_OFFLINE=1 PATH=<lerobot-cyclo env>/bin:$PATH \
      nohup lerobot-train --config_path=real2sim/tasks/block_pick/experiments/regiondr10k/train/<run>.json > checkpoints_train/<run>.log 2>&1 &

`prune_optimizer.sh <runs>` deletes optimizer states of all but the newest checkpoint (log checkpoints_train/regiondr10k_prune.log).

## Change log
- 2026-11-02 01:57 UTC: A (GPU 3) and C (GPU 4) started; A 5.65 step/s (~4.8 h).
- 2026-11-02 02:00 UTC: B first started on GPU 5, stopped after ~2 min (user: two runs on GPU 4, one on GPU 3; log kept as
  data_local/scratch_claude/dp-blockpick-cotrain-dr-real075-statenoise.gpu5_aborted.log) and restarted on GPU 4.
  Sampler: pool A (real) 2,555 frames p 0.75 | pool B (sim) 1,625,003 frames p 0.25. C and B share GPU 4 at ~2.7 step/s each (~10 h).
- 2026-11-02 02:10 UTC: C moved to lab225 (user: "launch C in lab225"): local C (GPU 4, step ~2000) stopped, log kept as
  data_local/scratch_claude/dp-blockpick-fullregion-dr-dr2-statenoise.local_gpu4_aborted.log; lab225 downloaded the DR set
  from HF (60/60 files match), C running on the 4090 at 10.4 step/s (~2 h 40 min), pruner there. B alone on GPU 4 now.
  lab225 cleanup (user: clear models that are on HF): 5 run dirs whose every model.safetensors sha256 matched an HF file deleted
  (cotrain-real075, 250-board 3cam/wrist, 100-leftcam, 20x25-rt) -> 24 -> 66 GB free; blue-cylinder models (not on HF) kept.
- `upload_when_done.sh` (setsid, log checkpoints_train/regiondr10k_upload.log): uploads each run when complete (A, B from here,
  C from lab225 with the token on stdin) via region10k/train/upload_dp_runs.py (RUNS_DR entries added).
