# Diffusion policies on the full region10k set (2026-11-01)

User: "put two Diffusion Policy to train with data augmentation", then "use A5000s" (Sol jobs 188750-188753 cancelled).
Data: data_local/lerobot/pick-cube-topdown-region10k-full-dr2-3cam (= HF padiredd/pick-cube-topdown-region10k-full-dr2-3cam),
11,710 eps, 1,984,945 frames, 3 cams 240x240.

| run (GPU) | config | image aug | joint-state noise |
|---|---|---|---|
| dp-blockpick-fullregion-dr2 (3) | dp-blockpick-fullregion-dr2.json | heavy | none |
| dp-blockpick-fullregion-dr2-statenoise (4) | dp-blockpick-fullregion-dr2-statenoise.json | heavy | 1 deg, left arm joints |

Recipe = the earlier top-down DPs (ResNet18 x 3 cams, n_obs 1, horizon 64, 32 action steps, DDPM, Adam 1e-4, cosine,
288M params) except batch 32, 100k steps (3.2M samples = 1.6 epochs), 16 workers, checkpoint every 10k, torchcodec.
Configs made from real2sim/infra/sol/dp/configs/reg_hvy*.json (make_sol_configs.py reg) with local video backend/output dir.

    CUDA_VISIBLE_DEVICES=3 WANDB_MODE=disabled HF_HUB_OFFLINE=1 PATH=<lerobot-cyclo env>/bin:$PATH \
      nohup lerobot-train --config_path=real2sim/tasks/block_pick/experiments/region10k/train/<run>.json > checkpoints_train/<run>.log 2>&1 &

Disk (scratch4 at 99 %): `prune_optimizer.sh` deletes the optimizer state of every checkpoint except the newest (log
checkpoints_train/region10k_prune.log).

## Change log
- 2026-11-01 08:55 UTC: both started; 5.7 step/s each (183 samples/s, GPU mem 7.8 GB, data_s 0.003) -> ~4.9 h, done ~13:50 UTC.
- 2026-11-01 ~12:00 UTC on: slowed to ~4.2 step/s while sharing GPUs 3/4 with the regiondr10k collectors.
- 2026-11-01 14:32 / 14:35 UTC: both FINISHED (statenoise 5 h 37 min, dr2 5 h 40 min), final loss 0.002 each, no Traceback,
  checkpoints 010000-100000. Uploaded with `upload_dp_runs.py` (public; root = step 100k, step-10000 .. step-90000
  folders, pretrained_model only, model card) to https://huggingface.co/padiredd/dp-blockpick-fullregion-dr2 and
  https://huggingface.co/padiredd/dp-blockpick-fullregion-dr2-statenoise; added to the 2026-11-01 HF collection.
