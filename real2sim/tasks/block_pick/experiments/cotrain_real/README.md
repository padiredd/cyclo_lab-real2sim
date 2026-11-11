# cotrain_real: sim + real co-training of the block-pick DP (2026-11-01)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/cotrain_real/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/cotrain_real/`).

User request: co-train the 10K sim set with the real demos of https://huggingface.co/datasets/omkarpatil/pick-lime-block,
alpha = 0.75 for real, 1 - alpha = 0.25 for sim; train on lab225 with state noise and heavy data augmentation.

## Pipeline (run from the repo root)
1. `convert_real.sh`: real Cyclo recordings (mcap + mp4) -> LeRobot v3.0 with the lab's converter (Omkar's
   `/mount/scratch4/omkar/datasets/vla_tools/convert_cyclo.py` over ROBOTIS `cyclo_intelligence`), 3 cams.
   Input `data_local/cotrain_real/raw` = the 15 HF episodes minus episode 8 (aborted, no grasp; see
   `reports/real_align`) -> 14 episodes, 2,653 frames. mcap readers pip-installed into
   `data_local/cotrain_real/pydeps` so the training env is untouched.
2. `real_to_sim_format.py`: rewrite with exactly the sim set's features: state 22 / action 16 unchanged, cam_left_head /
   cam_left_wrist / cam_right_wrist stretched to 240x240 (INTER_AREA, as for sim), same AV1 encoder, cam_right_head
   dropped. -> `data_local/cotrain_real/lerobot/pick-lime-block-real-240`.
3. `merge_sim_real.py`: sim (11,710 eps) then real (14 eps) -> one dataset
   `data_local/lerobot/pick-cube-region10k-full-dr2-plus-real-lime-3cam`; real = the last 14 episodes. Only the
   robot_type equality check of aggregate_datasets is relaxed (sim "ffw_sg2_rev1_sim" vs real "ffw_sg2_rev1").
4. `make_config.py` -> `dp-blockpick-cotrain-real075-statenoise.json`.

## Mixing (patch in the LeRobot fork, `real2sim/infra/lerobot-cyclo`, copied to lab225 ~/src/lerobot-cyclo)
- `DatasetConfig.cotrain_alpha` / `cotrain_split_episode` (configs/default.py).
- `datasets/sampler.py: CotrainMixSampler`: each draw is from episodes >= split (real) with probability alpha, else from
  the rest (sim), uniform over that pool's valid frames (same drop_n_last_frames as the default sampler), with
  replacement; epoch = len(dataset) draws; deterministic in (seed, epoch), resume-exact.
- `scripts/lerobot_train.py`: uses it when cotrain_alpha is set, otherwise the default EpisodeAwareSampler (existing
  configs unchanged).
- Unit test (1000 x 170 + 14 x 190 frame episodes): 75.1 % real, no frame within drop_n_last_frames of an episode end,
  all real frames reached, resume from a saved offset reproduces the stream exactly.
- With batch 32: ~24 real + ~8 sim samples per step; over 100k steps each real frame is seen ~900 times.

## Training recipe
Same as the local `dp-blockpick-fullregion-dr2-statenoise` run: DP ResNet18 x 3 cams, n_obs 1, horizon 64 / 32 action
steps, DDPM 100, Adam 1e-4 cosine, batch 32, 100k steps, save every 10k, heavy image aug (colour, sharpness, affine,
perspective), 1 deg noise on the 7 left-arm joint states (normalized units recomputed from the merged set's min/max).
Normalization stats: the merged set's frame-weighted stats (min/max = union of sim and real, so the real gripper
range 0.13-1.2 is covered).

Not changed (decide later if needed): real gripper command scale (real open/close ~0.13 / 0.85-1.2 vs sim 0.21 / 0.79),
real start pose / tilted grasps (see `reports/real_align`). The policy has no sim/real flag.

## Change log
- 2026-11-01 ~10:50 UTC: converted real (14 eps, 2,653 frames); rewrite to sim format; sampler patch + unit test;
  patch copied to lab225 (its 4 touched files were identical to upstream HEAD before the copy).
- 2026-11-01 11:13 UTC: merged set 11,724 eps (real = 11710-11723), 1,987,598 frames; sim/real check image OK (same
  camera framing). Local -> lab225 rsync was ~7 MB/s, so lab225 downloaded the sim set from HF (68 s) and ran the same
  merge: every file md5-identical to the local merge except meta/stats.json (identical values, number formatting only).
- 2026-11-01 11:20 UTC: LAUNCHED on lab225 (4090): `checkpoints_train/dp-blockpick-cotrain-real075-statenoise` (+ .log),
  config `real2sim/tasks/block_pick/experiments/cotrain_real/dp-blockpick-cotrain-real075-statenoise.json`. Sampler log: pool A (real) 2,555
  frames p 0.75 | pool B (sim) 1,902,975 frames p 0.25. 10.4 step/s, 9.3 GB GPU, ETA ~2 h 40 min. No optimizer pruning
  (10 full checkpoints ~35 GB fit in lab225's 56 GB free).
- 2026-11-01 14:00 UTC (07:00 MST): FINISHED, 100k steps in 2 h 40 min, final loss 0.002, no Traceback, checkpoints
  010000-100000 (33 GB with optimizer states, kept on lab225).
- 2026-11-01 14:04 UTC: uploaded from lab225 to https://huggingface.co/padiredd/dp-blockpick-cotrain-real075-statenoise
  (public; root = step 100k, step-10000 .. step-90000 folders, pretrained_model only, 72 files / 11.5 GB, model card) with
  `real2sim/tasks/block_pick/experiments/region10k/train/upload_dp_runs.py`; added to the 2026-11-01 HF collection.
