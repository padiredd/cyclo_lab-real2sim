# State-noise / state-dropout training (pick-cube, 250-board, 3 cams)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/state_noise/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/state_noise/`).

Question: does making the policy rely less on joint state (proprioception) help, especially at far block x
where the 100-demo policy failed? Two runs, everything else identical to the 3-cam heavy-aug run training on
lab225 (that run is the no-noise baseline).

| run | joint noise | state dropout | image aug | output (local `checkpoints_train/`) |
|---|---|---|---|---|
| baseline (lab225) | none | none | heavy | `pick-cube-lime-sim-250-board-3cam-heavyaug-dp` |
| **A** | sigma = 1 deg on arm_l_joint1..7 | none | heavy | `pick-cube-lime-sim-250-board-3cam-heavyaug-sn1deg-dp` |
| **B** | sigma = 1 deg on arm_l_joint1..7 | 10 % of samples, same 7 dims set to 0 | heavy | `pick-cube-lime-sim-250-board-3cam-heavyaug-sn1deg-drop10-dp` |

Recipe (user's block-pick settings, unchanged from the base config): LeRobot 0.6.1 diffusion (ROBOTIS lerobot-cyclo
fork, commit 240b4a0), 100k steps, batch 8, Adam lr 1e-4 betas (0.95, 0.999) wd 1e-6, DDPM 100, 15 fps, 3 cams
(head + both wrists, stretched to 240x240), 287,504,496 params, save_freq 20k, seed 1000. Dataset
`data_local/lerobot/pick-cube-lime-sim-250-board-3cam` (250 episodes, copied from lab225).

## How the noise works
- Training only (`self.training`), on the normalised state, fresh every sample. Action targets are never touched.
- Noise is set in degrees; STATE is MIN_MAX-normalised to [-1, 1], so the per-dim std is `2 * sigma_rad / range`:

  | dim | j1 | j2 | j3 | j4 | j5 | j6 | j7 | gripper |
  |---|---|---|---|---|---|---|---|---|
  | range (deg) | 29.8 | 52.5 | 6.6 | 85.2 | 49.0 | 61.1 | 61.4 | 24.3 |
  | std, normalised | 0.067 | 0.038 | 0.303 | 0.023 | 0.041 | 0.033 | 0.033 | 0 |

- Dropout (B): per sample with p = 0.1, dims 0-6 are set to 0 (= middle of the training range), no "dropped" flag,
  so the checkpoint loads in `rollout_policy.py` unchanged.
- Gripper, right arm, head, lift, base: no noise, no dropout.
- Why 1 deg: about 1.6 cm of hand-position blur (rough estimate), keeps the reach/grasp/lift phase readable but
  not the block position to the cm. 10 % dropout follows Scalable-BC / EyeRobot 2.0.

## Files
- `lerobot-cyclo/` fork clone at 240b4a0 with the patch (`fork.patch` = `git diff`):
  `configuration_diffusion.py` new fields `state_noise_std`, `state_dropout_prob`, `state_dropout_dims`;
  `modeling_diffusion.py` `_augment_state()` called from `forward()` in training.
- `make_configs.py` writes `train_config_A.json` / `train_config_B.json` from the base config + dataset stats.
- `run_train.sh <gpu> <A|B>` launches on the host with the LeRobot env in `$LEROBOT_ENV` (the patched fork's conda/venv prefix)
  (log `checkpoints_train/<name>.log`).
- `check_augment.py` sanity check of the patch on real batches.

## Change log
- 2026-10-28: fork patched, configs written, env created (pip needs `PIP_CONFIG_FILE=/dev/null`: the user pip.conf
  lists pypi.ngc.nvidia.com, which does not resolve here).
- 2026-10-28 22:50 MST: A launched on GPU 4, B on GPU 5 (~10.7 step/s; A slowed to ~7 step/s while other Isaac jobs
  shared GPU 4).
- 2026-10-29: both finished, no errors (B 01:28, A 01:36 MST). Final loss (mean of 91k-100k, logged to 3 decimals):
  A 0.002, B 0.002, lab225 baseline 0.001. A and B track each other at every step and sit about 10-20 % above the
  baseline from 20k on. Checkpoints every 20k with training state, 17 GB per run.
