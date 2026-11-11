# Domain-randomized 250-demo set + 3-cam policy (2026-10-29)

> Record of a finished run: configs and results only. The run's own scripts (pipelines, launchers, watchers) were removed in the 2026-11-11 cleanup; the shared tools in `real2sim/tools/` replace them. Originals: `git show pre-cleanup-2026-11-11:real2sim/tasks/block_pick/experiments/dr_train/<file>` (list: `git ls-tree pre-cleanup-2026-11-11 real2sim/tasks/block_pick/experiments/dr_train/`).

User's request: add camera jitter, block-look jitter and trajectory variation to the DR (no distractors), collect 250
demos in the same 10 x 10 cm box as the 250-board set, train with all three cameras on GPU 3, **no image augmentation**.

| stage | what | output |
|---|---|---|
| collect | `collect.py --board --dr --centre 0.48 0.19 --jitter 0.05 --max_ticks 400 --seed 6 --episodes 250 --num_envs 16`, GPU 3, container | `data_local/sim_demos/pick_cube_lime_250_board_dr` (+ `.log`) |
| convert | `to_lerobot.py --with_head --resize 240 240`, task "pick up the lime green block with the left arm", host env `lerobot-cyclo` | `data_local/lerobot/pick-cube-lime-sim-250-board-dr-3cam` |
| train | `lerobot-train --config_path=train_config_dr_3cam.json`, GPU 3, host | `checkpoints_train/pick-cube-lime-sim-250-board-dr-3cam-dp` (+ `.log`) |

`--dr` = backdrop (real/texture), table look, lights, camera mounts + FOV, block colour/roughness, trajectory timing
and path (details in `../README.md`, "Surroundings randomization").

Training config = the 3-cam recipe used for the state-noise runs (`../state_noise/train_config_A.json`: LeRobot 0.6.1
diffusion, ROBOTIS fork, 100k steps, batch 8, Adam 1e-4 (0.95, 0.999) wd 1e-6, DDPM 100, 15 fps, 3 cams at 240x240,
seed 1000, save_freq 20k) with only these changes: dataset, output dir/job name, `image_transforms.enable = false`,
no state noise / dropout (the fork's patch is off when those are empty).

`run_pipeline.sh` runs the three stages in order, detached (`setsid nohup`), and logs to `pipeline.log`.

## Change log
- 2026-10-29 00:40 MST: `--rand_cameras`, `--rand_cube`, `--rand_traj` added (collect_config.py, scene_rand.py,
  grasp_planner.py, scene.py, collect.py, rollout_policy.py). Smoke set `pick_cube_dr2_smoke` (16 envs, seed 5,
  GPU 3): 16/16 successes, 133-191 ticks; camera/cube jitter visible in first frames.
- 00:47: `imageio` installed in the lerobot-cyclo env (converter needs it). Smoke conversion OK (16 eps, 3 x 240x240);
  40-step training smoke on it OK (augmentation off, checkpoint saved).
- 00:51: pipeline launched (collection on GPU 3).
- 01:05: `rollout_policy.py` now feeds whichever cameras the checkpoint was trained on (head + wrists for 3-cam),
  stretching each view to its training shape with cv2 INTER_AREA as `to_lerobot.py --resize` did. Test: state-noise
  run A's 60k checkpoint, 8 episodes, DDIM-10, board, 10x10 box: 8/8 picked
  (`rollouts/pick_cube/tests/test_3cam_A60k`). Evals planned: DDPM + DDIM-10, 50 episodes, clean state (user).
- 01:30: collection done, 250 kept (255/256 attempts succeeded). Conversion started.
- 01:45: evals launched (user: "run the rollouts for the checkpoints that train"), all 50 episodes DDPM (video) +
  DDIM-10 (no video), `--board --centre 0.48 0.19 --jitter 0.05`, seed 0 so every model sees the same blocks:
  `run_evals_AB.sh` (A on GPU 4, B on GPU 5, now) and `run_evals_rest.sh` (copies the lab225 finals to
  `checkpoints/<run>/pretrained_model`; GPU 4: 3-cam baseline after A, then the DR model once trained; GPU 5:
  wrist-only after B; progress in `evals.log`). Outputs `rollouts/pick_cube/board250_{3cam_sn1deg,
  3cam_sn1deg_drop10,3cam_baseline,wrist,dr_3cam}_{ddpm50,ddim10_50}/summary.json`.
- 02:15: DDPM: 3-cam baseline 47/50, wrist-only 22/50. Wrist-only: block visible in the first left-wrist frame in all
  50 episodes, but x 0.49-0.53 picks 1/18 (near x 0.43-0.46: 13/19). User: re-run wrist-only on a +-3 cm box ->
  `run_evals_wrist_box3.sh` (centre 0.48, 0.19, +-3 cm, GPU 5 after its DDIM run; `board250_wrist_box3cm_*`).
- 02:35: results: A 50/50 + 50/50, B 50/50 + 50/50, 3-cam baseline 47/50 + 43/50, wrist-only +-5 cm 22/50 + 16/50,
  +-3 cm 19/50 + 21/50 (DDPM + DDIM-10). Rollout code check: old 100-demo leftcam DDIM-10 re-run = 46/50, same as
  on 2026-10-27 (`rollouts/pick_cube/tests/recheck_leftcam100_ddim10`).
