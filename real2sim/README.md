# real2sim

Simulation tasks, demo generation, policy evaluation and training tooling for the ROBOTIS FFW SG2 / BG2 robot, on top
of ROBOTIS cyclo_lab (Isaac Lab). Everything here is ours; the rest of the repository (`source/`, `scripts/`, `docker/`,
`third_party/`) is upstream cyclo_lab plus a few env changes (listed at the bottom).

## Layout

```
real2sim/
  run.sh          launcher: run any Isaac Sim script in the container, with a log, and stop Isaac Sim when it is done
  common/         shared simulation library: env config, scene, IK, planner, recorder, randomization, CaP runtime, policy sampler
  assets/         scene pieces: real gripper + camera calibration, lab backdrop, tabletop objects, bottle, drawer unit, dustbin
  tasks/          one folder per task (the code you run and change)
    block_pick/     left arm picks a lime block anywhere in its reach (planner and code-as-policy demos)
    cup_basket/     bimanual: left pinches a cup, hands it to the right, right sets it on a basket
    bottle_cap/     bimanual: left holds a bottle, right unscrews and lifts the cap
    can_tray/       left arm puts a can or cup upright into a tray
    rod_pick/       the original blue-cylinder pick: real-demo replay, policy rollouts, noise-space RL (DSRL)
    cup_drawer/     code-as-policy whole-arm motion: hold a cup upright while closing a sideways drawer
    drawer_close/   code-as-policy programs by Claude Opus vs Sonnet on the same drawer task
    cup_grasp_prompt/  how the wording of the instruction changes the code-as-policy cup grasp
    toy_throw/      left arm throws a panda plush / yellow block into a basket / bowl (GitHub: branch one-arm-throw)
  replay_test/    real episodes replayed in the sim, and the look / table / lens fits behind --real_sim
  tools/          command-line tools for any task's data: parallel collection, conversion, merging, training configs, uploads, videos
  infra/          outside the simulator: LeRobot fork, Hugging Face uploads, ASU Sol jobs, GR00T
  experiments/    finished experiments that span tasks (records)
  tests/          static checks and CPU unit tests
```

Every task folder has the same shape: `README.md` (what it is, commands, code map, results, experiments), the task code
(collector, scene, config, planner), `programs/` for code-as-policy tasks, `eval/` where there is a closed-loop
evaluation, `data/` for measurements from the real demos, `experiments/<run>/` (configs and results of finished runs),
and `HISTORY.md` (design notes and change log). `common/`, `assets/`, `tools/` and `infra/` each have a README listing
their contents.

## Setup

1. The `cyclo_lab` container (ROBOTIS image + `diffusers==0.35.2` in `/isaac-sim/python.sh`); the repo is mounted at
   `/workspace/cyclo_lab`. Isaac Sim scripts run there; `run.sh` takes care of it when called from the host.
2. The LeRobot env for conversion, training and uploads (host): `export LEROBOT_ENV=/mount/scratch4/prabhath/envs/lerobot-cyclo`
   (editable install of `infra/lerobot-cyclo`; to rebuild elsewhere: clone ROBOTIS-GIT/lerobot-cyclo, `git apply
   infra/lerobot-cyclo-fork.patch`, `pip install -e .`).
3. Data in `data_local/` (not in git): real datasets and policies from Hugging Face, built assets (see `assets/README.md`).
4. GPUs: on the shared machine use 4 and 5.

## Realistic sim (`--real_sim`)

`--real_sim` (common/cli.py) = the real lab setup (SG2, ROBOTIS CAD gripper, calibrated wrist cameras, 29.25 in table,
foam board) plus what replaying real episodes measured (replay_test/README.md): the real ZED head lens on its fitted
mount (assets/real_gripper/head_calib/), real arm / gripper command delays and gripper speed at 120 Hz physics
(common/env.py RealDynamics, common/delayed_action.py; the replay test also has the real gripper hold,
common/gripper_lock.py), the soft foam block, the thin-walled cup,
and the look fitted to the real frames camera by camera (common/real_look.py, look_apply.py, look_post.py,
real_table.py, camera_poses.py; fitted file assets/real_look/look.json; method replay_test/look/README.md).
common/policy/deploy_queue.py runs a policy the way the real robot does (--deploy); policy_server.py / remote_policy.py
evaluate LeRobot policies that do not load inside the Isaac container.

## Running things

```bash
real2sim/run.sh [--gpu N] [--name NAME] [--detach] <script.py> [script args...]
```

From the host or inside the container. It runs the script with `/isaac-sim/python.sh`, logs to `data_local/logs/<name>.log`
(name = the script's own `--name`, else script + time), and stops Isaac Sim once the script prints `[...] done` (Isaac Sim
does not exit by itself). `--detach` returns at once. Every script's docstring starts with what it does and a usage line,
and `--help` lists its flags.

`--real_setup` (collectors and evals) = the scene of the real lab: SG2 with the ROBOTIS CAD gripper, wrist cameras
calibrated from real recordings, 29.25 in table, foam board (`common/cli.py`).

## End-to-end: demos -> dataset -> policy -> evaluation (block pick)

```bash
# 1. collect (container via run.sh) -> data_local/sim_demos/my_set/episode_XXXX/{obs.npz, cam_*.mp4, meta.json} + index.json
real2sim/run.sh --gpu 4 real2sim/tasks/block_pick/collect.py --name my_set --episodes 100 --num_envs 16 --real_setup --dr2 --seed 1
#    large sets: real2sim/tools/collect_parts.sh (parts on several GPUs), then tools/merge_sets.py or convert_parts.py

# 2. look at it
docker exec cyclo_lab /isaac-sim/python.sh real2sim/tools/inspect_episodes.py data_local/sim_demos/my_set
real2sim/tools/make_preview.sh data_local/sim_demos/my_set my_set_preview 0 1 2

# 3. convert to a LeRobot dataset (3 cameras at 240x240, the recipe of every 3-camera policy)
$LEROBOT_ENV/bin/python real2sim/tools/to_lerobot.py --src data_local/sim_demos/my_set --out data_local/lerobot/my-set \
    --task "pick up the lime green block with the left arm" --with_head --resize 240 240

# 4. training config from a recipe, then train
python3 real2sim/tools/make_train_config.py --base real2sim/tasks/block_pick/experiments/yaw45_dp/dp-blockpick-yaw45-2k.json \
    --dataset data_local/lerobot/my-set --run dp-my-set --out data_local/configs
WANDB_MODE=disabled HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=4 nohup $LEROBOT_ENV/bin/lerobot-train \
    --config_path=data_local/configs/dp-my-set.json > checkpoints_train/dp-my-set.log 2>&1 &
real2sim/tools/prune_checkpoints.sh --watch checkpoints_train/dp-my-set &          # optional: keep disk use down

# 5. evaluate in sim -> rollouts/pick_cube/my_eval/
real2sim/run.sh --gpu 5 real2sim/tasks/block_pick/eval/rollout_policy.py --name my_eval --real_setup \
    --checkpoint checkpoints_train/dp-my-set/checkpoints/100000/pretrained_model \
    --points real2sim/tasks/block_pick/eval/points_region100.json

# 6. publish
$LEROBOT_ENV/bin/python real2sim/infra/hf/upload_datasets.py my-set              # dataset (sha-verified)
$LEROBOT_ENV/bin/python real2sim/tools/upload_policy.py checkpoints_train/dp-my-set  # policy
```

The other tasks follow the same steps; their READMEs start with their commands.

## Where outputs go (outside the code, not in git)

| path | contents |
|---|---|
| `data_local/sim_demos/<set>/` | collected episodes |
| `data_local/lerobot/<name>/` | LeRobot datasets (most are only on Hugging Face now: download before use) |
| `data_local/logs/` | logs of `run.sh` runs and of `collect_parts.sh` queues |
| `data_local/outputs/real2sim/<same path as the code>/` | previews, videos, plots and probe logs |
| `checkpoints_train/<run>/`, `checkpoints/` | training runs (+ their logs); policies used for local evals |
| `rollouts/` | evaluation outputs (videos, `summary.json`) |
| `reports/` | scripts that make their figures |

## Checks

```bash
python3 real2sim/tests/test_static.py                                    # compile, imports, paths (any python 3.10+)
docker exec cyclo_lab /isaac-sim/python.sh real2sim/tests/test_cap_skills.py   # CaP skills + programs, CPU only
ruff check real2sim                                                      # lint (config: real2sim/ruff.toml)
```

After a change to `common/`, also collect a couple of episodes of each task with a fixed seed before and after the
change: the `obs.npz` arrays should be identical unless the change was meant to alter behaviour.

## History and old paths

- Each task's `HISTORY.md` and `experiments/*/README.md` keep the development notes and results as written.
- 2026-11-11: the code moved from `data_collection/` + `scripts/scripts/` into `real2sim/` and was cleaned up (shared code
  into `common/`, one launcher, shared tools instead of per-run scripts, dead code removed). [MOVED.md](MOVED.md) maps
  every old path to its current one. Removed files: `git show pre-cleanup-2026-11-11:<old path>`.
- The GitHub repo `padiredd/cyclo_lab-real2sim` has this layout (push clone `../cyclo_lab_github`; synced 2026-11-11,
  2026-12-02: realistic sim + all shared code on `main`, the one-arm throw task on the branch `one-arm-throw`).
  The copies on lab225 and ASU Sol still have the old layout until synced (rsync `real2sim/`).

## Our changes outside `real2sim/`

`source/cyclo_lab/.../reach/config/ffw_bg2/` (env config, `mdp/actions.py`, `mdp/events.py`), `assets/robots/FFW_BG2.py`,
`assets/object/cylinder_rod.py`, `data/robots/FFW/FFW_BG2_rigid_mimic*.usda` (made by `tools/make_rigid_mimic_usd.py`).
