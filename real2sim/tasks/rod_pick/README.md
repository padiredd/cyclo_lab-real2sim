# Rod pick (blue cylinder): real-demo replay, diffusion-policy rollouts, noise-space RL

The first task (Oct 2026): the ROBOTIS diffusion policies trained on the real `pick-blue-cylinder-*` demos
(checkpoints in `checkpoints/`), evaluated in sim with the rod placed where it was in each real demo.
This was `scripts/scripts/` before 2026-11-11. The batched rod-pick env is `env.py` (its base config, shared with every
task, is `real2sim/common/env.py`); the DSRL agent is `dsrl/sac.py`; the policy sampler is `real2sim/common/policy/`.

Run everything from the repo root inside the container; each script's docstring has its usage line.
Data paths are repo-relative (`checkpoints/`, `data_local/`, `rollouts/`).

## Commands (repo root; GPU 4 or 5)

```bash
# fast success rate over a pose set (one Isaac process, many envs, no videos) -> rollouts/batched/<tag>.json
real2sim/run.sh --gpu 4 real2sim/tasks/rod_pick/rollout/eval_batched.py \
    --checkpoint checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion \
    --poses rollouts/rod_alignment/pick-left-arm-mixed_sampled/rod_alignment.json --num_envs 25 --repeats 2 \
    --out rollouts/batched/left_mixed.json
#   right arm from the real median start pose: --joint_pos_json rollouts/rod_alignment/pick-blue-cylinder-right-arm_median_start.json

# one video rollout per seed, rod at the real demo poses, several GPUs (rollouts/<out>/seed_NN/); run inside the container
docker exec cyclo_lab bash -c 'real2sim/tasks/rod_pick/rollout/run_rollout_seeds.sh pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion \
    pick-blue-cylinder-left-arm 10 240 "4 5"'
```

## Folders

| folder | contents |
| --- | --- |
| `real_demos/` | real ROBOTIS episodes -> sim: `extract_episode.py`, `extract_joint_states.py` (mcap -> npz), `convert_joint_states_npz.py` (-> the 15 fps 22-dim layout), `replay_episode.py` (replay a demo in sim), `align_rod_to_real.py` + `run_rod_alignment.sh` (fit the sim rod pose to a demo's first wrist frames) |
| `rollout/` | evaluate the frozen diffusion policy: `rollout_diffusion_policy.py`, `run_rollout_seeds.sh` (N seeds, one rod pose per real demo), `eval_batched.py`, `summarize_rollouts.py`, `make_ood_rod_poses.py` / `make_mixed_rod_poses.py` (pose sets), `eval_policy_on_real.py` (policy vs leader commands on a recorded episode, no sim), `probe_first_chunk.py` |
| `dsrl/` | noise-space methods on top of the frozen policy: `train_dsrl.py` (DSRL, SAC over the initial noise), `golden_ticket_search.py` (random search over constant initial noise), `measure_noise_control.py` / `measure_noise_param.py` |
| `video/` | host-side ffmpeg composites of real vs sim: `compose_replay.sh`, `compose_policy_vs_real.sh`, `compose_all_policy_vs_real.sh` |

Results of those evals: `rollouts/pick-*_ddpm_*`, `rollouts/batched/`, `rollouts/summary.csv`.
