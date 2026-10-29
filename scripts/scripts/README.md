# scripts/scripts

Entry points are grouped by stage; `lib/` holds the modules they share (never run directly).
Run everything from the repo root, e.g. `/isaac-sim/python.sh scripts/scripts/rollout/rollout_diffusion_policy.py ...`
inside the container; each script's docstring has its usage line. Data paths are repo-relative
(`checkpoints/`, `data_local/`, `rollouts/`).

| folder | contents |
| --- | --- |
| `lib/` | `diffusion_policy_model.py` (LeRobot diffusion policy loader/sampler), `sim_cameras.py` (real SG2 wrist/head cameras in the BG2 env), `dsrl_policy.py` (DDIM sampler, SAC noise actor, replay buffer), `dsrl_env.py` (batched rod-pick env) |
| `real_demos/` | real ROBOTIS episodes -> sim: `extract_episode.py`, `extract_joint_states.py` (mcap -> npz), `replay_episode.py` (replay a demo in sim), `align_rod_to_real.py` + `run_rod_alignment.sh` (fit the sim rod pose to a demo's first wrist frames) |
| `rollout/` | evaluate the frozen diffusion policy: `rollout_diffusion_policy.py`, `run_rollout_seeds.sh` (N seeds, one rod pose per real demo), `summarize_rollouts.py`, `eval_policy_on_real.py` (policy vs leader commands on a recorded episode, no sim), `probe_first_chunk.py` |
| `dsrl/` | noise-space methods on top of the frozen policy: `train_dsrl.py` (DSRL, SAC over the initial noise), `golden_ticket_search.py` (random search over constant initial noise), `measure_noise_control.py` / `measure_noise_param.py` (sampler and noise-parametrization studies) |
| `video/` | host-side ffmpeg composites of real vs sim: `compose_replay.sh`, `compose_policy_vs_real.sh`, `compose_all_policy_vs_real.sh` |
| `usd/` | `make_rigid_mimic_usd.py` (writes `FFW_BG2_rigid_mimic.usda`) |
| `motion/` | upstream Cyclo Lab motion-retargeting tools |
| root | upstream `list_envs.py`, generic `view_env.py` |

Scripts that import from `lib/` add it to `sys.path` themselves, so they can be run from any working directory.
