# lerobot_policy_fastdp

Fast-inference variants of LeRobot's diffusion policy that keep the DP's network (ResNet-18 per camera + conditional
1-D U-Net, same state-dict keys, same pre/post processors), so a comparison with the DP changes only the objective and
the sampler.

- `dpflow`: rectified-flow matching, x_t = (1 - t) a + t eps, the U-Net predicts eps - a (time fed as t * 100 to the
  DP's step embedding). Inference: Euler from t = 1 to 0, `num_flow_steps` (default 10).
- `dpcm`: consistency distillation from a trained epsilon-prediction DP (`teacher_path`), LCM-style: grid every
  `cm_skip` DDPM steps up to `cm_t_max` (94: the DP's squaredcos schedule has abar 2.4e-7 at t = 99, which makes
  x0-from-eps blow up by ~2000), one teacher DDIM step per sample, EMA target (0.95), boundary parameterization with
  timestep scaling 10, x0 clamped to the action range with a straight-through gradient. The student starts from the
  teacher's weights once (persistent `cm_initialized` flag). Teacher and target are kept out of the state dict, so a
  checkpoint loads like a DP. Inference: `cm_inference_steps` (default 1; 2 or 4 = multistep consistency sampling).

Install into a LeRobot env (lerobot-cyclo fork): `pip install --no-deps -e real2sim/infra/lerobot_policy_fastdp`;
lerobot-train then accepts `policy.type=dpflow` / `dpcm`. Test: `smoke_test.py <LeRobot dataset dir>` (CPU is enough).

## Change log
- 2026-11-27: written for the yellow-block throw runs (real2sim/tasks/toy_throw/train/yellow_block). First dpcm smoke
  run gave loss 2.3e6 at step 0 (t = 99 amplification) -> cm_t_max 94 + straight-through clamp -> 0.03.
