"""How well does the initial diffusion noise control the policy's action chunk? Compares the samplers DSRL could steer.

DSRL trains an RL agent that picks the diffusion policy's initial noise x_T. That works only if x_T decides the
chunk. Measured on real demo observations (wrist frames + /joint_states of data_local/<dataset>/<i>), no simulator:

  ddpm_random   DDPM 100 steps, fresh per-step noise (what the rollouts use now): x_T alone does not decide the chunk.
                R2 = share of the chunk variance explained by x_T (M x_T values x R per-step noise draws each).
  ddpm_fixed_z  DDPM 100 steps, per-step noise from one fixed seed: x_T decides the chunk (deterministic).
  ddpm_shared   DDPM 100 steps, the steered noise is x_T AND every per-step noise: deterministic.
  ddim_<K>      DDIM, K steps, eta 0, same weights: deterministic.

For each: spread  = chunk std across x_T, relative to ddpm_random's (how much of the policy's range x_T reaches),
          err     = mean abs error (rad) of the left arm + gripper vs the demo's next joint states, averaged over x_T
                    (the base policy's quality with random x_T),
          best    = error of the best x_T (for ddpm_random: best expected error over the per-step noise), i.e. how close
                    steering x_T can get to the demo,
          smooth  = chunk change / x_T change for a small x_T step (sensitivity; lower = smoother for the RL actor),
          ms      = time per chunk (batch 1).

Usage (inside the container, from the repo root):
    /isaac-sim/python.sh real2sim/tasks/rod_pick/dsrl/measure_noise_control.py --checkpoint checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion \
        --dataset data_local/pick-blue-cylinder-left-arm
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", ".."))  # repo root
import json
import os
import time

import diffusers.schedulers.scheduling_ddpm as ddpm_module
import imageio.v3 as iio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from real2sim.common.policy.diffusion_model import OBS_IMAGES, OBS_STATE, load_diffusion_model, load_stats

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--dataset", required=True, help="Folder of demo episodes <i>/joint_states.npz + videos/<i>_0/.")
parser.add_argument("--episodes", type=int, default=12, help="Use the first this many episodes.")
parser.add_argument("--times", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75],
                    help="Observation times as fractions of each episode.")
parser.add_argument("--num_xt", type=int, default=64, help="x_T samples per observation.")
parser.add_argument("--num_z", type=int, default=8, help="Per-step noise draws per x_T (ddpm_random).")
parser.add_argument("--ddim_steps", type=int, nargs="+", default=[10, 100])
parser.add_argument("--out", default=os.path.join(ROOT, "rollouts/dsrl/noise_control.json"))
parser.add_argument("--device", default="cuda")
args = parser.parse_args()

STATE_JOINTS = (
    [f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
    + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"]
    + ["head_joint1", "head_joint2", "lift_joint"]
)
KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist", "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}
POLICY_FPS = 15.0
LEFT = slice(0, 8)  # arm_l_joint1-7 + gripper_l in the action layout

model = load_diffusion_model(args.checkpoint, device=args.device)
cfg = model.config
n_act = cfg.n_action_steps
pre = {k: v.to(args.device) for k, v in load_stats(
    os.path.join(args.checkpoint, "policy_preprocessor_step_3_normalizer_processor.safetensors")).items()}
post = {k: v.to(args.device) for k, v in load_stats(
    os.path.join(args.checkpoint, "policy_postprocessor_step_0_unnormalizer_processor.safetensors")).items()}
ddpm = model.noise_scheduler
ddim = DDIMScheduler(num_train_timesteps=cfg.num_train_timesteps, beta_start=cfg.beta_start, beta_end=cfg.beta_end,
                     beta_schedule=cfg.beta_schedule, clip_sample=cfg.clip_sample,
                     clip_sample_range=cfg.clip_sample_range, prediction_type=cfg.prediction_type)
shape = (cfg.horizon, cfg.action_feature.shape[0])

# DDPMScheduler.step draws its per-step noise with randn_tensor; route it through a queue so the caller decides it
_step_noise = []
_randn = ddpm_module.randn_tensor
ddpm_module.randn_tensor = lambda *a, **k: _step_noise.pop(0) if _step_noise else _randn(*a, **k)


def unnormalize(a):
    return (a + 1) / 2 * (post["action.max"] - post["action.min"] + 1e-8) + post["action.min"]


def sample(cond, x_t, sampler, z=None):
    """Action chunks (B, n_act, 16), normalized. z: (num_steps, B, H, D) DDPM per-step noise, None = fresh."""
    cond = cond.expand(len(x_t), -1)
    sched = ddim if sampler.startswith("ddim") else ddpm
    sched.set_timesteps(int(sampler.split("_")[1]) if sampler.startswith("ddim") else model.num_inference_steps)
    x = x_t
    for i, t in enumerate(sched.timesteps):
        eps = model.unet(x, torch.full((len(x),), t, dtype=torch.long, device=x.device), global_cond=cond)
        if sched is ddim:
            x = ddim.step(eps, t, x, eta=0.0).prev_sample
        else:
            _step_noise[:] = [z[i]] if z is not None else []
            x = ddpm.step(eps, t, x).prev_sample
    return x[:, cfg.n_obs_steps - 1:cfg.n_obs_steps - 1 + n_act]


def load_observations():
    obs = []
    for ep in sorted(os.listdir(args.dataset), key=lambda s: int(s) if s.isdigit() else 1e9)[:args.episodes]:
        d = np.load(os.path.join(args.dataset, ep, "joint_states.npz"))
        names = list(d["js_names"])
        q = d["js_q"][:, [names.index(j) for j in STATE_JOINTS]]
        frames = {k: iio.imread(os.path.join(args.dataset, ep, "videos", f"{ep}_0", f"{c}.mp4")) for k, c in KEYS.items()}
        cam_t = {k: d[f"{c}_t"] for k, c in KEYS.items()}
        end = min(d["js_t"][-1] - n_act / POLICY_FPS, *(t[-1] for t in cam_t.values()))
        for frac in args.times:
            t = frac * end
            state = np.array([np.interp(t, d["js_t"], q[:, j]) for j in range(q.shape[1])])
            future = t + np.arange(n_act) / POLICY_FPS  # demo joint states over the chunk (action layout = first 16)
            truth = np.stack([np.interp(future, d["js_t"], q[:, j]) for j in range(16)], -1)
            s = torch.tensor(np.concatenate([state, np.zeros(3)]), dtype=torch.float32, device=args.device)[None]
            s = 2 * (s - pre[f"{OBS_STATE}.min"]) / (pre[f"{OBS_STATE}.max"] - pre[f"{OBS_STATE}.min"] + 1e-8) - 1
            ims = []
            for k in KEYS:
                f = frames[k][min(int(np.abs(cam_t[k] - t).argmin()), len(frames[k]) - 1)][..., :3]
                im = torch.from_numpy(np.ascontiguousarray(f)).to(args.device).permute(2, 0, 1)[None].float() / 255
                ims.append((im - pre[f"{k}.mean"]) / (pre[f"{k}.std"] + 1e-8))
            batch = {OBS_STATE: s[:, None], OBS_IMAGES: torch.stack(ims, 1)[:, None]}
            obs.append((f"{ep}@{frac:.2f}", batch, torch.tensor(truth, dtype=torch.float32, device=args.device)))
    return obs


def left_err(chunks, truth):
    """mean abs error (rad) of left arm + gripper over the chunk, per sample"""
    return (unnormalize(chunks)[..., LEFT] - truth[None, :, LEFT]).abs().mean((1, 2))


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    obs = load_observations()
    samplers = ["ddpm_random", "ddpm_fixed_z", "ddpm_shared"] + [f"ddim_{k}" for k in args.ddim_steps]
    res = {s: {k: [] for k in ("spread", "err", "best", "smooth", "r2")} for s in samplers}
    n_ddpm = model.num_inference_steps
    for name, batch, truth in obs:
        cond = model._prepare_global_conditioning(batch)
        x_t = torch.randn(args.num_xt, *shape, device=args.device)
        # ddpm_random: num_xt x num_z (each x_T with num_z fresh per-step noise draws)
        rep = x_t.repeat_interleave(args.num_z, 0)
        a = sample(cond, rep, "ddpm_random").reshape(args.num_xt, args.num_z, n_act, -1)
        total_var = a.reshape(-1, n_act, a.shape[-1]).var(0).mean()
        within_var = a.var(1).mean()
        ref_std = total_var.sqrt()
        e = left_err(a.reshape(-1, *a.shape[2:]), truth).reshape(args.num_xt, args.num_z)
        r = res["ddpm_random"]
        r["r2"].append((1 - within_var / total_var).item())
        r["spread"].append(1.0)
        r["err"].append(e.mean().item())
        r["best"].append(e.mean(1).min().item())
        # sensitivity of ddpm_random: same small x_T step, independent per-step noise
        dx = 0.1 * torch.randn_like(x_t[:8])
        r["smooth"].append(((sample(cond, x_t[:8] + dx, "ddpm_random") - sample(cond, x_t[:8], "ddpm_random")).norm(dim=(1, 2))
                            / dx.norm(dim=(1, 2))).mean().item())
        # deterministic samplers
        z = torch.randn(n_ddpm, 1, *shape, device=args.device)  # one fixed per-step noise sequence for this observation
        for s in samplers[1:]:
            zz = (z.expand(-1, args.num_xt, -1, -1) if s == "ddpm_fixed_z"
                  else x_t[None].expand(n_ddpm, -1, -1, -1) if s == "ddpm_shared" else None)
            a = sample(cond, x_t, s, zz)
            e = left_err(a, truth)
            r = res[s]
            r["spread"].append((a.var(0).mean().sqrt() / ref_std).item())
            r["err"].append(e.mean().item())
            r["best"].append(e.min().item())
            zs = z.expand(-1, 8, -1, -1) if s == "ddpm_fixed_z" else None
            x0, x1 = x_t[:8], x_t[:8] + dx
            z0, z1 = ((x0[None].expand(n_ddpm, -1, -1, -1), x1[None].expand(n_ddpm, -1, -1, -1)) if s == "ddpm_shared"
                      else (zs, zs))
            r["smooth"].append(((sample(cond, x1, s, z1) - sample(cond, x0, s, z0)).norm(dim=(1, 2))
                                / dx.norm(dim=(1, 2))).mean().item())
            r["r2"].append(1.0)
        print(f"{name}: R2(x_T, ddpm_random) {res['ddpm_random']['r2'][-1]:.3f}  err "
              + "  ".join(f"{s} {res[s]['err'][-1]:.3f}/{res[s]['best'][-1]:.3f}" for s in samplers), flush=True)

    timing = {}
    name, batch, _ = obs[0]
    cond = model._prepare_global_conditioning(batch)
    for s in samplers:
        x = torch.randn(1, *shape, device=args.device)
        zt = x[None].expand(n_ddpm, -1, -1, -1) if s == "ddpm_shared" else None
        sample(cond, x, s, zt)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            sample(cond, x, s, zt)
        torch.cuda.synchronize()
        timing[s] = (time.time() - t0) / 5 * 1000

    print(f"\n{len(obs)} observations ({args.episodes} demos x {len(args.times)} times), {args.num_xt} x_T each")
    print(f"{'sampler':14} {'x_T decides':>11} {'spread':>7} {'err (rad)':>10} {'best x_T':>9} {'smooth':>7} {'ms':>6}")
    summary = {}
    for s in samplers:
        m = {k: float(np.mean(v)) for k, v in res[s].items()}
        m["ms_per_chunk"] = timing[s]
        summary[s] = m
        print(f"{s:14} {m['r2']:11.3f} {m['spread']:7.3f} {m['err']:10.4f} {m['best']:9.4f} {m['smooth']:7.3f} {timing[s]:6.1f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "per_observation": {s: res[s] for s in samplers},
                   "observations": [o[0] for o in obs], "args": vars(args)}, f, indent=2)
    print(f"saved {args.out}")


main()
