"""Sampling the frozen LeRobot diffusion policy outside LeRobot: DDIMSampler loads a checkpoint (diffusion_model.py) and
turns observations into action chunks with the checkpoint's own DDPM schedule or a deterministic DDIM schedule, from
Gaussian or given initial noise. STATE_JOINTS is the joint order of the 19 sim state dims in the real data layout.
Pure torch, no Isaac imports: used by every policy rollout/eval and offline.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import os

import imageio.v3 as iio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from real2sim.common.policy.diffusion_model import OBS_IMAGES, OBS_STATE, load_diffusion_model, load_stats, normalize_state


STATE_JOINTS = (
    [f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
    + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"]
    + ["head_joint1", "head_joint2", "lift_joint"]
)

LEFT = slice(0, 8)  # arm_l_joint1-7 + gripper_l in the action layout

def expand_noise(z, rows, horizon):
    """(B, rows * D) noise action -> (B, horizon, D) x_T, each row repeated over horizon / rows steps."""
    return z.reshape(len(z), rows, -1).repeat_interleave(horizon // rows, dim=1)

class DDIMSampler:
    """The frozen diffusion policy with a deterministic DDIM sampler: x_T + observation -> normalized action chunk."""

    def __init__(self, checkpoint, num_steps=10, device="cuda", ddpm=False):
        """ddpm=True: the checkpoint's own stochastic DDPM scheduler over all its train timesteps (the policy's default
        sampler) instead of deterministic DDIM with num_steps."""
        self.model = load_diffusion_model(checkpoint, device=device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = self.model.config
        self.cfg, self.device = cfg, device
        self.horizon, self.action_dim = cfg.horizon, cfg.action_feature.shape[0]
        self.noise_shape = (self.horizon, self.action_dim)
        self.n_action_steps = cfg.n_action_steps
        self.pre = {k: v.to(device) for k, v in load_stats(
            os.path.join(checkpoint, "policy_preprocessor_step_3_normalizer_processor.safetensors")).items()}
        self.post = {k: v.to(device) for k, v in load_stats(
            os.path.join(checkpoint, "policy_postprocessor_step_0_unnormalizer_processor.safetensors")).items()}
        self.ddpm = ddpm
        if ddpm:
            self.scheduler = self.model.noise_scheduler
            self.scheduler.set_timesteps(cfg.num_train_timesteps)
        else:
            self.scheduler = DDIMScheduler(
                num_train_timesteps=cfg.num_train_timesteps, beta_start=cfg.beta_start, beta_end=cfg.beta_end,
                beta_schedule=cfg.beta_schedule, clip_sample=cfg.clip_sample, clip_sample_range=cfg.clip_sample_range,
                prediction_type=cfg.prediction_type)
            self.scheduler.set_timesteps(num_steps)

    def normalize_state(self, state):
        """(B, 19 or 22) joint state -> min-max normalized (B, 22) with the lift/odometry dims pinned
        (diffusion_policy_model.normalize_state)."""
        return normalize_state(state, self.pre)

    def normalize_image(self, key, rgb):
        """(B, H, W, 3) uint8 -> (B, 3, H, W) normalized."""
        img = rgb.permute(0, 3, 1, 2).float() / 255.0
        return (img - self.pre[f"{key}.mean"]) / (self.pre[f"{key}.std"] + 1e-8)

    def make_batch(self, state, images):
        """state (B, 22) normalized, images: list of (B, 3, H, W) normalized in config camera order."""
        return {OBS_STATE: state[:, None], OBS_IMAGES: torch.stack(images, 1)[:, None]}

    @torch.no_grad()
    def encode(self, batch):
        return self.model._prepare_global_conditioning(batch)

    @torch.no_grad()
    def sample(self, cond, x_t):
        """Normalized action chunks (B, n_action_steps, 16) for global_cond (B, C) and x_T (B, horizon, 16)."""
        x = x_t
        for t in self.scheduler.timesteps:
            eps = self.model.unet(x, torch.full((len(x),), t, dtype=torch.long, device=x.device), global_cond=cond)
            x = (self.scheduler.step(eps, t, x) if self.ddpm else self.scheduler.step(eps, t, x, eta=0.0)).prev_sample
        start = self.cfg.n_obs_steps - 1
        return x[:, start:start + self.n_action_steps]

    def unnormalize(self, a):
        return (a + 1) / 2 * (self.post["action.max"] - self.post["action.min"] + 1e-8) + self.post["action.min"]

    def left_err(self, chunks, truth):
        """Mean abs error (rad) of left arm + gripper over the chunk vs demo joint states, per sample."""
        return (self.unnormalize(chunks)[..., LEFT] - truth[None, :, LEFT]).abs().mean((1, 2))

def load_demo_observations(sampler, dataset, episodes, times, device, fps=15.0):
    """Real demo observations: list of (name, batch, truth (n_action_steps, 16) demo joint states over the chunk)."""
    keys = {k: k.split(".")[-1] for k in sampler.cfg.image_features}
    n_act = sampler.n_action_steps
    obs = []
    for ep in sorted(os.listdir(dataset), key=lambda s: int(s) if s.isdigit() else 1e9)[:episodes]:
        d = np.load(os.path.join(dataset, ep, "joint_states.npz"))
        names = list(d["js_names"])
        q = d["js_q"][:, [names.index(j) for j in STATE_JOINTS]]
        frames = {k: iio.imread(os.path.join(dataset, ep, "videos", f"{ep}_0", f"{c}.mp4")) for k, c in keys.items()}
        cam_t = {k: d[f"{c}_t"] for k, c in keys.items()}
        end = min(d["js_t"][-1] - n_act / fps, *(t[-1] for t in cam_t.values()))
        for frac in times:
            t = frac * end
            state = np.array([np.interp(t, d["js_t"], q[:, j]) for j in range(q.shape[1])])
            future = t + np.arange(n_act) / fps
            truth = np.stack([np.interp(future, d["js_t"], q[:, j]) for j in range(16)], -1)
            s = sampler.normalize_state(torch.tensor(state, dtype=torch.float32, device=device)[None])
            ims = []
            for k in keys:
                f = frames[k][min(int(np.abs(cam_t[k] - t).argmin()), len(frames[k]) - 1)][..., :3]
                ims.append(sampler.normalize_image(k, torch.from_numpy(np.ascontiguousarray(f)).to(device)[None]))
            obs.append((f"{ep}@{frac:.2f}", sampler.make_batch(s, ims),
                        torch.tensor(truth, dtype=torch.float32, device=device)))
    return obs
