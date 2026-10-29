"""DSRL (Wagenmaker et al. 2025, arXiv 2506.15799) for the frozen LeRobot diffusion policy, in PyTorch.

The diffusion policy is frozen and sampled with DDIM (eta 0, deterministic), so its initial noise x_T alone decides
the action chunk (rollouts/dsrl/noise_control.json). A SAC agent picks x_T ("latent-noise action") from the policy's
own observation features (global_cond: 22 normalized state dims + a 64-dim ReLU projection of the 32 spatial-softmax
keypoints per wrist camera = 150).

Noise action: K rows of 16 numbers, each row repeated over horizon / K consecutive chunk steps, tanh-squashed to
+-action_magnitude (DSRL's pi0 version is K = 1). Pure-torch, no Isaac imports: also used offline.
"""
import copy
import os

import imageio.v3 as iio
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from torch import nn

from diffusion_policy_model import OBS_IMAGES, OBS_STATE, load_diffusion_model, load_stats, normalize_state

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


# ---------------------------------------------------------------- SAC over the noise action

def mlp(inp, out, hidden, layer_norm=False):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if layer_norm else []) + [nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, out))


class Actor(nn.Module):
    """Tanh-squashed Gaussian over the noise action, scaled to +-action_magnitude."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256, 256), action_magnitude=1.0):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)
        self.action_magnitude = action_magnitude

    def forward(self, obs, deterministic=False):
        mu, log_std = self.net(obs).chunk(2, -1)
        log_std = log_std.clamp(-5, 2)
        dist = torch.distributions.Normal(mu, log_std.exp())
        u = mu if deterministic else dist.rsample()
        a = torch.tanh(u)
        log_prob = (dist.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
        return a * self.action_magnitude, log_prob


class Critics(nn.Module):
    """Ensemble of num_qs Q networks (LayerNorm); the target is the min over num_min_qs random members (REDQ)."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256, 256), num_qs=10):
        super().__init__()
        self.qs = nn.ModuleList(mlp(obs_dim + act_dim, 1, hidden, layer_norm=True) for _ in range(num_qs))

    def forward(self, obs, act):
        x = torch.cat([obs, act], -1)
        return torch.stack([q(x).squeeze(-1) for q in self.qs])  # (num_qs, B)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, device):
        self.obs = torch.zeros(capacity, obs_dim, device=device)
        self.next_obs = torch.zeros(capacity, obs_dim, device=device)
        self.act = torch.zeros(capacity, act_dim, device=device)
        self.rew = torch.zeros(capacity, device=device)
        self.done = torch.zeros(capacity, device=device)  # 1 = terminal (success): no bootstrap
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, obs, act, rew, next_obs, done):
        n = len(obs)
        idx = (self.ptr + torch.arange(n, device=obs.device)) % self.capacity
        self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx] = obs, act, rew, next_obs, done
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch):
        i = torch.randint(0, self.size, (batch,), device=self.obs.device)
        return self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i]

    def state_dict(self):
        n = self.size
        return {"obs": self.obs[:n].cpu(), "act": self.act[:n].cpu(), "rew": self.rew[:n].cpu(),
                "next_obs": self.next_obs[:n].cpu(), "done": self.done[:n].cpu()}


class SAC:
    """SAC as configured in DSRL (jaxrl2 pixel_sac, launch_train_sim.py): num_qs 10, critic target = mean over the
    ensemble (critic_reduction 'mean'; 'min' = min over num_min_qs random members), no entropy term in the target
    (backup_entropy False), auto entropy temperature. UTD (updates per transition) is set by the caller."""

    def __init__(self, obs_dim, act_dim, device, action_magnitude=1.0, num_qs=10, num_min_qs=2, lr=3e-4,
                 discount=0.99, tau=0.005, target_entropy=None, hidden=(256, 256, 256), critic_reduction="mean",
                 backup_entropy=False):
        self.actor = Actor(obs_dim, act_dim, hidden, action_magnitude).to(device)
        self.critics = Critics(obs_dim, act_dim, hidden, num_qs).to(device)
        self.target = copy.deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = torch.zeros((), device=device, requires_grad=True)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_critic = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -act_dim / 2 if target_entropy is None else target_entropy
        self.num_min_qs, self.discount, self.tau = num_min_qs, discount, tau
        self.critic_reduction, self.backup_entropy = critic_reduction, backup_entropy
        self.obs_dim, self.act_dim, self.action_magnitude = obs_dim, act_dim, action_magnitude

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        return self.actor(obs, deterministic)[0]

    def update_critic(self, obs, act, rew, next_obs, done):
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            next_act, next_logp = self.actor(next_obs)
            next_qs = self.target(next_obs, next_act)
            if self.critic_reduction == "mean":
                next_q = next_qs.mean(0)
            else:
                idx = torch.randperm(len(next_qs), device=obs.device)[:self.num_min_qs]
                next_q = next_qs[idx].min(0).values
            if self.backup_entropy:
                next_q = next_q - alpha * next_logp
            target = rew + self.discount * (1 - done) * next_q
        qs = self.critics(obs, act)
        loss = (qs - target[None]).pow(2).mean()
        self.opt_critic.zero_grad()
        loss.backward()
        self.opt_critic.step()
        self.last_q = qs.mean().item()
        with torch.no_grad():
            for p, tp in zip(self.critics.parameters(), self.target.parameters()):
                tp.lerp_(p, self.tau)
        return loss.item()

    def update_actor(self, obs):
        act, logp = self.actor(obs)
        q = self.critics(obs, act).mean(0)
        loss = (self.log_alpha.exp().detach() * logp - q).mean()
        self.opt_actor.zero_grad()
        loss.backward()
        self.opt_actor.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()
        return loss.item(), self.log_alpha.exp().item(), -logp.mean().item()

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict(),
                "target": self.target.state_dict(), "log_alpha": self.log_alpha.detach().cpu(),
                "opt_actor": self.opt_actor.state_dict(), "opt_critic": self.opt_critic.state_dict(),
                "opt_alpha": self.opt_alpha.state_dict(),
                "dims": (self.obs_dim, self.act_dim), "action_magnitude": self.action_magnitude}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critics.load_state_dict(sd["critics"])
        self.target.load_state_dict(sd["target"])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"])
        for name in ("opt_actor", "opt_critic", "opt_alpha"):
            getattr(self, name).load_state_dict(sd[name])


def load_actor(path, device):
    """The trained noise actor from a train_dsrl.py checkpoint, plus the noise rows it was trained with."""
    sd = torch.load(path, map_location=device)
    obs_dim, act_dim = sd["sac"]["dims"]
    actor = Actor(obs_dim, act_dim, action_magnitude=sd["sac"]["action_magnitude"]).to(device)
    actor.load_state_dict(sd["sac"]["actor"])
    return actor.eval(), sd["args"]["noise_rows"]
