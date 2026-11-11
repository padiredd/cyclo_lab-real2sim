"""DSRL (Wagenmaker et al. 2025, arXiv 2506.15799) for the frozen LeRobot diffusion policy, in PyTorch.

The diffusion policy is frozen and sampled with DDIM (eta 0, deterministic), so its initial noise x_T alone decides
the action chunk (rollouts/dsrl/noise_control.json). A SAC agent picks x_T ("latent-noise action") from the policy's
own observation features (global_cond: 22 normalized state dims + a 64-dim ReLU projection of the 32 spatial-softmax
keypoints per wrist camera = 150).

Noise action: K rows of 16 numbers, each row repeated over horizon / K consecutive chunk steps, tanh-squashed to
+-action_magnitude (DSRL's pi0 version is K = 1). Pure-torch, no Isaac imports: also used offline.
The DDIM sampler and observation helpers are in real2sim/common/policy/sampler.py.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import copy

import torch
from torch import nn

from real2sim.common.policy.sampler import expand_noise  # noqa: F401  (re-exported for the DSRL scripts)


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
