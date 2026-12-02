"""One-Step Flow Policy (OFP, arXiv 2603.12480) for LeRobot.

Conventions as in the paper: OT path z_t = (1 - t) eps + t a (noise at t = 0, data at t = 1); the network predicts the
interval-averaged velocity u(z_t, t, r | o) over [t, r], so z_r = z_t + (r - t) u. Training (Algorithm 1, Eq. 14):
  L = L_flow (Eq. 7, r = t: u(z_t, t, t) -> a - eps)
    + lambda_sc * L_self-consistency (Eq. 4-6: target (z^_r - z_t) / (r - t), z^_r = z_m + (r - m) u_ema(z_m, m, r),
                                      m ~ U[t, t + (r - t) rho(s)], rho decreasing over training)
    + lambda_sg * L_self-guidance (Eq. 12-13: one-step jump a^ = z_t + (1 - t) u(z_t, t, 1 | o), re-noised at t',
                                   target sg[u - (u_ema(z~, t', t' | null) - u_ema(z~, t', t' | o))])
with sub-batches (p_sc for consistency, p_sg of the flow part for guidance, Table 7a), observation dropout to a learned
null condition, and an EMA copy of the whole model as the teacher (updated in update(), after each optimizer step).
Inference: one jump a = eps + u(eps, 0, 1 | o), or K chained intervals; optional warm start (Sec. 3.3).
"""
import copy
import math
from collections import deque

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.diffusion.modeling_diffusion import DiffusionRgbEncoder
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from .configuration_ofp import OFPConfig


def time_embedding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding of t in [0, 1] (scaled by 1000, as DiT / diffusion timesteps)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """Self-attention over the action tokens, cross-attention to the observation tokens, MLP; each modulated by the
    time embedding (adaLN-Zero: the gates start at zero, so every block starts as the identity)."""

    def __init__(self, d: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.norm_ctx = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        hid = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, hid), nn.GELU(approximate="tanh"), nn.Dropout(dropout), nn.Linear(hid, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 9 * d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: Tensor, c: Tensor, ctx: Tensor) -> Tensor:
        s1, k1, g1, s2, k2, g2, s3, k3, g3 = self.ada(c).chunk(9, dim=-1)
        h = modulate(self.norm1(x), s1, k1)
        x = x + g1[:, None] * self.attn(h, h, h, need_weights=False)[0]
        h = modulate(self.norm2(x), s2, k2)
        kv = self.norm_ctx(ctx)
        x = x + g2[:, None] * self.cross(h, kv, kv, need_weights=False)[0]
        h = modulate(self.norm3(x), s3, k3)
        return x + g3[:, None] * self.mlp(h)


class OFPModel(nn.Module):
    """Observation encoder (ResNet-18 per camera + state -> context tokens) and the DiT interval-velocity network."""

    def __init__(self, config: OFPConfig):
        super().__init__()
        self.config = config
        d = config.dit_hidden
        a_dim = config.action_feature.shape[0]
        self.cams = list(config.image_features)
        n_tok = 1
        if self.cams:
            if config.use_separate_rgb_encoder_per_camera:
                self.rgb_encoder = nn.ModuleList([DiffusionRgbEncoder(config) for _ in self.cams])
                feat = self.rgb_encoder[0].feature_dim
            else:
                self.rgb_encoder = DiffusionRgbEncoder(config)
                feat = self.rgb_encoder.feature_dim
            self.img_proj = nn.Linear(feat, d)
            n_tok += len(self.cams)
        self.state_proj = nn.Linear(config.robot_state_feature.shape[0], d)
        if config.env_state_feature:
            self.env_proj = nn.Linear(config.env_state_feature.shape[0], d)
            n_tok += 1
        n_tok *= config.n_obs_steps
        self.tok_emb = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)      # which token is which (camera, state, step)
        self.null_ctx = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)     # the null condition (observation dropout)
        # velocity network
        self.in_proj = nn.Linear(a_dim, d)
        self.pos = nn.Parameter(torch.randn(1, config.horizon, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(2 * config.time_embed_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([DiTBlock(d, config.dit_heads, config.dit_mlp_ratio, config.dit_dropout)
                                     for _ in range(config.dit_layers)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, a_dim)
        for m in (self.final_ada[-1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, batch: dict[str, Tensor]) -> Tensor:
        """Context tokens (B, n_tok, d) from state (B, S, Ds), images (B, S, N, C, H, W) [, env state (B, S, De)]."""
        b, s = batch[OBS_STATE].shape[:2]
        toks = [self.state_proj(batch[OBS_STATE])]                                       # (B, S, d)
        if self.cams:
            imgs = batch[OBS_IMAGES]
            if self.config.use_separate_rgb_encoder_per_camera:
                per_cam = einops.rearrange(imgs, "b s n ... -> n (b s) ...")
                feats = torch.stack([enc(x) for enc, x in zip(self.rgb_encoder, per_cam, strict=True)])  # (N, BS, F)
                feats = einops.rearrange(feats, "n (b s) f -> b (s n) f", b=b, s=s)
            else:
                feats = self.rgb_encoder(einops.rearrange(imgs, "b s n ... -> (b s n) ..."))
                feats = einops.rearrange(feats, "(b s n) f -> b (s n) f", b=b, s=s)
            toks.append(self.img_proj(feats))
        if self.config.env_state_feature:
            toks.append(self.env_proj(batch[OBS_ENV_STATE]))
        return torch.cat(toks, dim=1) + self.tok_emb

    def velocity(self, z: Tensor, t: Tensor, r: Tensor, ctx: Tensor) -> Tensor:
        """u(z, t, r | ctx): the average velocity over [t, r]; z (B, H, A), t / r (B,)."""
        e = self.config.time_embed_dim
        c = self.t_mlp(torch.cat([time_embedding(t, e), time_embedding(r - t, e)], dim=-1))
        x = self.in_proj(z) + self.pos[:, : z.shape[1]]
        for blk in self.blocks:
            x = blk(x, c, ctx)
        sh, sc = self.final_ada(c).chunk(2, dim=-1)
        return self.out(modulate(self.final_norm(x), sh, sc))


def _sub(batch: dict[str, Tensor], idx: Tensor) -> dict[str, Tensor]:
    return {k: v[idx] for k, v in batch.items() if isinstance(v, Tensor) and v.shape[:1] == batch[OBS_STATE].shape[:1]}


class OFPPolicy(PreTrainedPolicy):
    """One-Step Flow Policy (arXiv 2603.12480)."""

    config_class = OFPConfig
    name = "ofp"

    def __init__(self, config: OFPConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = OFPModel(config)
        self.ema = copy.deepcopy(self.model)          # the EMA teacher (and, with infer_with_ema, the deployed weights)
        self.ema.requires_grad_(False)
        self.register_buffer("train_step", torch.zeros((), dtype=torch.long))
        self._queues = None
        self._last_chunk = None
        self.reset()

    # ------------------------------------------------------------------ LeRobot API
    def get_optim_params(self) -> dict:
        return self.model.parameters()

    def reset(self):
        self._queues = {OBS_STATE: deque(maxlen=self.config.n_obs_steps), ACTION: deque(maxlen=self.config.n_action_steps)}
        if self.config.image_features:
            self._queues[OBS_IMAGES] = deque(maxlen=self.config.n_obs_steps)
        if self.config.env_state_feature:
            self._queues[OBS_ENV_STATE] = deque(maxlen=self.config.n_obs_steps)
        self._last_chunk = None

    def _stack_images(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        batch = dict(batch)
        if self.config.image_features:
            for key in self.config.image_features:
                if batch[key].ndim == 4:
                    batch[key] = batch[key].unsqueeze(1)
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)
        if batch[OBS_STATE].ndim == 2:
            batch[OBS_STATE] = batch[OBS_STATE].unsqueeze(1)
        if self.config.env_state_feature and batch[OBS_ENV_STATE].ndim == 2:
            batch[OBS_ENV_STATE] = batch[OBS_ENV_STATE].unsqueeze(1)
        return batch

    @torch.no_grad()
    def generate(self, batch: dict[str, Tensor], noise: Tensor | None = None, warm: Tensor | None = None) -> Tensor:
        """Normalized action chunk (B, horizon, A). batch: stacked (B, S, ...) observations. warm (B, horizon, A):
        warm-start prior (Sec. 3.3), sampling starts at t_w from (1 - t_w) eps + t_w warm."""
        net = self.ema if self.config.infer_with_ema else self.model
        ctx = net.encode(batch)
        b = ctx.shape[0]
        shape = (b, self.config.horizon, self.config.action_feature.shape[0])
        x = noise if noise is not None else torch.randn(shape, device=ctx.device, dtype=ctx.dtype)
        t0 = 0.0
        if warm is not None:
            t0 = self.config.warm_start_t
            x = (1 - t0) * x + t0 * warm
        taus = torch.linspace(t0, 1.0, self.config.num_inference_steps + 1, device=ctx.device)
        for k in range(self.config.num_inference_steps):
            t, r = taus[k].expand(b), taus[k + 1].expand(b)
            x = x + (taus[k + 1] - taus[k]) * net.velocity(x, t, r, ctx)
        if self.config.clip_sample:
            x = x.clamp(-self.config.clip_sample_range, self.config.clip_sample_range)
        return x

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        """(B, n_action_steps, A) normalized actions; online (queues filled by select_action) or a plain batch."""
        if any(len(q) > 0 for q in self._queues.values()):
            batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
        else:
            batch = self._stack_images(batch)
        start = self.config.n_obs_steps - 1
        return self.generate(batch, noise=noise)[:, start:start + self.config.n_action_steps]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        batch = dict(batch)
        batch.pop(ACTION, None)
        if self.config.image_features:
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)
        self._queues = populate_queues(self._queues, batch)
        if len(self._queues[ACTION]) == 0:
            stacked = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
            warm = None
            if self.config.warm_start and self._last_chunk is not None:
                h = self.config.n_action_steps            # shift out the executed part, pad with the last action
                last = self._last_chunk
                warm = torch.cat([last[:, h:], last[:, -1:].expand(-1, h, -1)], dim=1)
            full = self.generate(stacked, noise=noise, warm=warm)
            self._last_chunk = full
            start = self.config.n_obs_steps - 1
            self._queues[ACTION].extend(full[:, start:start + self.config.n_action_steps].transpose(0, 1))
        return self._queues[ACTION].popleft()

    # ------------------------------------------------------------------ training
    def update(self):
        """EMA teacher update, called by lerobot-train after each optimizer step."""
        step = int(self.train_step.item())
        decay = min(self.config.ema_max_decay, 1.0 - (1.0 + step) ** (-self.config.ema_power))
        with torch.no_grad():
            for pe, p in zip(self.ema.parameters(), self.model.parameters(), strict=True):
                pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
            for be, b_ in zip(self.ema.buffers(), self.model.buffers(), strict=True):
                be.copy_(b_)
        self.train_step += 1

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        cfg = self.config
        batch = self._stack_images(batch)
        a = batch[ACTION]                                            # (B, H, A), normalized
        b, dev = a.shape[0], a.device
        self.ema.eval()
        ctx = self.model.encode(batch)
        drop = torch.rand(b, device=dev) < cfg.p_drop               # observation dropout -> null condition
        ctx = torch.where(drop[:, None, None], self.model.null_ctx.expand_as(ctx), ctx)
        eps = torch.randn_like(a)
        n_sc = int(round(cfg.p_sc * b))
        idx_sc = torch.arange(0, n_sc, device=dev)
        idx_fm = torch.arange(n_sc, b, device=dev)
        logs = {}

        # boundary anchoring: flow matching on the instantaneous velocity (r = t), Eq. 7
        t = torch.rand(len(idx_fm), device=dev)
        a_f, e_f = a[idx_fm], eps[idx_fm]
        z = (1 - t)[:, None, None] * e_f + t[:, None, None] * a_f
        loss_flow = F.mse_loss(self.model.velocity(z, t, t, ctx[idx_fm]), a_f - e_f)
        loss = loss_flow
        logs["l_flow"] = loss_flow.item()

        # self-consistency with the EMA teacher and the time-contracting schedule, Eq. 4-6
        if n_sc > 0 and cfg.lambda_sc > 0:
            a_s, e_s = a[idx_sc], eps[idx_sc]
            t = torch.distributions.Beta(float(cfg.t_beta[0]), float(cfg.t_beta[1])).sample((n_sc,)).to(dev)
            t = t.clamp(0.0, 1.0 - 1e-3)
            dt = torch.sigmoid(cfg.dt_logit_mean + cfg.dt_logit_std * torch.randn(n_sc, device=dev))
            r = torch.minimum(t + dt, torch.ones_like(t))
            r = torch.maximum(r, t + 1e-3)
            rho = max(0.0, 1.0 - float(self.train_step.item()) / max(1, cfg.rho_steps)) ** cfg.rho_power
            m = t + (r - t) * rho * torch.rand(n_sc, device=dev)
            z_t = (1 - t)[:, None, None] * e_s + t[:, None, None] * a_s
            z_m = (1 - m)[:, None, None] * e_s + m[:, None, None] * a_s
            with torch.no_grad():
                ctx_t = self.ema.encode(_sub(batch, idx_sc))
                ctx_t = torch.where(drop[idx_sc][:, None, None], self.ema.null_ctx.expand_as(ctx_t), ctx_t)
                z_r = z_m + (r - m)[:, None, None] * self.ema.velocity(z_m, m, r, ctx_t)
                u_tgt = (z_r - z_t) / (r - t)[:, None, None]
            loss_sc = F.mse_loss(self.model.velocity(z_t, t, r, ctx[idx_sc]), u_tgt)
            loss = loss + cfg.lambda_sc * loss_sc
            logs["l_sc"], logs["rho"] = loss_sc.item(), rho

        # self-guided regularization (CFG-augmentation term with the EMA teacher), Eq. 12-13, on conditioned samples
        n_sg = int(round(cfg.p_sg * len(idx_fm)))
        if n_sg > 0 and cfg.lambda_sg > 0:
            idx_sg = idx_fm[:n_sg]
            idx_sg = idx_sg[~drop[idx_sg]]
            if len(idx_sg) > 0:
                k = len(idx_sg)
                a_g = a[idx_sg]
                t = torch.rand(k, device=dev)
                z = (1 - t)[:, None, None] * torch.randn_like(a_g) + t[:, None, None] * a_g
                u1 = self.model.velocity(z, t, torch.ones_like(t), ctx[idx_sg])
                a_hat = (z + (1 - t)[:, None, None] * u1).detach()
                tp = torch.rand(k, device=dev)
                z2 = (1 - tp)[:, None, None] * torch.randn_like(a_g) + tp[:, None, None] * a_hat
                with torch.no_grad():
                    ctx_c = self.ema.encode(_sub(batch, idx_sg))
                    v_c = self.ema.velocity(z2, tp, tp, ctx_c)
                    v_u = self.ema.velocity(z2, tp, tp, self.ema.null_ctx.expand_as(ctx_c))
                    target = u1.detach() - (v_u - v_c)
                loss_sg = F.mse_loss(u1, target)
                loss = loss + cfg.lambda_sg * loss_sg
                logs["l_sg"] = loss_sg.item()
        return loss, logs
