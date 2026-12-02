"""Consistency-distilled diffusion policy (see configuration_dpcm.py for the recipe). The student is LeRobot's DP network
(same state-dict keys); the teacher (frozen DP) and the EMA target are kept OUT of the state dict, so a checkpoint holds
only the student and loads like a DP. They are built on the first training forward: the teacher from
config.teacher_path, the student initialised from it once (a persistent flag survives resume), the target = a copy."""
import copy
import logging

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel, DiffusionPolicy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import get_device_from_parameters, get_dtype_from_parameters
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from .configuration_dpcm import DPCMConfig


class DPCMModel(DiffusionModel):
    def __init__(self, config: DPCMConfig):
        super().__init__(config)
        self.register_buffer("cm_initialized", torch.zeros((), dtype=torch.bool))
        ac = torch.as_tensor(self.noise_scheduler.alphas_cumprod, dtype=torch.float32)
        self.register_buffer("ac", ac, persistent=False)
        self.n_grid = (config.cm_t_max + 1) // config.cm_skip      # grid steps 1..n_grid -> t = skip - 1 .. cm_t_max

    # ---- the consistency function f(x, t) of a DP-shaped network (self, the EMA target or nothing else)
    def _bounds(self, t: Tensor):
        st = t.float() * self.config.cm_timestep_scaling
        sd2 = self.config.cm_sigma_data ** 2
        return sd2 / (st ** 2 + sd2), st / (st ** 2 + sd2).sqrt()

    def consistency_fn(self, net: DiffusionModel, x: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        eps = net.unet(x, t, global_cond=cond)
        a = self.ac[t][:, None, None]
        x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
        if self.config.clip_sample:     # clamp to the action range in the forward pass, identity gradient (straight-through)
            lim = self.config.clip_sample_range
            x0 = x0 + (x0.clamp(-lim, lim) - x0).detach()
        c_skip, c_out = self._bounds(t)
        return c_skip[:, None, None] * x + c_out[:, None, None] * x0

    def _grid_t(self, idx: Tensor) -> Tensor:          # grid index n -> DDPM step n * skip - 1 (n = 0 is the boundary)
        return idx * self.config.cm_skip - 1

    # ---- inference: 1-step or multistep consistency sampling
    def conditional_sample(self, batch_size: int, global_cond: Tensor | None = None,
                           generator: torch.Generator | None = None, noise: Tensor | None = None,
                           num_steps: int | None = None) -> Tensor:
        device, dtype = get_device_from_parameters(self), get_dtype_from_parameters(self)
        x = noise if noise is not None else torch.randn(
            (batch_size, self.config.horizon, self.config.action_feature.shape[0]), dtype=dtype, device=device,
            generator=generator)
        n = num_steps or self.config.cm_inference_steps
        # grid indices N, ..., N/n, from pure noise at t = cm_t_max: 1 step t = [94]; 2 steps [94, 49];
        # 4 steps [94, 69, 49, 24] (LCM spacing)
        idx = np.unique(np.round(np.linspace(self.n_grid, self.n_grid / n, n)).astype(int))[::-1]
        lim = self.config.clip_sample_range
        for j, g in enumerate(idx):
            t = torch.full((x.shape[0],), int(self._grid_t(torch.tensor(g))), device=device, dtype=torch.long)
            x0 = self.consistency_fn(self, x, t, global_cond)
            if self.config.clip_sample:
                x0 = x0.clamp(-lim, lim)
            if j < len(idx) - 1:
                tn = int(self._grid_t(torch.tensor(idx[j + 1])))
                a = self.ac[tn]
                x = a.sqrt() * x0 + (1 - a).sqrt() * torch.randn(x0.shape, device=device, dtype=dtype, generator=generator)
        return x0

    # ---- training: consistency distillation along the teacher's DDIM ODE
    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        assert set(batch).issuperset({OBS_STATE, ACTION, "action_is_pad"})
        assert OBS_IMAGES in batch or OBS_ENV_STATE in batch
        teacher, target = self._teacher, self._target
        cfg = self.config
        x0 = batch[ACTION]
        B = x0.shape[0]
        cond = self._prepare_global_conditioning(batch)
        n = torch.randint(1, self.n_grid + 1, (B,), device=x0.device)
        t, s = self._grid_t(n), self._grid_t(n - 1)                       # s = -1: the boundary (clean actions)
        a_t = self.ac[t][:, None, None]
        x_t = a_t.sqrt() * x0 + (1 - a_t).sqrt() * torch.randn_like(x0)
        with torch.no_grad():
            eps_T = teacher.unet(x_t, t, global_cond=teacher._prepare_global_conditioning(batch))
            x0_T = (x_t - (1 - a_t).sqrt() * eps_T) / a_t.sqrt()
            if cfg.clip_sample:
                x0_T = x0_T.clamp(-cfg.clip_sample_range, cfg.clip_sample_range)
            a_s = torch.where(s >= 0, self.ac[s.clamp_min(0)], torch.ones_like(s, dtype=self.ac.dtype))[:, None, None]
            x_s = a_s.sqrt() * x0_T + (1 - a_s).sqrt() * eps_T              # one DDIM step t -> s of the teacher
            f_tgt = self.consistency_fn(target, x_s, s.clamp_min(0), target._prepare_global_conditioning(batch))
            f_tgt = torch.where((s >= 0)[:, None, None], f_tgt, x_s)       # boundary condition f(x, -1) = x
        f_pred = self.consistency_fn(self, x_t, t, cond)
        if cfg.cm_loss == "huber":
            d = torch.sqrt((f_pred - f_tgt) ** 2 + cfg.cm_huber_c ** 2) - cfg.cm_huber_c
        else:
            d = F.mse_loss(f_pred, f_tgt, reduction="none")
        if cfg.do_mask_loss_for_padding:
            mask = (~batch["action_is_pad"]).unsqueeze(-1)
            return (d * mask).sum() / (mask.sum() * d.shape[-1]).clamp_min(1)
        return d.mean()


class DPCMPolicy(DiffusionPolicy):
    config_class = DPCMConfig
    name = "dpcm"

    def __init__(self, config: DPCMConfig, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self._queues = None
        self.diffusion = DPCMModel(config)
        self._cm_ready = False
        self.reset()

    def _setup_distillation(self):
        cfg = self.config
        if not cfg.teacher_path:
            raise ValueError("dpcm training needs config.teacher_path (the trained DP's pretrained_model dir).")
        device = get_device_from_parameters(self.diffusion)
        teacher_policy = DiffusionPolicy.from_pretrained(cfg.teacher_path)
        tc = teacher_policy.config
        for k in ("horizon", "n_obs_steps", "num_train_timesteps", "beta_schedule", "beta_start", "beta_end",
                  "prediction_type", "down_dims", "vision_backbone", "use_separate_rgb_encoder_per_camera"):
            if getattr(tc, k) != getattr(cfg, k):
                raise ValueError(f"teacher {k}={getattr(tc, k)} != student {getattr(cfg, k)}")
        if list(tc.image_features) != list(cfg.image_features):
            raise ValueError(f"teacher cameras {list(tc.image_features)} != {list(cfg.image_features)}")
        teacher = teacher_policy.diffusion.to(device).eval().requires_grad_(False)
        if not bool(self.diffusion.cm_initialized):
            missing, unexpected = self.diffusion.load_state_dict(teacher.state_dict(), strict=False)
            assert set(missing) <= {"cm_initialized"} and not unexpected, (missing, unexpected)
            self.diffusion.cm_initialized.fill_(True)
            logging.info(f"dpcm: student initialised from the teacher {cfg.teacher_path}")
        target = copy.deepcopy(self.diffusion).eval().requires_grad_(False)
        object.__setattr__(self.diffusion, "_teacher", teacher)    # not submodules: kept out of the state dict
        object.__setattr__(self.diffusion, "_target", target)
        self._cm_ready = True

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, None]:
        if self.training and not self._cm_ready:
            self._setup_distillation()
        return super().forward(batch)

    @torch.no_grad()
    def update(self):
        """EMA target update, called by lerobot-train after each optimizer step."""
        if not self._cm_ready:
            return
        mu = self.config.cm_ema_decay
        target = self.diffusion._target
        for pt, p in zip(target.parameters(), self.diffusion.parameters(), strict=True):
            pt.mul_(mu).add_(p.detach(), alpha=1 - mu)
        for bt, b in zip(target.buffers(), self.diffusion.buffers(), strict=True):
            bt.copy_(b)
