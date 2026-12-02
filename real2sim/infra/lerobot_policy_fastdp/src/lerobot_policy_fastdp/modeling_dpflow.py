"""Flow-matching diffusion policy: LeRobot's DiffusionPolicy / DiffusionModel with the denoising objective replaced by
rectified-flow velocity matching and the DDPM sampler replaced by Euler integration. Encoders, U-Net, observation
handling, action chunking and select_action are the DP's own code (inherited)."""
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel, DiffusionPolicy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import get_device_from_parameters, get_dtype_from_parameters
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from .configuration_dpflow import DPFlowConfig


class DPFlowModel(DiffusionModel):
    def _sample_t(self, n: int, device) -> Tensor:
        cfg = self.config
        if cfg.flow_t_sampling == "logit_normal":
            return torch.sigmoid(cfg.flow_logit_mean + cfg.flow_logit_std * torch.randn(n, device=device))
        return torch.rand(n, device=device)

    def conditional_sample(self, batch_size: int, global_cond: Tensor | None = None,
                           generator: torch.Generator | None = None, noise: Tensor | None = None,
                           num_steps: int | None = None) -> Tensor:
        device, dtype = get_device_from_parameters(self), get_dtype_from_parameters(self)
        x = noise if noise is not None else torch.randn(
            (batch_size, self.config.horizon, self.config.action_feature.shape[0]), dtype=dtype, device=device,
            generator=generator)
        n = num_steps or self.config.num_flow_steps
        ts = torch.linspace(1.0, 0.0, n + 1, device=device, dtype=dtype)
        for i in range(n):
            t = torch.full((x.shape[0],), float(ts[i]) * self.config.flow_time_scale, device=device, dtype=dtype)
            v = self.unet(x, t, global_cond=global_cond)
            x = x + (ts[i + 1] - ts[i]) * v
        if self.config.clip_sample:
            x = x.clamp(-self.config.clip_sample_range, self.config.clip_sample_range)
        return x

    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        assert set(batch).issuperset({OBS_STATE, ACTION, "action_is_pad"})
        assert OBS_IMAGES in batch or OBS_ENV_STATE in batch
        assert batch[ACTION].shape[1] == self.config.horizon
        assert batch[OBS_STATE].shape[1] == self.config.n_obs_steps
        global_cond = self._prepare_global_conditioning(batch)
        x0 = batch[ACTION]
        eps = torch.randn_like(x0)
        t = self._sample_t(x0.shape[0], x0.device)
        xt = (1.0 - t)[:, None, None] * x0 + t[:, None, None] * eps
        pred = self.unet(xt, t * self.config.flow_time_scale, global_cond=global_cond)
        loss = F.mse_loss(pred, eps - x0, reduction="none")
        if self.config.do_mask_loss_for_padding:
            mask = (~batch["action_is_pad"]).unsqueeze(-1)
            return (loss * mask).sum() / (mask.sum() * loss.shape[-1]).clamp_min(1)
        return loss.mean()


class DPFlowPolicy(DiffusionPolicy):
    """The DP with a flow-matching model; everything else (queues, chunking, state augmentation) is inherited."""

    config_class = DPFlowConfig
    name = "dpflow"

    def __init__(self, config: DPFlowConfig, **kwargs):
        PreTrainedPolicy.__init__(self, config)      # not DiffusionPolicy.__init__: it would build a DDPM model first
        config.validate_features()
        self.config = config
        self._queues = None
        self.diffusion = DPFlowModel(config)
        self.reset()
