"""Flow-matching diffusion policy ("dpflow"): every field of the DP config (same encoders, U-Net, chunking, optimizer,
normalization) plus the flow settings. The DDPM/DDIM fields are inherited but unused."""
from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig


@PreTrainedConfig.register_subclass("dpflow")
@dataclass
class DPFlowConfig(DiffusionConfig):
    # Rectified flow: x_t = (1 - t) * action + t * noise, t in [0, 1] (t = 1 is pure noise); the U-Net predicts the
    # velocity (noise - action). Inference integrates from t = 1 to 0 with num_flow_steps Euler steps.
    num_flow_steps: int = 10
    # The U-Net's sinusoidal step embedding sees t * flow_time_scale (the DP feeds integer steps 0-99, so 100 keeps
    # the embedding in the range it was designed for).
    flow_time_scale: float = 100.0
    # Training time sampling: "uniform" or "logit_normal" (SD3-style, more weight on mid t).
    flow_t_sampling: str = "uniform"
    flow_logit_mean: float = 0.0
    flow_logit_std: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.num_flow_steps < 1:
            raise ValueError("`num_flow_steps` must be >= 1.")
        if self.flow_t_sampling not in ("uniform", "logit_normal"):
            raise ValueError(f"`flow_t_sampling` must be 'uniform' or 'logit_normal'. Got {self.flow_t_sampling}.")
