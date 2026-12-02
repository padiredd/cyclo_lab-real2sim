"""One-Step Flow Policy (OFP), arXiv 2603.12480 ("One-Step Flow Policy: Self-Distillation for Fast Visuomotor
Policies", Li, Sun, Chen), as a LeRobot policy plugin. Values marked [paper] are from its Section 3 / Appendix B.3 /
Table 7; [ours] are choices for the FFW SG2 throw data and the robot's deploy loop (see the package README)."""
from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, DiffuserSchedulerConfig


@PreTrainedConfig.register_subclass("ofp")
@dataclass
class OFPConfig(PreTrainedConfig):
    # ---- observations / action chunk [ours: the same as our diffusion-policy recipe, so the robot loop is unchanged]
    n_obs_steps: int = 1
    horizon: int = 64
    n_action_steps: int = 32
    drop_n_last_frames: int = 7
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    # ---- image encoder: ResNet-18 per camera, trained end to end [paper B.1]; the DiffusionRgbEncoder fields
    vision_backbone: str = "resnet18"
    resize_shape: tuple[int, int] | None = None
    crop_ratio: float = 1.0
    crop_shape: tuple[int, int] | None = None
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = True

    # ---- velocity network: DiT, 12 layers, 8 heads, width 768, time + interval embeddings 128 each, concatenated
    #      and projected, observations by cross-attention [paper B.2]
    dit_layers: int = 12
    dit_heads: int = 8
    dit_hidden: int = 768
    dit_mlp_ratio: float = 4.0
    dit_dropout: float = 0.0
    time_embed_dim: int = 128

    # ---- OFP training [paper 3.1-3.2, B.3, Table 7]
    p_sc: float = 0.2                 # batch fraction for the self-consistency loss (the rest: flow matching, r = t)
    p_sg: float = 0.1                 # fraction of the flow-matching part that also gets the self-guidance loss
    lambda_sc: float = 1.0
    lambda_sg: float = 0.05
    p_drop: float = 0.1               # observation replaced by the learned null condition (for the guidance branch)
    t_beta: tuple = (1.0, 1.5)        # self-consistency start time t ~ Beta(a, b)
    dt_logit_mean: float = -0.2       # interval dt ~ logit-normal(mean, std), r = min(t + dt, 1)
    dt_logit_std: float = 1.0
    rho_power: float = 1.0            # time-contracting schedule rho(s) = (1 - s / rho_steps)^power [ours: power]
    rho_steps: int = 100000           # set to the training steps
    ema_power: float = 0.75           # EMA teacher decay 1 - (1 + step)^-power, capped at ema_max_decay
    ema_max_decay: float = 0.9999

    # ---- inference [paper 3.2 "Inference", 3.3]
    num_inference_steps: int = 1      # 1 = a single jump from noise: a = eps + u(eps, 0, 1 | o)
    warm_start: bool = False          # select_action only: start from the previous chunk's unexecuted part at t_w
    warm_start_t: float = 0.15
    clip_sample: bool = True          # [ours] keep the normalized action inside the training range
    clip_sample_range: float = 1.0
    infer_with_ema: bool = True       # [ours] sample with the EMA weights (as diffusion-policy codebases do)

    # ---- optimizer: AdamW 1e-4, betas (0.95, 0.999), weight decay 1e-6, cosine with 500 warm-up steps [paper B.3]
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple = (0.95, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    optimizer_grad_clip_norm: float = 10.0
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500

    def __post_init__(self):
        super().__post_init__()
        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(f"`vision_backbone` must be a ResNet variant. Got {self.vision_backbone}.")
        if self.dit_hidden % self.dit_heads != 0:
            raise ValueError("`dit_hidden` must be divisible by `dit_heads`.")
        if not (0.0 <= self.p_sc < 1.0 and 0.0 <= self.p_sg <= 1.0 and 0.0 <= self.p_drop < 1.0):
            raise ValueError("p_sc, p_sg, p_drop must be fractions.")
        if self.num_inference_steps < 1:
            raise ValueError("`num_inference_steps` must be >= 1.")
        if self.n_action_steps > self.horizon - self.n_obs_steps + 1:
            raise ValueError("n_action_steps must be <= horizon - n_obs_steps + 1.")
        if self.resize_shape is not None and self.crop_ratio < 1.0:
            self.crop_shape = (int(self.resize_shape[0] * self.crop_ratio), int(self.resize_shape[1] * self.crop_ratio))

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.optimizer_lr, betas=self.optimizer_betas, eps=self.optimizer_eps,
                           weight_decay=self.optimizer_weight_decay, grad_clip_norm=self.optimizer_grad_clip_norm)

    def get_scheduler_preset(self) -> DiffuserSchedulerConfig:
        return DiffuserSchedulerConfig(name=self.scheduler_name, num_warmup_steps=self.scheduler_warmup_steps)

    def validate_features(self) -> None:
        if len(self.image_features) == 0 and self.env_state_feature is None:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")
        if len(self.image_features) > 0:
            first_key, first_ft = next(iter(self.image_features.items()))
            for key, ft in self.image_features.items():
                if ft.shape != first_ft.shape:
                    raise ValueError(f"`{key}` does not match `{first_key}`; all image shapes must match.")

    @property
    def observation_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None
