"""Consistency-distilled diffusion policy ("dpcm"): every field of the DP config plus the distillation settings. The
network, chunking, normalization and DDPM noise schedule (num_train_timesteps, beta_schedule) must match the teacher DP,
because the student starts from the teacher's weights and is trained along the teacher's probability-flow ODE.

Recipe (consistency distillation, Song et al. 2023, as adapted to DDPM-trained epsilon models by Latent Consistency
Models, Luo et al. 2023; Consistency Policy, Prasad et al. RSS 2024, does the same for visuomotor diffusion policies):
the solver grid is every cm_skip-th DDPM step (t_n = n * cm_skip - 1); one DDIM step of the frozen teacher maps x at
t_{n+1} to t_n; the student f(x, t) = c_skip(t) x + c_out(t) x0_pred(x, t) is trained so that f(x_{t_{n+1}}) matches
the EMA target f-(x^_{t_n}) (f(x, -1) = x at the boundary)."""
from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig


@PreTrainedConfig.register_subclass("dpcm")
@dataclass
class DPCMConfig(DiffusionConfig):
    teacher_path: str | None = None    # the trained DP's pretrained_model dir; needed for training only
    cm_skip: int = 5                   # solver grid spacing in DDPM steps (100 / 5 = 20 grid points)
    # Highest grid step used, and where sampling starts from pure noise. The DP's squaredcos schedule leaves
    # abar = 2.4e-7 at t = 99, so x0 = (x - sqrt(1 - abar) eps) / sqrt(abar) multiplies any eps error by ~2000 there;
    # t = 94 has abar = 6.1e-3 (x 12.8, about Stable Diffusion's terminal 4.7e-3 that LCM distils from).
    cm_t_max: int = 94
    cm_ema_decay: float = 0.95         # EMA of the student used as the target network (LCM)
    cm_timestep_scaling: float = 10.0  # boundary-condition parameterization (LCM): c_skip ~ 0 for t >= cm_skip - 1
    cm_sigma_data: float = 0.5
    cm_loss: str = "l2"                # "l2" or "huber" (pseudo-Huber)
    cm_huber_c: float = 0.001
    cm_inference_steps: int = 1        # 1 = one network call per chunk; 2-4 = multistep consistency sampling

    def __post_init__(self):
        super().__post_init__()
        if self.num_train_timesteps % self.cm_skip != 0:
            raise ValueError("`num_train_timesteps` must be a multiple of `cm_skip`.")
        if (self.cm_t_max + 1) % self.cm_skip != 0 or not 0 < self.cm_t_max < self.num_train_timesteps:
            raise ValueError("`cm_t_max` must be a grid step n * cm_skip - 1 below num_train_timesteps.")
        if not 1 <= self.cm_inference_steps <= (self.cm_t_max + 1) // self.cm_skip:
            raise ValueError("`cm_inference_steps` must be between 1 and the number of grid steps.")
        if self.cm_loss not in ("l2", "huber"):
            raise ValueError(f"`cm_loss` must be 'l2' or 'huber'. Got {self.cm_loss}.")
        if self.prediction_type != "epsilon":
            raise ValueError("dpcm distills an epsilon-prediction DP.")
