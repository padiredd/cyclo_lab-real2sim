"""LeRobot policy plugin: fast-inference variants of the diffusion policy with the DP's own network (ResNet-18 per camera
+ conditional 1-D U-Net), so only the training objective and the sampler differ from the DP:
  - "dpflow": flow matching (rectified flow), sampled with a few Euler steps;
  - "dpcm":   consistency distillation from a trained DP (the teacher), sampled in 1-4 steps.
Checkpoints keep the DP's state-dict layout (diffusion.rgb_encoder.*, diffusion.unet.*) and the DP's pre/post
processors. lerobot-train discovers installed packages named lerobot_policy_*."""
from .configuration_dpcm import DPCMConfig  # noqa: F401
from .configuration_dpflow import DPFlowConfig  # noqa: F401
from .modeling_dpcm import DPCMPolicy  # noqa: F401
from .modeling_dpflow import DPFlowPolicy  # noqa: F401
from .processor_dpcm import make_dpcm_pre_post_processors  # noqa: F401
from .processor_dpflow import make_dpflow_pre_post_processors  # noqa: F401
