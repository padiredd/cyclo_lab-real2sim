"""Pre / post processors for dpcm: exactly the diffusion policy's. The teacher DP must have been trained on the same
dataset, so its normalization stats equal the student's."""
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors


def make_dpcm_pre_post_processors(config, dataset_stats=None):
    return make_diffusion_pre_post_processors(config, dataset_stats=dataset_stats)
