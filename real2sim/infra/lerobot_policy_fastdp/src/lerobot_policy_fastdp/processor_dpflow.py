"""Pre / post processors for dpflow: exactly the diffusion policy's (normalize with the dataset stats, unnormalize the
action)."""
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors


def make_dpflow_pre_post_processors(config, dataset_stats=None):
    return make_diffusion_pre_post_processors(config, dataset_stats=dataset_stats)
