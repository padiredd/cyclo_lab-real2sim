"""LeRobot policy plugin: One-Step Flow Policy (arXiv 2603.12480). Importing it registers policy type "ofp"
(lerobot-train discovers installed packages named lerobot_policy_*)."""
from .configuration_ofp import OFPConfig  # noqa: F401
from .modeling_ofp import OFPPolicy  # noqa: F401
from .processor_ofp import make_ofp_pre_post_processors  # noqa: F401
