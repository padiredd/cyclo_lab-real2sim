# GR00T N1.7 modality config for the sim block-pick datasets (FFW BG2, LeRobot v2 after conversion).
# Copy of examples/CYCLO/ffw_sg2_rev1/ffw_sg2_rev1_config.py with two changes:
#   - action = arm_left + arm_right only (our action vector is 16-dim, no head/lift/odometry)
#   - state  = arm_left + arm_right only (head/lift/odometry are constant in the sim data)

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


_ARM_KEYS = [
    "arm_left",
    "arm_right",
]


ffw_bg2_pick_cube_3cam_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "cam_left_head",
            "cam_left_wrist",
            "cam_right_wrist",
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=_ARM_KEYS,
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=_ARM_KEYS,
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for _ in _ARM_KEYS
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.primitive_instruction"],
    ),
}


register_modality_config(ffw_bg2_pick_cube_3cam_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
