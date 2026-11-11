"""Dimensions and grasp numbers of the tabletop objects (blue cup, Pepsi mini can, BODYARMOR 28 oz bottle), shared by
the can-tray and cup-basket tasks. The USD assets themselves are built in objects.py."""
from dataclasses import dataclass


@dataclass
class ObjectConfig:
    kind: str = "cup"                   # asset: "cup" (objects.cup_cfg), "can" (objects.can_cfg) or "bottle" (objects.bottle_cfg)
    height: float = 0.1397              # m; cup 5.5 in (user)
    bottom_radius: float = 0.03175      # m; cup 2.5 in across the bottom (user), 3.5 in across the rim
    pad_tip_height: float = 0.015       # m above the object's bottom where the finger-pad tips end; cup: low on the
                                        # narrow end (pads over 66-75 mm of cup), can: 1 cm below its centre like the block
    gripper_open: float = 0.157         # cup: the real demos' open command (95 mm pad gap); the yaml 0.2577 (87 mm) is
                                        # narrower than the cup's rim
    lift_height: float = 0.10           # m, object bottom above the table while carrying (tray rim 5 cm)
    release_height: float = 0.025       # m, object bottom above the table when the fingers open (cup: the pad tips stay
                                        # 4 cm up, below the rim but clear of the floor)

CUP = ObjectConfig()

CAN = ObjectConfig(kind="can", height=0.1038, bottom_radius=0.0288, pad_tip_height=0.0419, gripper_open=0.2577,
                   release_height=0.015)

# Bottle: 84 mm body against the gripper's 105 mm widest pad gap -> open to 0.05 (~102 mm, 9 mm per side; the yaml 0.2577
# = 87 mm and the real demos' 0.157 = 95 mm are too narrow). Pads on the smooth panel 95-132 mm up (above the grooves,
# just over the centre of mass at 85 mm). 0.87 kg full: carry slip not yet probed.
BOTTLE = ObjectConfig(kind="bottle", height=0.210, bottom_radius=0.035, pad_tip_height=0.097, gripper_open=0.05,
                      release_height=0.015)
