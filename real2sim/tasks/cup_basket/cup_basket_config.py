"""Numbers for the cup-to-basket handover task (README.md section 2: measured from the 19 real episodes).

Layout in the env frame (m, deg). The "basket" is the can_tray woven tray turned upside down; the cup is placed on its
upturned bottom (the tray's base, 0.245 m square with 3 cm corner radii, 5 cm above the table).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from dataclasses import dataclass, field

from real2sim.assets.objects.object_specs import CUP, ObjectConfig  # noqa: F401  (the can_tray tumbler: 3.5 in rim, 2.5 in bottom, 5.5 in tall)

# The handover task's cup (user measurements 2026-11-03): 6.25 in tall, 3.5 in top, 2 3/8 in bottom, a straight cone
# (assets geometry.CUP_HANDOVER, data_local/can_tray_assets/cup_handover.usda).
CUP_HANDOVER = ObjectConfig(height=0.15875, bottom_radius=0.0301625)
CUP_OLD = CUP                  # the 5.5 in cup of the v0-v2 runs (collector --old_cup)

TRAY_HEIGHT = 0.0826           # m, 3.25 in (user 2026-11-02; was 0.050), assets/geometry.py BASKET["height"]: inverted, the height of the cup's landing
TRAY_BASE_HALF = 0.1225        # m, half the tray base (the upturned bottom the cup lands on)
TRAY_BASE_CORNER = 0.030       # m, corner radius of the base


@dataclass
class LayoutConfig:
    """Real demos. The head-camera homography (analysis/real_positions.json) gave cup x 0.49-0.67, but it is the SIM
    camera's mapping and over-estimates x by ~6 cm: the joint-state FK of the pinch (analysis/real_key_poses.json,
    left TCP over the rim wall) puts the cup at x 0.45-0.57, y 0.12-0.24, and the right hand's release at
    x 0.47-0.52, y -0.33..-0.39 (the cup set near the tray's near-left part). Ranges below follow the FK."""
    cup_x: tuple = (0.44, 0.58)
    cup_y: tuple = (0.10, 0.30)
    cup_yaw: tuple = (0.0, 360.0)          # the cup is round; yaw only turns the texture seam
    tray_x: tuple = (0.40, 0.54)
    tray_y: tuple = (-0.52, -0.36)
    tray_yaw: tuple = (-10.0, 10.0)
    min_gap: float = 0.05                  # m, cup rim to tray edge (they never touch in the real starts)


@dataclass
class SuccessConfig:
    """The cup stands upright on the inverted tray's base, released by both hands, at rest."""
    inside_slack: float = 0.005            # m: cup bottom centre within (TRAY_BASE_HALF - bottom radius + slack) in the tray frame
    max_tilt_deg: float = 15.0
    bottom_z: tuple = (TRAY_HEIGHT - 0.015, TRAY_HEIGHT + 0.015)   # m, cup bottom above the table
    gripper_open_below: float = 0.30       # both gripper joint1 values below this = released
    settle_speed: float = 0.02             # m/s, cup linear speed at the end


@dataclass
class CupBasketConfig:
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    success: SuccessConfig = field(default_factory=SuccessConfig)
    cup: ObjectConfig = field(default_factory=lambda: CUP_HANDOVER)
