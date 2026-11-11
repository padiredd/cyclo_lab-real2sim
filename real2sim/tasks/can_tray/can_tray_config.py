"""Every number for the object-in-tray demonstrations in one place (the pick-cube settings it reuses come from
collect_config.py: IK, scene/cameras). The object is the blue cup (user, 2026-10-29), the Pepsi can (the first object)
or the BODYARMOR 28 oz bottle (2026-10-30).
Named can_tray_config.py, not config.py: a module called config clashes with Isaac Sim's bundled cv2/config.py.
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from dataclasses import dataclass, field

from real2sim.assets.objects.object_specs import BOTTLE, CAN, CUP, ObjectConfig  # noqa: F401  (re-exported)
from real2sim.common.collect_config import IKConfig, SceneConfig

TRAY_FLOOR_HALF = 0.1225                # m, half the tray's floor width (assets/geometry.py TRAY base / 2)


@dataclass
class PlacementConfig:
    obj_centre: tuple = (0.48, 0.19)    # m, the old block spot (user, 2026-10-29)
    obj_jitter: float = 0.03            # m, uniform +- in x and y (as the block)
    tray_centre: tuple = (0.53, -0.06)  # m; the whole tray (with its jitter) inside the head camera image
                                        # (analysis/tray_in_head_view.py: x >= 0.53) and 2.9 cm clear of the cup's rim
    tray_jitter: float = 0.015          # m, uniform +- in x and y
    tray_yaw_deg: float = 5.0           # deg, uniform +-
    drop_offset: tuple = (-0.04, 0.05)  # m, drop point relative to the tray centre (world axes): the tray's near-left
                                        # part, where the left hand reaches (README "Block-style grasp")
    drop_jitter: float = 0.015          # m, uniform +- in x and y around that


@dataclass
class GraspConfig:
    # block-style grasp (pick-cube GraspConfig), joint3 locked (user, 2026-10-29)
    tilt_deg: tuple = (20.0, 31.0)      # the block's 12-31 deg, minus 12-20: a 12 deg grasp cannot carry the object as
                                        # far right as the tray (right-reach survey: -0.05 m vs -0.125 m at 31 deg)
    azimuth_deg: tuple = (-70.0, -10.0) # as the block
    pregrasp_dist: float = 0.08         # m back along the approach axis
    retreat_height: float = 0.10        # m straight up after letting go
    # reach, approach, close, hold, lift, carry, lower, release, retreat, home (s)
    durations_s: tuple = (5.0, 2.0, 0.7, 0.5, 1.5, 3.0, 1.5, 0.7, 1.2, 2.5)
    extra_s: float = 2.0                # a motion phase may take this much longer to converge
    pos_tol: float = 0.01               # m
    ang_tol_deg: float = 5.0
    gripper_close: float = 0.79         # real close command; the fingers stop on the object


@dataclass
class SuccessConfig:
    inside_slack: float = 0.005         # m; object centre within (tray floor half width - bottom radius + slack) of the
                                        # tray centre, in the tray frame
    max_tilt_deg: float = 15.0          # the object ends upright
    max_bottom_z: float = 0.02          # m, object bottom above the table (resting on the tray floor at 0.004)

    def inside_margin(self, obj: ObjectConfig):
        return TRAY_FLOOR_HALF - obj.bottom_radius + self.inside_slack


@dataclass
class CanTrayConfig:
    obj: ObjectConfig = field(default_factory=ObjectConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    ik: IKConfig = field(default_factory=IKConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    success: SuccessConfig = field(default_factory=SuccessConfig)
    arm: str = "l"
