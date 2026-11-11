"""Isaac Lab configs for the can, cup, bottle (+ its cap) and tray assets (build them first: textures.py, build_usd.py).

Each USD file carries its own rigid body, mass, colliders and friction (build_usd.py); the origin is the bottom centre,
so init z = the table top. Import only after the Isaac Sim app is launched.
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ASSET_DIR = os.path.join(REPO, "data_local", "can_tray_assets")
TABLE_TOP_Z = 0.7256          # m, the table's collision top (scene.table_top_z)


def can_cfg(xy=(0.48, 0.19), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Can",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, "can.usda"),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))


def cup_cfg(xy=(0.48, 0.19), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001, hollow=False, usd=None):
    """hollow: cup_hollow.usda (floor + wall-slab colliders, the rim can be pinched; cup_basket task).
    usd: another cup file in ASSET_DIR (cup_handover.usda: the handover task's 6.25 in cup)."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cup",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, usd or ("cup_hollow.usda" if hollow else "cup.usda")),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))


def bottle_cfg(xy=(0.48, 0.19), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bottle",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, "bottle.usda"),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))


CAP_SEAT_Z = 0.1935           # m above the bottle's bottom: the screwed-down cap's rim (geometry.BOTTLE["cap_seat_z"])


def cap_cfg(xy=(0.48, 0.19), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001 + CAP_SEAT_Z):
    """The bottle's cap, a separate rigid body with a real internal thread; the default pose (z, yaw = the bottle's)
    is screwed down on a bottle standing at xy. It must be placed at the bottle's yaw: the ridges interleave at yaw 0."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cap",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, "cap.usda"),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))


def tray_cfg(xy=(0.40, -0.12), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001, usd="tray.usda"):
    """usd: "basket.usda" = the 3.25 in tall tray of the cup_basket task."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Tray",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, usd),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))
