"""Isaac Lab config for the panda plush (build it first: build_softtoy_usd.py). Import only after the Isaac Sim app is
launched.

softtoy_cfg(xy, yaw_deg, z)   one rigid body; the USD carries its mass, colliders, soft contact and friction.
softtoy_deformable_cfg(...)   the same toy as a PhysX FEM soft body (panda_plush_deformable.usda): it squashes where the
    gripper presses. Isaac Lab DeformableObject: state = nodal positions (data.nodal_pos_w), place it with
    write_nodal_state_to_sim; the env needs scene.replicate_physics = False (deformables do not replicate) and
    PHYSICS_HZ physics (sim.dt = 1/120, decimation 8 for 15 Hz control).
Both: the asset's own frame has the face at +x; yaw_deg = 180 (default) turns the face toward the robot. The origin is
the floor under the body, so z = the table top (+1 mm) puts it sitting on the table.
"""
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import DeformableObjectCfg, RigidObjectCfg

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ASSET_DIR = os.path.join(REPO, "data_local", "softtoy_assets")
TABLE_TOP_Z = 0.7256                      # m, the table's collision top (scene.py)
HEAD_CENTRE = (0.0, 0.0, 0.097)           # m, asset frame: centre of the head (softtoy_geometry PARTS["head"])
HEAD_WIDTH = 0.052                        # m, across the head (y)
PHYSICS_HZ = 120                          # the soft body needs 120 Hz physics (its 128 solver iterations at 60 Hz sag)


def yaw_quat(yaw_deg):
    h = math.radians(yaw_deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def softtoy_cfg(xy=(0.46, 0.18), yaw_deg=180.0, z=TABLE_TOP_Z + 0.001, prim_path="{ENV_REGEX_NS}/SoftToy",
                usd="panda_plush.usda"):
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, usd),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat(yaw_deg)))


def softtoy_deformable_cfg(xy=(0.46, 0.18), yaw_deg=180.0, z=TABLE_TOP_Z + 0.001, prim_path="{ENV_REGEX_NS}/SoftToy",
                           usd="panda_plush_deformable.usda"):
    return DeformableObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, usd)),
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat(yaw_deg)))
