"""Isaac Lab config for the pedal dustbin (build it first: build_dustbin_usd.py). Import only after the Isaac Sim app
is launched.

dustbin_cfg(xy, yaw_deg, z, fixed)   one articulation: Body -lid-> Lid, Body -pedal-> Pedal (both revolute, radians:
    lid 0 .. LID_OPEN, pedal 0 .. PEDAL_MAX). The lid is a PhysX mimic of the pedal (lid = GEAR x pedal), so pressing
    the pedal opens the lid and the lid's weight closes it again; lifting the lid by hand also moves the pedal.
    The asset's own frame has the pedal at +x; yaw_deg = 180 (default) turns the pedal toward the robot. The origin is
    the floor under the bin: z = 0 on the ground, z = TABLE_TOP_Z on the table.
    fixed=False (default): the bin is free-standing (~1.1 kg), as the real one. fixed=True welds it in place.
"""
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ASSET_DIR = os.path.join(REPO, "data_local", "dustbin_assets")
TABLE_TOP_Z = 0.7256                      # m, the table's collision top (scene.py)
JOINTS = ("lid", "pedal")
LID_OPEN, PEDAL_MAX = math.radians(75.0), math.radians(15.0)
GEAR = 5.0
LID_DAMPING = 0.02                        # N m s/rad: the lid drops shut without bouncing


def yaw_quat(yaw_deg):
    h = math.radians(yaw_deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def dustbin_cfg(xy=(0.60, 0.0), yaw_deg=180.0, z=0.0, fixed=False, prim_path="{ENV_REGEX_NS}/Dustbin"):
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ASSET_DIR, "dustbin.usda"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, fix_root_link=fixed,
                solver_position_iteration_count=16, solver_velocity_iteration_count=1)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat(yaw_deg),
                                                   joint_pos={"lid": 0.0, "pedal": 0.0}),
        actuators={"lid": ImplicitActuatorCfg(joint_names_expr=["lid"], stiffness=0.0, damping=LID_DAMPING, effort_limit_sim=50.0),
                   "pedal": ImplicitActuatorCfg(joint_names_expr=["pedal"], stiffness=0.0, damping=0.0, effort_limit_sim=50.0)})
