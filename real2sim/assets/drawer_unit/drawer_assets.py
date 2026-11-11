"""Isaac Lab config for the mesh drawer unit (build it first: drawer_textures.py, build_drawer_usd.py). Import only
after the Isaac Sim app is launched.

drawer_unit_cfg(xy, yaw_deg, z, fixed)   one articulation: Frame -drawer_top/middle/bottom-> DrawerTop/Middle/Bottom,
    prismatic 0 .. TRAVEL (0.2286 m) along the unit's +x (its front). The asset's own frame has the drawers opening
    toward +x; yaw_deg = 180 (default) turns the front toward the robot (the robot looks along +x). The origin is the
    floor under the unit, so z = 0 puts it on the ground; put it on the table with z = TABLE_TOP_Z.
    fixed=True (default) welds the frame where it is spawned (the real unit is on casters: it would roll when pulled).
    Each drawer joint gets a zero-stiffness implicit actuator with DAMPING (the runners' drag); the robot moves it by
    contact. joint_pos in init_state opens drawers at reset (0 = closed).
"""
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ASSET_DIR = os.path.join(REPO, "data_local", "drawer_unit_assets")
TABLE_TOP_Z = 0.7256                      # m, the table's collision top (scene.py)
TRAVEL = 9.0 * 0.0254
JOINTS = ("drawer_top", "drawer_middle", "drawer_bottom")
DAMPING, MAX_FORCE = 20.0, 200.0          # N s/m, N  (a 0.1 m/s pull costs ~2 N; a real runner needs ~2-5 N)


def yaw_quat(yaw_deg):
    h = math.radians(yaw_deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def drawer_unit_cfg(xy=(0.95, -0.45), yaw_deg=180.0, z=0.0, fixed=True, open_m=(0.0, 0.0, 0.0),
                    prim_path="{ENV_REGEX_NS}/DrawerUnit"):
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ASSET_DIR, "drawer_unit.usda"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, fix_root_link=fixed,
                solver_position_iteration_count=16, solver_velocity_iteration_count=1)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat(yaw_deg),
                                                   joint_pos={j: float(o) for j, o in zip(JOINTS, open_m)}),
        actuators={"drawers": ImplicitActuatorCfg(joint_names_expr=list(JOINTS), stiffness=0.0, damping=DAMPING,
                                                  effort_limit_sim=MAX_FORCE)})
