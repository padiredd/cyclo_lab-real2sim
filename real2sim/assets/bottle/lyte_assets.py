"""Isaac Lab configs for the LYTE bottle + cap (build them first: lyte_textures.py, build_lyte_usd.py). Import only after
the Isaac Sim app is launched. Origins: bottle = bottom centre (init z = the table top), cap = rim centre.

bottle_cap_cfg  the task asset, one articulation (Bottle -cap_lift-> Riser -cap_twist-> Cap); drive both joints with
                screw.ScrewModel (it owns the joint targets). fixed=True welds the bottle to the world where it is
                spawned / reset (a fixture holding it); fixed=False = a free bottle standing on the table.
cap_cfg         the cap alone, a free rigid body;  bottle_cfg  the bottle alone, a rigid body.
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg

REPO = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", ".."))
ASSET_DIR = os.path.join(REPO, "data_local", "bottle_cap_assets")
TABLE_TOP_Z = 0.7256                      # m, the table's collision top

# screw joint gains (see screw.py): the twist drive is a stiff hold spring whose torque is CAPPED at the thread's
# turning torque (PhysX clamps the drive force: Coulomb-like friction inside the solver); the lift drive is the thread's
# axial stiffness, its target = lead * angle / 2 pi
TWIST_K, TWIST_D = 20.0, 0.06             # N m / rad, N m s / rad (damping ratio ~0.7 with TWIST_ARMATURE)
LIFT_K, LIFT_D = 2.0e4, 90.0              # N / m, N s / m (damping ratio ~0.7 with LIFT_ARMATURE)
TURN_TORQUE = 0.40                        # N m: re-closed (already opened) 38 mm cap, hand-tight; screw.py can change it
# joint armature (effective inertia added in joint space; the cap keeps its real 2.5 g): without it the gripper's pads
# could not turn the cap at all (the light link under a 30-290 N squeeze made PhysX carry almost no friction: the pads
# skated round it, ~0.05 N m). analysis/probe_grasp_height.py --variants: twist 1e-5 / lift 0.05 -> 59 of 60 deg,
# twist 1e-4 / lift 0.2 -> 60 of 60 deg (used), cap+riser x20 mass -> 59 deg; baseline 0 deg.
TWIST_ARMATURE, LIFT_ARMATURE = 1.0e-4, 0.2   # kg m^2, kg


def enable_glass(env_cfg):
    """REQUIRED in any env that renders these assets: the see-through parts (cap, band, neck, finish) are grey materials
    with opacity < 1, which RTX only blends with rtx.raytracing.fractionalCutoutOpacity on (otherwise they render as
    nothing but a shadow). Translucency is switched on too (Isaac Lab's .kit files disable it). Call from the cfg hook."""
    r = env_cfg.sim.render
    r.enable_translucency = True
    r.carb_settings = {**(r.carb_settings or {}), "rtx.raytracing.fractionalCutoutOpacity": True}


def bottle_cap_cfg(xy=(0.48, 0.19), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001, fixed=False,
                   prim_path="{ENV_REGEX_NS}/BottleCap"):
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ASSET_DIR, "bottle_cap_screw.usda"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, fix_root_link=fixed,
                solver_position_iteration_count=32, solver_velocity_iteration_count=1)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat,
                                                   joint_pos={"cap_lift": 0.0, "cap_twist": 0.0}),
        actuators={
            "lift": ImplicitActuatorCfg(joint_names_expr=["cap_lift"], stiffness=LIFT_K, damping=LIFT_D, effort_limit_sim=1000.0,
                                        armature=LIFT_ARMATURE),
            "twist": ImplicitActuatorCfg(joint_names_expr=["cap_twist"], stiffness=TWIST_K, damping=TWIST_D,
                                         effort_limit_sim=TURN_TORQUE, armature=TWIST_ARMATURE),
        })


def cap_cfg(xy=(0.40, 0.30), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001, prim_path="{ENV_REGEX_NS}/CapFree"):
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, "cap_lyte.usda"),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))


def bottle_cfg(xy=(0.48, 0.19), yaw_quat=(1.0, 0.0, 0.0, 0.0), z=TABLE_TOP_Z + 0.001, prim_path="{ENV_REGEX_NS}/BottleAlone"):
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSET_DIR, "bottle_lyte.usda"),
                                   rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], z), rot=yaw_quat))
