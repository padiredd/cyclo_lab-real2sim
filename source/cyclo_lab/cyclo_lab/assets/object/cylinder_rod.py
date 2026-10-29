import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

# A 32-sided convex mesh rather than a smooth CylinderCfg: PhysX has no rolling resistance, and the smooth cylinder
# collider creeps into a roll on a level table from solver noise alone. A faceted rod resting on a flat face stays put.
# Rotate it about its long axis by half a facet (5.625 deg) so a face, not an edge, is down.

CYLINDER_ROD_CFG = RigidObjectCfg(
    spawn=sim_utils.MeshCylinderCfg(
        # 9 cm diameter (user's choice, 2026-10-20); the real gripper stopped on the real rod at 0.456, where the sim
        # fingertip gap is 7.0 cm, and image measurements gave ~6-9 cm, so the real size is not settled
        radius=0.045,
        height=0.95,          # 95 cm long
        axis="Z",             # the long axis: "Z" = standing up, "X"/"Y" = lying down
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        # high friction for the taped rod (2.0, user's choice); "max" so the gripper's material does not average it down
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=2.0, dynamic_friction=2.0, friction_combine_mode="max"
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.01, 0.08)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, 0.475], rot=[1.0, 0.0, 0.0, 0.0]),
)
