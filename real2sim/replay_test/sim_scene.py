"""The sim scene the replay test runs in, and the settings it can change (SimParams). Shared by replay.py and the fits.

Default = the scene of the SG2 rod-pick evaluation (rollout_diffusion_policy.py --robot sg2 --cad_gripper
--wrist_calib): FFW_SG2 with the ROBOTIS CAD gripper, calibrated wrist cameras, head camera, the env's table, lights
and rod. Every alignment step changes a SimParams field (default = the old value), so a run's config.json says
exactly which scene it used. Import only after the Isaac Sim app is launched.

Tasks (TASK_OBJECTS): the same robot and room, with the task's objects instead of the rod:
  rod_pick    the env's rod (navy cylinder lying along y)
  block_pick  the lime foam block with the hole (common/scene.py cube_cfg, the block collectors' block)
  cup_basket  the 6.25 in blue cup (upright) and the woven basket turned upside down (tasks/cup_basket scene)
"""
import dataclasses
import json
import math
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root

import isaaclab.sim as sim_utils  # noqa: E402

from real2sim.common.cameras import REAL_HEAD_K, add_head_camera, rod_rot_with_yaw  # noqa: E402
from real2sim.common.collect_config import BoardConfig, CubeConfig, SceneConfig  # noqa: E402
from real2sim.common.env import SceneVariation, build_env_cfg  # noqa: E402
from real2sim.common.real_table import apply_real_table, load_spec  # noqa: E402
from real2sim.common.scene import board_cfgs, cube_cfg, sg2_path, use_sg2  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
WRIST_ROT90 = 1          # landscape render -> portrait 424x240, like the real wrist videos
TABLE_TOP = 0.7256       # the env table's collision top (m)
TASK_OBJECTS = {"rod_pick": ("rod",), "block_pick": ("block",), "cup_basket": ("cup", "basket")}
BASKET_HEIGHT = 0.0826   # m, the upturned basket's base above the table (tasks/cup_basket/cup_basket_config.TRAY_HEIGHT)
FLIPPED = (0.0, 1.0, 0.0, 0.0)  # wxyz, 180 deg about x: the basket upside down


@dataclasses.dataclass
class SimParams:
    # ---- dynamics
    physics_hz: float = 100.0      # physics steps per second (the env default is 60; the real commands come at 100 Hz)
    cmd_delay_ms: float = 0.0      # apply each command this late (the real arm follows its commands ~160 ms late)
    gripper_delay_ms: float | None = None  # the gripper commands' delay (None = cmd_delay_ms); the real gripper trails
                                           # its command by only ~80 ms, the arm by ~160
    robot_gravity: bool = False    # the eval scenes run the robot with gravity off
    gripper_max: float = 1.10      # gripper command cap (finger joint upper limit), as in the rod-pick evaluation
    gripper_armature: float = 0.01
    actuators: dict = dataclasses.field(default_factory=dict)  # {actuator group: {stiffness/damping/...: value}}
    settle_s: float = 0.5          # hold at the first real joint state before the replay starts
    close_rise: float = 0.25       # the gripper starts closing when its command rises this far above its lowest value
    gripper_lock: dict | None = None  # common/gripper_lock.GripperLock kwargs ({} = defaults): a stalled finger cannot be
                                      # pushed open, like the real geared gripper; None = off
    # ---- scene
    wrist_calib: str = "real2sim/assets/real_gripper/wrist_calib"
    cad_gripper: bool = True
    board: bool = False            # the real table's far-edge foam board
    table_raise: float = 0.0       # m the table (and board) go up; the real table sits higher relative to the robot
    head_lens_real: bool = False   # head camera lens from the real ZED camera_info (fx 335.83, cx 328.08, cy 182.04)
    head_calib: str | None = None  # json {offset_pos, offset_rot}: the head camera mount fitted by fit_head_cam.py
    robot_semantic: bool = False   # tag the robot "robot" in semantic segmentation (fit_head_cam.py)
    light_scale: float = 1.0       # all light intensities x this (common.env.SceneVariation.light_scale)
    real_look: str | None = None   # look json fitted to the real frames (common/real_look.py, look/README.md): applied
                                   # after the scene is built; its camera mounts / lens override head_calib, wrist_calib
    real_table: str | None = None  # look json whose "table" entry (the measured real table + board) replaces the env's
                                   # table collision and the board (common/real_table.py); None = real_look's entry
    # ---- rod (rod_pick; None = the env's rod: 9 cm, navy)
    rod_poses: str = "rollouts/rod_alignment/pick-blue-cylinder-left-arm_sg2_real_start_pose/rod_alignment.json"
    rod_radius: float | None = None
    rod_length: float | None = None
    rod_color: list | None = None  # diffuse RGB 0-1
    rod_roughness: float | None = None
    # ---- block_pick / cup_basket objects
    object_poses: str | None = None  # json {episode: {object: {x, y, yaw_deg}}} from fit_objects.py (all but rod_pick)
    block_size: list = (0.05, 0.05, 0.04)   # m, x y z: the user's 5 x 5 x 4 cm foam block (collect_config.CubeConfig)
    block_hole_radius: float = 0.01
    block_mass: float = 0.05
    block_friction: float = 1.5
    cup_usd: str = "cup_handover.usda"      # in data_local/can_tray_assets (hollow, pinchable rim)
    basket_usd: str = "basket.usda"
    object_scale: dict = dataclasses.field(default_factory=dict)  # {cup / basket: footprint (x, y) scale}, height kept
    # soft contact per object {object: [stiffness N/m, damping N s/m]}: PhysX compliant contacts on the object's
    # material, so the gripper sinks into it like into the real foam block / thin plastic cup (0 = rigid)
    compliance: dict = dataclasses.field(default_factory=dict)
    object_friction: dict = dataclasses.field(default_factory=dict)  # {cup: mu}: static = dynamic friction on the cup's
                                                                     # own USD material (the asset has 1.0, "max" combine)
    object_rigid: dict = dataclasses.field(default_factory=dict)  # {object: {angular_damping / linear_damping: value}}


def load_params(path=None, **overrides):
    p = SimParams()
    for k, v in {**(json.load(open(path)) if path else {}), **overrides}.items():
        assert hasattr(p, k), f"unknown param {k}"
        setattr(p, k, v)
    return p


def rod_rest_z(radius, table_raise=0.0):
    """Centre height of the 32-sided rod resting on a flat face on the (raised) table."""
    return TABLE_TOP + table_raise + radius * math.cos(math.pi / 32)


def rod_spawn(base_spawn, p: SimParams, radius=None, kinematic=False, semantic=False, length=None):
    spawn = base_spawn
    r = radius if radius is not None else p.rod_radius
    if r is not None:
        spawn = spawn.replace(radius=r)
    L = length if length is not None else p.rod_length
    if L is not None:
        spawn = spawn.replace(height=L)
    if p.rod_color is not None:
        spawn = spawn.replace(visual_material=spawn.visual_material.replace(diffuse_color=tuple(p.rod_color)))
    if p.rod_roughness is not None:
        spawn = spawn.replace(visual_material=spawn.visual_material.replace(roughness=p.rod_roughness))
    soft = p.compliance.get("rod")
    if soft:   # the foam rod gives under the fingers (compliant contact, like the block)
        spawn = spawn.replace(physics_material=spawn.physics_material.replace(
            compliant_contact_stiffness=float(soft[0]), compliant_contact_damping=float(soft[1])))
    if kinematic:
        spawn = spawn.replace(rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True))
    if semantic:
        spawn = spawn.replace(semantic_tags=[("class", "rod")])
    return spawn


# ------------------------------------------------------------------------------------------------ task objects
def object_cfg(name, p: SimParams, kinematic=False, semantic=None, prim_name=None, block_size=None, scale=None):
    """RigidObjectCfg of a block_pick / cup_basket object. semantic: class tag for segmentation (fits), prim_name: a
    different prim (several variants of one object in a fit), block_size: override p.block_size, scale: override
    p.object_scale (cup / basket footprint scale)."""
    from isaaclab.assets import RigidObjectCfg
    from real2sim.assets.objects.objects import cup_cfg, tray_cfg
    soft = p.compliance.get(name)
    if name == "block":
        cube = CubeConfig(size=tuple(block_size or p.block_size), hole_radius=p.block_hole_radius, mass=p.block_mass,
                          friction=p.block_friction)
        cfg = cube_cfg(cube)
        if soft:
            mat = cfg.spawn.physics_material.replace(compliant_contact_stiffness=float(soft[0]),
                                                     compliant_contact_damping=float(soft[1]))
            cfg.spawn = cfg.spawn.replace(physics_material=mat)
    elif name == "cup":
        cfg = cup_cfg(hollow=True, usd=p.cup_usd)
    elif name == "basket":
        cfg = tray_cfg(usd=p.basket_usd)
    else:
        raise ValueError(name)
    if p.object_rigid.get(name):
        cfg.spawn = cfg.spawn.replace(rigid_props=(cfg.spawn.rigid_props or sim_utils.RigidBodyPropertiesCfg()).replace(
            **p.object_rigid[name]))
    s = scale if scale is not None else p.object_scale.get(name)
    if s is not None and name != "block":
        cfg.spawn = cfg.spawn.replace(scale=(float(s), float(s), 1.0))
    if kinematic:
        cfg.spawn = cfg.spawn.replace(rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,
                                                                                   disable_gravity=True))
    if semantic:
        cfg.spawn = cfg.spawn.replace(semantic_tags=[("class", semantic)])
    if prim_name:
        cfg.prim_path = "{ENV_REGEX_NS}/" + prim_name
    return cfg


def object_rest(name, p: SimParams, block_size=None):
    """(root height z, base orientation wxyz) of an object resting on the (raised) table; yaw turns the base orientation
    about world z (rod_rot_with_yaw). The block's root is its centre, the cup's and basket's their bottom centre (the
    basket's turned upside down, so its origin, the base, is BASKET_HEIGHT up and the rim stands on the table)."""
    top = TABLE_TOP + p.table_raise
    if name == "block":
        return top + (block_size or p.block_size)[2] / 2 + 0.0005, (1.0, 0.0, 0.0, 0.0)
    if name == "cup":
        return top + 0.001, (1.0, 0.0, 0.0, 0.0)
    if name == "basket":
        return top + 0.001 + BASKET_HEIGHT, FLIPPED
    raise ValueError(name)


def object_pose7(name, p: SimParams, pose, block_size=None):
    """[x, y, z, qw, qx, qy, qz] for a pose dict {x, y, yaw_deg[, dz]} of a resting object."""
    z, rot = object_rest(name, p, block_size)
    return [pose["x"], pose["y"], z + pose.get("dz", 0.0), *rod_rot_with_yaw(rot, pose.get("yaw_deg", 0.0))]


def set_usd_material(stage, env_paths, prim_name, stiffness=None, damping=None, friction=None):
    """Change every physics material under <env>/<prim_name> (objects spawned from a USD file, whose material lives in
    the file: the cup): PhysX compliant contact (stiffness, damping) and/or static = dynamic friction."""
    from pxr import Usd, UsdPhysics, PhysxSchema
    n = 0
    for env in env_paths:
        root = stage.GetPrimAtPath(f"{env}/{prim_name}")
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.MaterialAPI):
                if stiffness is not None:
                    api = PhysxSchema.PhysxMaterialAPI.Apply(prim)
                    api.CreateCompliantContactStiffnessAttr().Set(float(stiffness))
                    api.CreateCompliantContactDampingAttr().Set(float(damping))
                if friction is not None:
                    mat = UsdPhysics.MaterialAPI(prim)
                    mat.CreateStaticFrictionAttr().Set(float(friction))
                    mat.CreateDynamicFrictionAttr().Set(float(friction))
                n += 1
    return n


# ------------------------------------------------------------------------------------------------ scene
def build_scene(p: SimParams, device, num_envs=1, camera_types=("rgb",), rod_kinematic=False, rod_semantic=False,
                task="rod_pick", objects=True):
    """objects: add the task's objects (False = robot and room only, e.g. for a fit that adds its own variants)."""
    calib = {f"{s}_wrist_cam": json.load(open(REPO / p.wrist_calib / f"{s}.json")) for s in ("left", "right")}
    env_cfg = build_env_cfg(num_envs, device, wrist_rot90=WRIST_ROT90, gripper_armature=p.gripper_armature,
                            wrist_calib=calib, variation=SceneVariation(light_scale=p.light_scale))
    add_head_camera(env_cfg.scene)
    use_sg2(env_cfg, SceneConfig(robot="sg2", cad_gripper=p.cad_gripper, gripper_armature=p.gripper_armature))
    env_cfg.scene.head_cam.prim_path = sg2_path(env_cfg.scene.head_cam.prim_path)
    head = env_cfg.scene.head_cam
    if p.head_lens_real:
        head.spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            REAL_HEAD_K, width=head.width, height=head.height, focal_length=10.4, clipping_range=(0.01, 100.0))
    if p.head_calib:
        c = json.load(open(REPO / p.head_calib))
        head.offset = head.offset.replace(pos=tuple(c["offset_pos"]), rot=tuple(c["offset_rot"]))
    if p.robot_semantic:
        robot_cfg = env_cfg.scene.robot
        robot_cfg.spawn = robot_cfg.spawn.replace(semantic_tags=[("class", "robot")])
    for name in ("head_cam", "left_wrist_cam", "right_wrist_cam"):
        cam = getattr(env_cfg.scene, name)
        cam.data_types = list(camera_types)
        cam.colorize_semantic_segmentation = False
    if p.table_raise:
        table = env_cfg.scene.table
        x, y, z = table.init_state.pos
        env_cfg.scene.table = table.replace(init_state=table.init_state.replace(pos=(x, y, z + p.table_raise)))
    if p.board:
        board = BoardConfig()
        if p.table_raise:
            board = dataclasses.replace(board, base_z=board.base_z + p.table_raise,
                                        patch_profile=tuple((py, pz + p.table_raise) for py, pz in board.patch_profile))
        for name, c in board_cfgs(board).items():
            setattr(env_cfg.scene, name, c)
    table_spec = load_spec(p.real_table or p.real_look)
    if table_spec:     # the measured real table and board (physics; the look draws the table top)
        apply_real_table(env_cfg, table_spec)
    if task == "rod_pick" and objects:
        rod = env_cfg.scene.rod
        spawn = rod_spawn(rod.spawn, p, kinematic=rod_kinematic, semantic=rod_semantic)
        # spawn it resting on the (raised) table: the env's default height (0.770) is inside a raised table, and the
        # contact pushing it out made the first replayed episode's rod roll ~3 cm (rod ep 0 in aligned_v1/v2)
        x, y, _ = rod.init_state.pos
        env_cfg.scene.rod = rod.replace(spawn=spawn, init_state=rod.init_state.replace(
            pos=(x, y, rod_rest_z(spawn.radius, p.table_raise) + 0.0005)))
    else:
        env_cfg.scene.rod = None
        if objects:
            for name in TASK_OBJECTS[task]:
                cfg = object_cfg(name, p)
                z, rot = object_rest(name, p)
                cfg.init_state = cfg.init_state.replace(pos=(0.5, 0.0 if name != "basket" else -0.45, z), rot=rot)
                setattr(env_cfg.scene, name, cfg)
    robot = env_cfg.scene.robot
    if p.robot_gravity:
        robot.spawn = robot.spawn.replace(rigid_props=robot.spawn.rigid_props.replace(disable_gravity=False))
    if p.actuators:
        robot.actuators = {**robot.actuators, **{g: robot.actuators[g].replace(**kv) for g, kv in p.actuators.items()}}
    # one physics step per command, no automatic rendering (frames are rendered when asked for)
    env_cfg.sim.dt = 1.0 / p.physics_hz
    env_cfg.decimation = 1
    env_cfg.sim.render_interval = 10**9
    return env_cfg


def after_build(env, p: SimParams, task):
    """Settings that can only be made on the built stage (soft contact / friction on the cup's own USD material)."""
    if task == "cup_basket" and (p.compliance.get("cup") or p.object_friction.get("cup")):
        import omni.usd
        k, c = p.compliance.get("cup") or (None, None)
        n = set_usd_material(omni.usd.get_context().get_stage(), env.unwrapped.scene.env_prim_paths, "Cup", k, c,
                             p.object_friction.get("cup"))
        assert n > 0, "no physics material found on the cup"
