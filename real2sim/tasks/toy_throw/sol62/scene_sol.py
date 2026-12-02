"""The simulated pick-cube scene, batched over envs: BG2 robot at the yaml start pose on the grey table with a block (with a hole).

Built on the same env config as the policy evaluations (build_env_cfg in real2sim/common/env.py: table, lights,
wrist cameras, 15 Hz absolute joint-position control), with the rod replaced by the cube and the head camera added.
Import only after the Isaac Sim app is launched.

What you get:
  reset(cube_xy_yaw)       robot to the yaml start, cube to the given (x, y, yaw) per env, settle, return cube pose
  state22() / action16()   observation.state and action in the real datasets' layout
  wrist_images()           {camera key: (N, 424, 240, 3) uint8}, head_image() (N, 376, 672, 3)
  set_arm_targets / set_gripper_targets / step()
  cube_pose_env(), cube_lift(), gripper_joint1(side), table_top_z
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, so `import real2sim...` works
import dataclasses
import math
import json
import os
import sys

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

from real2sim.common.env import SceneVariation, build_env_cfg      # noqa: E402  shared scene config
from real2sim.common.joint_layout import STATE_JOINTS                      # noqa: E402  the 19 state joints, real order
from real2sim.common.cameras import WRIST_CAMERAS, HEAD_CAMERA, add_head_camera, rod_rot_with_yaw, to_xyzw  # noqa: E402

from real2sim.common.collect_config import BoardConfig, CubeConfig, SceneConfig
from real2sim.assets.objects.hole_block import HoleBlockCfg

_REAL_GRIPPER = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "assets", "real_gripper")
REAL_GRIPPER_USD = {"bg2_pads": os.path.join(_REAL_GRIPPER, "FFW_BG2_rev1_pads.usda"),   # make_pad_layer.py
                    "sg2": os.path.join(_REAL_GRIPPER, "FFW_SG2_rigid_mimic.usda"),
                    "sg2_pads": os.path.join(_REAL_GRIPPER, "FFW_SG2_rev1_pads.usda"),
                    "sg2_cad": os.path.join(_REAL_GRIPPER, "cad", "FFW_SG2_cad_gripper.usda")}   # cad/make_cad_layer.py
# BG2 prim paths (as in sim_cameras.py) -> SG2: the articulation is ffw_sg2_follower and the links sit directly under it
SG2_PATHS = (("/Robot/ffw_bg2_follower/left_arm/", "/Robot/ffw_sg2_follower/"),
             ("/Robot/ffw_bg2_follower/right_arm/", "/Robot/ffw_sg2_follower/"),
             ("/Robot/ffw_bg2_follower/head/", "/Robot/ffw_sg2_follower/"))
STATE_DIM = 22  # 19 joints + linear_x, linear_y, angular_z (always zero)
ACTION_JOINTS = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
                 + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"])


def sg2_path(path):
    for bg2, sg2 in SG2_PATHS:
        path = path.replace(bg2, sg2)
    return path


def use_sg2(env_cfg, scene: SceneConfig):
    """Swap the env's BG2 for the real robot's model, FFW_SG2 (ffw_sg2_follower), keeping everything the BG2 env sets
    up: the yaml start pose, rigid mimic gripper (only joint1 driven), gripper armature, gravity off and a fixed base
    (the SG2 stands on its swerve wheels, which stay at 0). Arms, grippers, head and lift share joint names and gains with
    BG2; the SG2 arm column sits 2.5 cm further back on the base (analysis/probe_usd_layout.py)."""
    from cyclo_lab.assets.robots.FFW_SG2 import FFW_SG2_CFG, SG2_SWERVE_STEERING_JOINTS, SG2_SWERVE_WHEEL_JOINTS
    bg2 = env_cfg.scene.robot
    spawn = FFW_SG2_CFG.spawn.replace(
        usd_path=REAL_GRIPPER_USD["sg2_cad" if scene.cad_gripper else "sg2_pads" if scene.rev1_pads else "sg2"],
        rigid_props=FFW_SG2_CFG.spawn.rigid_props.replace(disable_gravity=bg2.spawn.rigid_props.disable_gravity),
        articulation_props=FFW_SG2_CFG.spawn.articulation_props.replace(fix_root_link=True),
        activate_contact_sensors=bg2.spawn.activate_contact_sensors)
    joint_pos = {**bg2.init_state.joint_pos, **dict.fromkeys(SG2_SWERVE_STEERING_JOINTS + SG2_SWERVE_WHEEL_JOINTS, 0.0)}
    # cyclo_lab 3.x calls the mimic finger joints' group gripper_passive; ours (from the BG2 env) is gripper_slave, and
    # a joint may be in one group only
    actuators = {**{k: v for k, v in FFW_SG2_CFG.actuators.items() if k != "gripper_passive"},
                 **{n: bg2.actuators[n] for n in ("gripper_master", "gripper_slave")}}
    if scene.cad_gripper:   # the CAD layer adds the outer bars' mimic joints 5/6 (real_gripper/cad/make_cad_layer.py)
        actuators["gripper_slave"] = actuators["gripper_slave"].replace(
            joint_names_expr=["gripper_l_joint[2-6]", "gripper_r_joint[2-6]"])
    env_cfg.scene.robot = FFW_SG2_CFG.replace(prim_path=bg2.prim_path, spawn=spawn, actuators=actuators,
                                              init_state=bg2.init_state.replace(joint_pos=joint_pos))
    for name in ("left_wrist_cam", "right_wrist_cam"):
        cam = getattr(env_cfg.scene, name)
        cam.prim_path = sg2_path(cam.prim_path)


def cube_cfg(cube: CubeConfig) -> RigidObjectCfg:
    """The block as a rigid object: mesh with the hole (hole_block.py), convex-hull collision, physics material."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/PinkCube",
        spawn=HoleBlockCfg(
            size=tuple(cube.size),
            hole_radius=cube.hole_radius,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=cube.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=cube.friction, dynamic_friction=cube.friction, friction_combine_mode="max",
                compliant_contact_stiffness=cube.compliance[0] if cube.compliance else 0.0,
                compliant_contact_damping=cube.compliance[1] if cube.compliance else 0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(cube.color)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.3, cube.spawn_z), rot=(0.0, 0.0, 0.0, 1.0)),  # (x, y, z, w)
    )


def board_cfgs(board: BoardConfig) -> dict:
    """The far-edge foam board as static cuboids: the board itself (with collision, so a block cannot pass through it)
    and visual-only tape: a border along the bottom of its robot-facing face, a white strip lying on the table along its
    bottom edge, and two small white patches folded over the table's left and right edges in front of it, as in the real head
    camera. The board pivots about its bottom edge by lean_deg, top away from the robot."""
    th = math.radians(board.lean_deg)
    rot = to_xyzw((math.cos(th / 2), 0.0, math.sin(th / 2), 0.0))   # about +y: the board's up axis tilts toward +x
    h, t, L, w = board.height, board.thickness, board.length, board.tape_width
    x0, z0 = board.edge_x - t / 2, board.base_z           # bottom-edge centre line

    def world(dx, dz):
        """Board-frame offset (x through the board, z up the board, from the bottom-edge centre) to world x, z."""
        return x0 + dx * math.cos(th) + dz * math.sin(th), z0 - dx * math.sin(th) + dz * math.cos(th)

    def cuboid(size, color, x, z, y=board.center_y, r=rot, collide=False):
        return AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Board" + ("" if collide else f"Tape{len(cfgs)}"),
            spawn=sim_utils.CuboidCfg(
                size=size, collision_props=sim_utils.CollisionPropertiesCfg() if collide else None,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color), roughness=0.9)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, z), rot=r))

    cfgs = {}
    cfgs["board"] = cuboid((t, L, h), board.face_color, *world(0.0, h / 2), collide=True)
    if not board.tapes:
        return cfgs
    tape_dx = -(t / 2 + 0.001)                             # 2 mm tape layer on the robot-facing face
    cfgs[f"board_tape_{len(cfgs)}"] = cuboid((0.002, L, w), board.bottom_tape_color, *world(tape_dx, w / 2))
    flat, zt = (0.0, 0.0, 0.0, 1.0), z0 + 0.003           # tape on the table: 3 mm thick, clear of the cloth mesh
    wt = board.table_tape_width
    cfgs[f"board_tape_{len(cfgs)}"] = cuboid((wt, L, 0.003), board.table_tape_color, board.edge_x - t - wt / 2, zt, r=flat)
    px, lift = board.edge_x - t - board.patch_gap, 0.0025   # patch x; tape centre 2.5 mm off the cloth surface
    for sgn in (1, -1):                                    # left (+y) and right (-y) table edges
        pts = [(sgn * y, z) for y, z in board.patch_profile]
        for (y0, za), (y1, zb) in zip(pts[:-1], pts[1:]):  # one flat tape segment per profile step, folding over
            phi = math.atan2(zb - za, y1 - y0)
            if math.cos(phi) < 0:                          # same line, but keep the segment's normal pointing up
                phi -= math.pi
            seg = math.hypot(y1 - y0, zb - za) + 0.003     # overlap the neighbours so the bends have no gaps
            ny, nz = -math.sin(phi), math.cos(phi)
            cfgs[f"board_tape_{len(cfgs)}"] = cuboid(
                (board.patch_width, seg, 0.002), board.table_tape_color, px, (za + zb) / 2 + lift * nz,
                y=(y0 + y1) / 2 + lift * ny, r=to_xyzw((math.cos(phi / 2), math.sin(phi / 2), 0.0, 0.0)))
    return cfgs


def raise_table_and_board(env_cfg, table_raise, board: BoardConfig | None):
    """Raise the env's table by table_raise (m) and add the far-edge board (raised with it), for env configs built
    outside PickCubeScene (the rod-pick env); PickCubeScene does the same for its own scenes."""
    if table_raise:
        table = env_cfg.scene.table
        x, y, z = table.init_state.pos
        env_cfg.scene.table = table.replace(init_state=table.init_state.replace(pos=(x, y, z + table_raise)))
        if board is not None:
            board = dataclasses.replace(board, base_z=board.base_z + table_raise,
                                        patch_profile=tuple((py, pz + table_raise) for py, pz in board.patch_profile))
    if board is not None:
        for name, c in board_cfgs(board).items():
            setattr(env_cfg.scene, name, c)


class PickCubeScene:
    def __init__(self, num_envs, device, cube: CubeConfig = CubeConfig(), scene: SceneConfig = SceneConfig(),
                 task="Cyclo-Reach-FFW-BG2-v0", cfg_hook=None):
        """cfg_hook: optional callable(env_cfg) applied just before the env is built (e.g. to add an extra camera)."""
        calib = None
        if scene.wrist_calib:   # per-camera mount corrections fitted from the real recordings
            calib = {f"{side}_wrist_cam": json.load(open(os.path.join(scene.wrist_calib, f"{side}.json")))
                     for side in ("left", "right")}
        env_cfg = build_env_cfg(num_envs, device, wrist_rot90=scene.wrist_rot90, wrist_yaw_deg=scene.wrist_yaw_deg,
                                gripper_armature=scene.gripper_armature, task=task, env_spacing=scene.env_spacing,
                                wrist_calib=calib, real_dynamics=scene.real_dynamics,
                                variation=SceneVariation(light_scale=scene.light_scale))
        env_cfg.scene.rod = None
        if scene.robot == "sg2":
            use_sg2(env_cfg, scene)
        elif scene.rev1_pads:   # the real gripper's fingertip pads (real_gripper/make_pad_layer.py)
            robot = env_cfg.scene.robot
            env_cfg.scene.robot = robot.replace(spawn=robot.spawn.replace(usd_path=REAL_GRIPPER_USD["bg2_pads"]))
        board = scene.board
        if scene.table_raise:  # table, board/tape and the block's drop height up together
            dz, table = scene.table_raise, env_cfg.scene.table
            x, y, z = table.init_state.pos
            env_cfg.scene.table = table.replace(init_state=table.init_state.replace(pos=(x, y, z + dz)))
            cube = dataclasses.replace(cube, spawn_z=cube.spawn_z + dz)
            if board is not None:
                board = dataclasses.replace(board, base_z=board.base_z + dz,
                                            patch_profile=tuple((py, pz + dz) for py, pz in board.patch_profile))
        env_cfg.scene.cube = cube_cfg(cube)
        if board is not None:
            for name, c in board_cfgs(board).items():
                setattr(env_cfg.scene, name, c)
        if scene.real_look:     # the measured real table and board from the look file (physics; the look draws the top)
            from real2sim.common.real_table import apply_real_table, load_spec
            table_spec = load_spec(scene.real_look)
            if table_spec:
                apply_real_table(env_cfg, table_spec)
        if scene.head_camera:
            add_head_camera(env_cfg.scene, calib=json.load(open(scene.head_calib)) if scene.head_calib else None)
            if scene.robot == "sg2":
                env_cfg.scene.head_cam.prim_path = sg2_path(env_cfg.scene.head_cam.prim_path)
        if cfg_hook is not None:
            cfg_hook(env_cfg)
        self.cfg, self.cube_cfg, self.scene_cfg = env_cfg, cube, scene
        self.env = gym.make(task, cfg=env_cfg)
        self.unwrapped = self.env.unwrapped
        self.num_envs, self.device = self.unwrapped.num_envs, self.unwrapped.device
        self.robot, self.cube = self.unwrapped.scene["robot"], self.unwrapped.scene["cube"]
        self.origins = self.unwrapped.scene.env_origins
        r = self.robot
        self.state_ids = r.find_joints(STATE_JOINTS, preserve_order=True)[0]
        self.action_ids = r.find_joints(ACTION_JOINTS, preserve_order=True)[0]
        self.arm_ids = {s: r.find_joints([f"arm_{s}_joint{i + 1}" for i in range(7)], preserve_order=True)[0]
                        for s in ("l", "r")}
        self.grip_ids = {s: r.find_joints([f"gripper_{s}_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
                         for s in ("l", "r")}
        am = self.unwrapped.action_manager
        self.terms = list(am.active_terms)
        self.term_joint_ids = {n: am.get_term(n)._joint_ids for n in self.terms}
        self.cube_rot0 = tuple(env_cfg.scene.cube.init_state.rot)
        self.targets = r.data.default_joint_pos.torch.clone()   # the full joint-target vector sent every tick
        self.exec_offset = None   # (N, J) added to the targets only when sent (dr2 motion noise); action16() stays clean
        self.cube_z0 = torch.zeros(self.num_envs, device=self.device)
        self.table_top_z = None
        # domain randomization (each None = nominal): backdrop, table look, lights, cameras, block look; dr_info[i] describes
        # env i's episode
        paths = self.unwrapped.scene.env_prim_paths
        self.randomizers = {}
        if scene.surroundings is not None:
            from real2sim.assets.surroundings.backdrop import Backdrop
            self.randomizers["backdrop"] = Backdrop(paths, scene.surroundings, self.device)
        if scene.table_rand is not None or scene.light_rand is not None:
            from real2sim.common.randomization.scene_rand import LightRandomizer, TableRandomizer
            if scene.table_rand is not None:
                self.randomizers["table"] = TableRandomizer(paths, self.origins, scene.table_rand, self.device)
            if scene.light_rand is not None:
                self.randomizers["lights"] = LightRandomizer(paths, scene.light_rand, self.device)
        if scene.camera_rand is not None:
            from real2sim.common.randomization.scene_rand import CameraRandomizer
            cams = {c["name"]: (getattr(env_cfg.scene, c["name"]).prim_path, "wrist") for c in WRIST_CAMERAS.values()}
            if scene.head_camera:
                cams[HEAD_CAMERA["name"]] = (env_cfg.scene.head_cam.prim_path, "head")
            self.randomizers["cameras"] = CameraRandomizer(paths, cams, scene.camera_rand, self.device)
        if scene.cube_rand is not None:
            from real2sim.common.randomization.scene_rand import CubeLookRandomizer
            self.randomizers["cube"] = CubeLookRandomizer(paths, cube.color, scene.cube_rand, self.device)
        self.dr_info = [{} for _ in range(self.num_envs)]
        self.real_look = None
        if scene.real_look:     # lights, materials, lens, mounts, lab room fitted to the real frames + image pipeline
            from real2sim.common.real_look import RealLook
            self.real_look = RealLook(paths, scene.real_look, self.device)
        self.env.reset()
        self._warmup_textures()
        if self.real_look is not None:      # the look's textures and lights need frames to load and settle
            for _ in range(30):
                self.unwrapped.sim.render()

    def _warmup_textures(self, ticks=4):
        """Show every texture material once, spread over the envs, so the renderer has loaded them all before the first
        recorded frame (a texture shown for the first time can take a few frames to appear)."""
        warm = [r for r in self.randomizers.values() if hasattr(r, "warmup_items")]
        rounds = max([-(-r.warmup_items() // self.num_envs) for r in warm], default=0)
        for k in range(rounds):
            for r in warm:
                for i in range(self.num_envs):
                    item = k * self.num_envs + i
                    if item < r.warmup_items():
                        r.warmup(item, i)
            for _ in range(ticks):
                self.step()

    # ------------------------------------------------------------------ reset
    def reset(self, cube_xy_yaw, generator=None, joint_offsets=None):
        """cube_xy_yaw (N, 3): x, y (env frame, m), yaw (deg). Robot to the yaml start (default joint positions) plus
        joint_offsets (N, J) if given (dr2 start-pose / gripper-open randomization), cube dropped at spawn_z, new
        randomized looks per env if any (described in self.dr_info), settle. Clears exec_offset.
        Returns the settled cube position (N, 3, world) and orientation (N, 4)."""
        n, dev = self.num_envs, self.device
        for name, r in self.randomizers.items():
            for i, info in enumerate(r.randomize(range(n), generator)):
                self.dr_info[i][name] = info
        q = self.robot.data.default_joint_pos.torch.clone()
        if joint_offsets is not None:
            q = q + joint_offsets
        self.exec_offset = None
        self.robot.write_joint_position_to_sim_index(position=q)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.targets = q.clone()
        for term in self.terms:              # delayed actions (real_dynamics): drop the last episode's queued targets
            t = self.unwrapped.action_manager.get_term(term)
            if hasattr(t, "flush"):
                t.flush()
        pose = torch.zeros(n, 7, device=dev)
        pose[:, 0] = cube_xy_yaw[:, 0] + self.origins[:, 0]
        pose[:, 1] = cube_xy_yaw[:, 1] + self.origins[:, 1]
        pose[:, 2] = self.cube_cfg.spawn_z + self.origins[:, 2]
        pose[:, 3:] = torch.tensor([rod_rot_with_yaw(self.cube_rot0, float(y)) for y in cube_xy_yaw[:, 2]], device=dev)
        ids = torch.arange(n, device=dev)
        self.cube.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids)
        for _ in range(self.scene_cfg.settle_ticks):
            self.step()
        self.cube_z0 = self.cube.data.root_pos_w.torch[:, 2].clone()
        self.table_top_z = float((self.cube_z0 - self.origins[:, 2]).mean()) - self.cube_cfg.size[2] / 2
        return self.cube.data.root_pos_w.torch.clone(), self.cube.data.root_quat_w.torch.clone()

    # ------------------------------------------------------------------ observations
    def state22(self):
        q = self.robot.data.joint_pos.torch[:, self.state_ids]
        return torch.cat([q, torch.zeros(self.num_envs, STATE_DIM - q.shape[1], device=self.device)], -1)

    def action16(self):
        """The joint targets sent this tick, in the real datasets' action layout."""
        return self.targets[:, self.action_ids]

    def wrist_images(self):
        """{policy key: (N, H, W, 3) uint8}, turned to portrait like the real wrist videos; with a real look, after
        that camera's lens distortion and colour response."""
        out = {key: torch.rot90(self.unwrapped.scene[cam["name"]].data.output["rgb"].torch[..., :3],
                                k=self.scene_cfg.wrist_rot90, dims=(1, 2)) for key, cam in WRIST_CAMERAS.items()}
        if self.real_look is not None:
            out = {key: self.real_look.image(WRIST_CAMERAS[key]["name"], img) for key, img in out.items()}
        return out

    def head_image(self):
        img = self.unwrapped.scene[HEAD_CAMERA["name"]].data.output["rgb"].torch[..., :3]
        return self.real_look.image(HEAD_CAMERA["name"], img) if self.real_look is not None else img

    def cube_pose_env(self):
        """(N, 7) block position in the env frame and orientation (x, y, z, w)."""
        return torch.cat([self.cube.data.root_pos_w.torch - self.origins, self.cube.data.root_quat_w.torch], -1)

    def cube_lift(self):
        return self.cube.data.root_pos_w.torch[:, 2] - self.cube_z0

    def shoulder_pos_env(self, side):
        """(N, 3) position of the arm's shoulder (arm_<side>_link2) in the env frame; fixed while the base stands still."""
        bid = self.robot.find_bodies(f"arm_{side}_link2")[0][0]
        return self.robot.data.body_pos_w.torch[:, bid] - self.origins

    def gripper_joint1(self, side):
        return self.robot.data.joint_pos.torch[:, self.grip_ids[side][0]]

    # ------------------------------------------------------------------ control
    def set_arm_targets(self, side, q7):
        self.targets[:, self.arm_ids[side]] = q7

    def set_gripper_targets(self, side, value):
        """value (N,): applied to all four finger joints (they mimic joint1 on the real robot)."""
        self.targets[:, self.grip_ids[side]] = value[:, None]

    def set_arm_exec_offset(self, side, off7):
        """(N, 7) push added to this arm's targets when they are sent (not recorded); None clears it."""
        if off7 is None:
            self.exec_offset = None
            return
        if self.exec_offset is None:
            self.exec_offset = torch.zeros_like(self.targets)
        self.exec_offset[:, self.arm_ids[side]] = off7

    def set_next_targets(self, next_targets):
        """Real-robot deployment: the next control step's targets (same layout as self.targets), so the physics steps
        of the coming step move linearly from this step's targets toward them (the robot interpolates its 15 Hz
        actions to 100 Hz). None = hold each step's targets. Needs the delayed action terms (real_dynamics)."""
        am = self.unwrapped.action_manager
        for n in self.terms:
            term = am.get_term(n)
            if hasattr(term, "interp_next"):
                term.interp_next = None if next_targets is None else next_targets[:, self.term_joint_ids[n]]

    def step(self):
        sent = self.targets if self.exec_offset is None else self.targets + self.exec_offset
        action = torch.cat([sent[:, self.term_joint_ids[n]] for n in self.terms], -1)
        self.env.step(action)
