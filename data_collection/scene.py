"""The simulated pick-cube scene, batched over envs: BG2 robot at the yaml start pose on the grey table with a block (with a hole).

Built on the same env config as the policy evaluations (scripts/scripts/lib/dsrl_env.build_env_cfg: table, lights,
wrist cameras, 15 Hz absolute joint-position control), with the rod replaced by the cube and the head camera added.
Import only after the Isaac Sim app is launched.

What you get:
  reset(cube_xy_yaw)       robot to the yaml start, cube to the given (x, y, yaw) per env, settle, return cube pose
  state22() / action16()   observation.state and action in the real datasets' layout
  wrist_images()           {camera key: (N, 424, 240, 3) uint8}, head_image() (N, 376, 672, 3)
  set_arm_targets / set_gripper_targets / step()
  cube_pose_env(), cube_lift(), gripper_joint1(side), table_top_z
"""
import math
import os
import sys

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts", "scripts", "lib"))
from dsrl_env import build_env_cfg                      # noqa: E402  shared scene config
from dsrl_policy import STATE_JOINTS                    # noqa: E402  the 19 state joints, real order
from sim_cameras import WRIST_CAMERAS, HEAD_CAMERA, add_head_camera, rod_rot_with_yaw  # noqa: E402

from collect_config import BoardConfig, CubeConfig, SceneConfig
from hole_block import HoleBlockCfg

STATE_DIM = 22  # 19 joints + linear_x, linear_y, angular_z (always zero)
ACTION_JOINTS = ([f"arm_l_joint{i + 1}" for i in range(7)] + ["gripper_l_joint1"]
                 + [f"arm_r_joint{i + 1}" for i in range(7)] + ["gripper_r_joint1"])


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
                static_friction=cube.friction, dynamic_friction=cube.friction, friction_combine_mode="max"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(cube.color)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.3, cube.spawn_z), rot=(1.0, 0.0, 0.0, 0.0)),
    )


def board_cfgs(board: BoardConfig) -> dict:
    """The far-edge foam board as static cuboids: the board itself (with collision, so a block cannot pass through it)
    and visual-only tape strips on its robot-facing face: white side borders, and a bottom border plus a strip lying on
    the table along the bottom edge in bottom_tape_color (the top edge has no strip: face colour to the top). The board pivots about its bottom edge by lean_deg, top away from the robot."""
    th = math.radians(board.lean_deg)
    rot = (math.cos(th / 2), 0.0, math.sin(th / 2), 0.0)   # about +y: the board's up axis tilts toward +x
    h, t, L, w = board.height, board.thickness, board.length, board.tape_width
    x0, z0 = board.edge_x - t / 2, board.base_z           # bottom-edge centre line

    def world(dx, dz):
        """Board-frame offset (x through the board, z up the board, from the bottom-edge centre) to world x, z."""
        return x0 + dx * math.cos(th) + dz * math.sin(th), z0 - dx * math.sin(th) + dz * math.cos(th)

    def cuboid(size, color, x, z, y=0.0, r=rot, collide=False):
        return AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Board" + ("" if collide else f"Tape{len(cfgs)}"),
            spawn=sim_utils.CuboidCfg(
                size=size, collision_props=sim_utils.CollisionPropertiesCfg() if collide else None,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color), roughness=0.9)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, z), rot=r))

    cfgs = {}
    cfgs["board"] = cuboid((t, L, h), board.face_color, *world(0.0, h / 2), collide=True)
    tape_dx = -(t / 2 + 0.001)                             # 2 mm tape layer on the robot-facing face
    cfgs[f"board_tape_{len(cfgs)}"] = cuboid((0.002, L, w), board.bottom_tape_color, *world(tape_dx, w / 2))  # bottom
    for y in (L / 2 - w / 2, -(L / 2 - w / 2)):            # side borders
        cfgs[f"board_tape_{len(cfgs)}"] = cuboid((0.002, w, h), board.tape_color, *world(tape_dx, h / 2), y=y)
    cfgs[f"board_tape_{len(cfgs)}"] = cuboid((w, L, 0.002), board.bottom_tape_color, board.edge_x - t - w / 2, z0 + 0.001,
                                             r=(1.0, 0.0, 0.0, 0.0))   # flat on the table, holding the bottom edge
    return cfgs


class PickCubeScene:
    def __init__(self, num_envs, device, cube: CubeConfig = CubeConfig(), scene: SceneConfig = SceneConfig(),
                 task="Cyclo-Reach-FFW-BG2-v0", cfg_hook=None):
        """cfg_hook: optional callable(env_cfg) applied just before the env is built (e.g. to add an extra camera)."""
        env_cfg = build_env_cfg(num_envs, device, wrist_rot90=scene.wrist_rot90, wrist_yaw_deg=scene.wrist_yaw_deg,
                                gripper_armature=scene.gripper_armature, task=task, env_spacing=scene.env_spacing)
        env_cfg.scene.rod = None
        env_cfg.scene.cube = cube_cfg(cube)
        if scene.board is not None:
            for name, c in board_cfgs(scene.board).items():
                setattr(env_cfg.scene, name, c)
        if scene.head_camera:
            add_head_camera(env_cfg.scene)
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
        self.targets = r.data.default_joint_pos.clone()   # the full joint-target vector sent every tick
        self.cube_z0 = torch.zeros(self.num_envs, device=self.device)
        self.table_top_z = None
        self.env.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, cube_xy_yaw):
        """cube_xy_yaw (N, 3): x, y (env frame, m), yaw (deg). Robot to the yaml start (default joint positions),
        cube dropped at spawn_z, settle. Returns the settled cube position (N, 3, world) and orientation (N, 4)."""
        n, dev = self.num_envs, self.device
        q = self.robot.data.default_joint_pos.clone()
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.targets = q.clone()
        pose = torch.zeros(n, 7, device=dev)
        pose[:, 0] = cube_xy_yaw[:, 0] + self.origins[:, 0]
        pose[:, 1] = cube_xy_yaw[:, 1] + self.origins[:, 1]
        pose[:, 2] = self.cube_cfg.spawn_z + self.origins[:, 2]
        pose[:, 3:] = torch.tensor([rod_rot_with_yaw(self.cube_rot0, float(y)) for y in cube_xy_yaw[:, 2]], device=dev)
        ids = torch.arange(n, device=dev)
        self.cube.write_root_pose_to_sim(pose, env_ids=ids)
        self.cube.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
        for _ in range(self.scene_cfg.settle_ticks):
            self.step()
        self.cube_z0 = self.cube.data.root_pos_w[:, 2].clone()
        self.table_top_z = float((self.cube_z0 - self.origins[:, 2]).mean()) - self.cube_cfg.size[2] / 2
        return self.cube.data.root_pos_w.clone(), self.cube.data.root_quat_w.clone()

    # ------------------------------------------------------------------ observations
    def state22(self):
        q = self.robot.data.joint_pos[:, self.state_ids]
        return torch.cat([q, torch.zeros(self.num_envs, STATE_DIM - q.shape[1], device=self.device)], -1)

    def action16(self):
        """The joint targets sent this tick, in the real datasets' action layout."""
        return self.targets[:, self.action_ids]

    def wrist_images(self):
        return {key: torch.rot90(self.unwrapped.scene[cam["name"]].data.output["rgb"][..., :3],
                                 k=self.scene_cfg.wrist_rot90, dims=(1, 2)) for key, cam in WRIST_CAMERAS.items()}

    def head_image(self):
        return self.unwrapped.scene[HEAD_CAMERA["name"]].data.output["rgb"][..., :3]

    def cube_pose_env(self):
        return torch.cat([self.cube.data.root_pos_w - self.origins, self.cube.data.root_quat_w], -1)

    def cube_lift(self):
        return self.cube.data.root_pos_w[:, 2] - self.cube_z0

    def shoulder_pos_env(self, side):
        """(N, 3) position of the arm's shoulder (arm_<side>_link2) in the env frame; fixed while the base stands still."""
        bid = self.robot.find_bodies(f"arm_{side}_link2")[0][0]
        return self.robot.data.body_pos_w[:, bid] - self.origins

    def gripper_joint1(self, side):
        return self.robot.data.joint_pos[:, self.grip_ids[side][0]]

    # ------------------------------------------------------------------ control
    def set_arm_targets(self, side, q7):
        self.targets[:, self.arm_ids[side]] = q7

    def set_gripper_targets(self, side, value):
        """value (N,): applied to all four finger joints (they mimic joint1 on the real robot)."""
        self.targets[:, self.grip_ids[side]] = value[:, None]

    def step(self):
        action = torch.cat([self.targets[:, self.term_joint_ids[n]] for n in self.terms], -1)
        self.env.step(action)
