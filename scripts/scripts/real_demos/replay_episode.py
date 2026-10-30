"""Replay a recorded ROBOTIS FFW SG2 teleop episode in the Cyclo Lab FFW_BG2 tabletop scene.

Input is a .npz with the joint states and leader commands extracted from the episode's .mcap
(js_t/js_q/js_names, left_t/left_q/left_names, right_t/right_q/right_names). The robot starts at the episode's
first joint state, then the arms and grippers track the recorded joint positions (--source joint_states, default)
or the leader arm commands (--source leader) open loop; head and lift hold their start values.

The rod stays at the env default unless --place_rod_at_grasp: the rod's place on the real table is not recorded,
so that option replays once without it, finds where the left gripper closes, and puts the rod there.
Cameras match scripts/scripts/rollout/rollout_diffusion_policy.py. Saves scene, head and wrist videos at the episode's
30 fps. Runs headless.
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay a recorded FFW SG2 episode in the FFW_BG2 scene.")
parser.add_argument("--episode", type=str, required=True, help="Episode .npz (see module docstring).")
parser.add_argument("--task", type=str, default="Cyclo-Reach-FFW-BG2-v0", help="Name of the task.")
parser.add_argument("--fps", type=float, default=30.0, help="Replay and video rate (Hz).")
parser.add_argument(
    "--source",
    choices=["joint_states", "leader"],
    default="joint_states",
    help="Joint targets to replay: the robot's recorded joint positions (/joint_states) or the leader arm commands.",
)
parser.add_argument(
    "--place_rod_at_grasp",
    action="store_true",
    help="Move the rod to where the left gripper closes (found in a first pass). Off: the rod stays at the env default.",
)
parser.add_argument(
    "--rod_pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
    help="Put the rod at this position (m, env frame) instead of the env default.",
)
parser.add_argument(
    "--mimic_gripper",
    action="store_true",
    help="Use FFW_BG2.usd, whose gripper finger joints mimic joint1 like the real linkage, instead of the env's"
    " FFW_BG2_without_mimic.usd (finger joints 2-4 as separate soft drives).",
)
parser.add_argument(
    "--kinematic",
    action="store_true",
    help="Set the replayed joints to the recorded positions every step (joint state written directly) instead of"
    " tracking them with the joint drives. Only with --source joint_states.",
)
parser.add_argument(
    "--rigid_mimic",
    action="store_true",
    help="Like --mimic_gripper, but with FFW_BG2_rigid_mimic.usda, whose finger mimic joints are hard constraints"
    " instead of FFW_BG2.usd's soft ones (see scripts/scripts/usd/make_rigid_mimic_usd.py).",
)
parser.add_argument(
    "--stiff_fingers",
    action="store_true",
    help="Give gripper finger joints 2-4 the same drive as joint1 (FFW_BG2.py's gripper_master) instead of their soft"
    " gripper_slave drive, so both fingers press when closing on an object.",
)
parser.add_argument(
    "--joint1_drive_only",
    action="store_true",
    help="With --mimic_gripper/--rigid_mimic: no drive on gripper finger joints 2-4, so only joint1 is motorized"
    " and the others follow it through the mimic constraints, like the real one-motor linkage.",
)
parser.add_argument(
    "--no_finger_self_collision",
    action="store_true",
    help="With --rigid_mimic: use FFW_BG2_rigid_mimic_no_finger_collision.usda, where the 4 finger links of each"
    " gripper do not collide with each other (see scripts/scripts/usd/make_rigid_mimic_usd.py).",
)
parser.add_argument(
    "--gripper_max", type=float, default=None,
    help="Clamp the gripper command to at most this value (the finger joint upper limit is 1.10 rad).",
)
parser.add_argument(
    "--rod_radius", type=float, default=None,
    help="Rod radius (m) instead of the env's. Set the rod's z with --rod_pos to match (table top 0.7256 + radius *"
    " cos(pi/32)).",
)
parser.add_argument("--grip_threshold", type=float, default=0.5, help="Left gripper value that counts as closed.")
parser.add_argument(
    "--grasp_offset_y",
    type=float,
    default=0.225,
    help="Rod center is this far toward the robot's right of the left grasp point (m); the real gripper grasps the"
    " rod about a quarter of its length from the left end.",
)
parser.add_argument("--max_s", type=float, default=None, help="Stop after this many seconds (e.g. for a quick render).")
parser.add_argument("--video_dir", type=str, default="logs/replay_episode", help="Directory to save the videos in.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import math
import os

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.math import quat_apply
from pxr import Usd, UsdGeom
from isaaclab_tasks.utils import parse_env_cfg

import cyclo_lab  # noqa: F401
from cyclo_lab.assets.robots.FFW_BG2 import FFW_BG2_CFG

ROBOT_PRIM = "{ENV_REGEX_NS}/Robot/ffw_bg2_follower"


def stiffen_finger_drives(robot_cfg):
    """Replace the soft gripper_slave drive (finger joints 2-4) with gripper_master's gains (joint1)."""
    master, slave = robot_cfg.actuators["gripper_master"], robot_cfg.actuators["gripper_slave"]
    # a new dict, so the shared FFW_BG2 config objects are not modified
    robot_cfg.actuators = {**robot_cfg.actuators, "gripper_slave": slave.replace(
        stiffness=master.stiffness, damping=master.damping,
        effort_limit_sim=master.effort_limit_sim, velocity_limit_sim=master.velocity_limit_sim)}


def remove_finger_drives(robot_cfg):
    """No drive on finger joints 2-4 (gripper_slave): they move only through their mimic joints."""
    slave = robot_cfg.actuators["gripper_slave"]
    robot_cfg.actuators = {**robot_cfg.actuators, "gripper_slave": slave.replace(stiffness=0.0, damping=0.0)}


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


# Wrist cameras as in rollout_diffusion_policy.py's defaults: URDF mount, landscape 87 deg render rotated to portrait
# 424x240 with the gripper at the bottom (rot90 k=1), turned 4.5 deg toward the gripper.
WRIST_YAW_DEG = 0.0   # exactly the ROBOTIS URDF mount (2026-10-30)
_yaw = math.radians(-WRIST_YAW_DEG) / 2
WRIST_CAM_OFFSET = CameraCfg.OffsetCfg(
    pos=(0.0, 0.0, 0.0),
    rot=_quat_mul((math.cos(_yaw), 0.0, 0.0, math.sin(_yaw)), (0.5, 0.5, -0.5, -0.5)),
    convention="opengl",
)
WRIST_CAMERAS = {
    "left_wrist_cam": f"{ROBOT_PRIM}/left_arm/arm_l_link7/camera_l_bottom_screw_frame/camera_l_link/left_wrist_cam",
    "right_wrist_cam": f"{ROBOT_PRIM}/right_arm/arm_r_link7/camera_r_bottom_screw_frame/camera_r_link/right_wrist_cam",
}
HEAD_CAMERA = CameraCfg(
    prim_path=f"{ROBOT_PRIM}/head/head_link2/head_cam",
    update_period=0.0,
    height=376,
    width=672,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=10.4, horizontal_aperture=20.955, focus_distance=400.0, clipping_range=(0.01, 100.0)
    ),
    offset=CameraCfg.OffsetCfg(pos=(0.058158, 0.03, -0.02164), rot=(0.5, 0.5, -0.5, -0.5), convention="opengl"),
)
ARM_JOINTS = {side: [f"arm_{side}_joint{i + 1}" for i in range(7)] for side in ("l", "r")}
HEAD_LIFT_JOINTS = ["head_joint1", "head_joint2", "lift_joint"]
# 32-sided rod lying along world Y with a flat face down (see the env's rod config)
ROD_QUAT = (0.706256, 0.706256, 0.034696, -0.034696)


def main():
    ep = np.load(args_cli.episode)
    js_names, js_start = list(ep["js_names"]), ep["js_q"][0]
    if args_cli.source == "leader":
        cmd_names = {"l": list(ep["left_names"]), "r": list(ep["right_names"])}
        cmd_t = {"l": ep["left_t"], "r": ep["right_t"]}
        cmd_q = {"l": ep["left_q"], "r": ep["right_q"]}
    else:
        # the same per-arm layout, taken from the recorded joint states
        cmd_names, cmd_t, cmd_q = {}, {}, {}
        for side in ("l", "r"):
            cmd_names[side] = ARM_JOINTS[side] + [f"gripper_{side}_joint1"]
            cmd_t[side] = ep["js_t"]
            cmd_q[side] = ep["js_q"][:, [js_names.index(n) for n in cmd_names[side]]]
    duration = min(cmd_t["l"][-1], cmd_t["r"][-1])
    if args_cli.max_s is not None:
        duration = min(duration, args_cli.max_s)
    num_steps = int(duration * args_cli.fps)

    def command(side, t):
        """Leader command for one arm at time t, linearly interpolated: dict joint name -> value."""
        return {n: float(np.interp(t, cmd_t[side], cmd_q[side][:, i])) for i, n in enumerate(cmd_names[side])}

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    # start from the episode's first joint state (head, lift, arms, grippers)
    # (head_joint1 is left to the env: its real value is past the USD limit, which a startup event raises)
    start = {n: float(v) for n, v in zip(js_names, js_start)
             if n.startswith(("arm_", "head_", "lift_")) and n != "head_joint1"}
    for side in ("l", "r"):
        start.update({f"gripper_{side}_joint{i + 1}": float(js_start[js_names.index(f"gripper_{side}_joint1")])
                      for i in range(4)})
    init_state = env_cfg.scene.robot.init_state
    if args_cli.mimic_gripper or args_cli.rigid_mimic:
        env_cfg.scene.robot = FFW_BG2_CFG.replace(prim_path=env_cfg.scene.robot.prim_path)
    if args_cli.rigid_mimic:
        usd = os.path.join(os.path.dirname(FFW_BG2_CFG.spawn.usd_path), "FFW_BG2_rigid_mimic.usda"
                           if not args_cli.no_finger_self_collision else "FFW_BG2_rigid_mimic_no_finger_collision.usda")
        env_cfg.scene.robot = env_cfg.scene.robot.replace(spawn=env_cfg.scene.robot.spawn.replace(usd_path=usd))
    if args_cli.stiff_fingers:
        stiffen_finger_drives(env_cfg.scene.robot)
    if args_cli.joint1_drive_only:
        remove_finger_drives(env_cfg.scene.robot)
    if args_cli.rod_radius is not None:
        env_cfg.scene.rod = env_cfg.scene.rod.replace(spawn=env_cfg.scene.rod.spawn.replace(radius=args_cli.rod_radius))
    env_cfg.scene.robot.init_state = init_state.replace(joint_pos={**init_state.joint_pos, **start})
    env_cfg.decimation = round(1.0 / (args_cli.fps * env_cfg.sim.dt))
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.episode_length_s = 1e6
    env_cfg.actions.lift_action = None
    if args_cli.source == "joint_states":
        # head and lift follow the recording too (the leader commands have none for them)
        env_cfg.actions.head_lift_action = JointPositionActionCfg(
            asset_name="robot", joint_names=HEAD_LIFT_JOINTS, scale=1.0, use_default_offset=False,
            preserve_order=True)
    for side in ("l", "r"):
        setattr(env_cfg.actions, f"arm_{side}_action", JointPositionActionCfg(
            asset_name="robot", joint_names=ARM_JOINTS[side], scale=1.0, use_default_offset=False,
            preserve_order=True))
        # one gripper value for all four finger joints (the env's gripper drives only joint1; 2-4 follow its mimic joints)
        setattr(env_cfg.actions, f"gripper_{side}_action", JointPositionActionCfg(
            asset_name="robot", joint_names=[f"gripper_{side}_joint[1-4]"], scale=1.0, use_default_offset=False))
    for name, prim_path in WRIST_CAMERAS.items():
        setattr(env_cfg.scene, name, CameraCfg(
            prim_path=prim_path,
            update_period=0.0,
            height=240,  # landscape render, rotated to portrait 424x240 below
            width=424,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=10.4, horizontal_aperture=19.738462, focus_distance=400.0, clipping_range=(0.01, 100.0)
            ),
            offset=WRIST_CAM_OFFSET,
        ))
    env_cfg.scene.head_cam = HEAD_CAMERA
    env_cfg.viewer.eye = (1.9, 1.3, 1.6)
    env_cfg.viewer.lookat = (0.45, 0.0, 0.85)
    env_cfg.viewer.resolution = (1280, 720)
    for term in vars(env_cfg.commands).values():
        if hasattr(term, "debug_vis"):
            term.debug_vis = False

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    unwrapped = env.unwrapped
    robot, rod = unwrapped.scene["robot"], unwrapped.scene["rod"]
    am = unwrapped.action_manager
    term_names = am.active_terms
    finger_ids = {side: robot.find_bodies([f"gripper_{side}_rh_p12_rn_l2", f"gripper_{side}_rh_p12_rn_r2"])[0]
                  for side in ("l", "r")}
    # left fingertip collision mesh vertices in their link frames, to log how low the fingertips get
    xform_cache = UsdGeom.XformCache()
    tip_points = {}
    for name in ("gripper_l_rh_p12_rn_l2", "gripper_l_rh_p12_rn_r2"):
        link = sim_utils.find_first_matching_prim(f"/World/envs/env_0/Robot/.*/{name}")
        mesh = next(c for c in Usd.PrimRange(link, Usd.TraverseInstanceProxies())
                    if c.GetTypeName() == "Mesh" and "/collisions/" in str(c.GetPath()))
        to_link = xform_cache.GetLocalToWorldTransform(mesh) * xform_cache.GetLocalToWorldTransform(link).GetInverse()
        tip_points[robot.find_bodies(name)[0][0]] = torch.tensor(
            [list(to_link.Transform(v)) for v in mesh.GetAttribute("points").Get()], device=unwrapped.device)

    def left_fingertip_min_z():
        """Lowest point of the left fingertips' collision meshes (env frame z)."""
        return min((quat_apply(robot.data.body_quat_w[0, b].expand(len(p), 4), p)[:, 2].min()
                    + robot.data.body_pos_w[0, b, 2] - unwrapped.scene.env_origins[0, 2]).item()
                   for b, p in tip_points.items())

    def left_fingertip_center_xy():
        """Center between the two left fingertip links (env frame x, y)."""
        return (robot.data.body_pos_w[0, list(tip_points)].mean(0) - unwrapped.scene.env_origins[0])[:2].tolist()

    def action_at(t):
        cmd = {**command("l", t), **command("r", t)}
        parts = []
        for name in term_names:
            side = name.split("_")[1]
            if name == "head_lift_action":
                parts.append([float(np.interp(t, ep["js_t"], ep["js_q"][:, js_names.index(j)])) for j in HEAD_LIFT_JOINTS])
            elif name.startswith("arm_"):
                parts.append([cmd[j] for j in ARM_JOINTS[side]])
            else:
                grip = cmd[f"gripper_{side}_joint1"]
                if args_cli.gripper_max is not None:
                    grip = min(grip, args_cli.gripper_max)
                parts.append([grip] * 4)
        return torch.tensor([sum(parts, [])], device=unwrapped.device)

    @torch.inference_mode()
    def place_rod(pos):
        origin = unwrapped.scene.env_origins[0]
        pose = torch.tensor([[*pos, *ROD_QUAT]], device=unwrapped.device)
        pose[:, :3] += origin
        rod.write_root_pose_to_sim(pose)
        rod.write_root_velocity_to_sim(torch.zeros(1, 6, device=unwrapped.device))

    def reset_to_start():
        # inside inference mode, like the steps: a reset outside it cannot update tensors the steps created
        with torch.inference_mode():
            env.reset()
            for _ in range(10):
                env.step(action_at(0.0))

    close_t = float(cmd_t["l"][np.argmax(cmd_q["l"][:, cmd_names["l"].index("gripper_l_joint1")] > args_cli.grip_threshold)])
    grasp = None
    rod_pos = tuple(env_cfg.scene.rod.init_state.pos)
    if args_cli.place_rod_at_grasp:
        # pass 1: rod out of the way, find where the left gripper goes down (its fingertips' lowest point; the
        # recorded gripper often stays below --grip_threshold, so the close time is not a reliable marker)
        reset_to_start()
        place_rod((0.6, 3.0, rod_pos[2]))
        lowest = (float("inf"), None, None)
        with torch.inference_mode():
            for step in range(num_steps):
                t = step / args_cli.fps
                env.step(action_at(t))
                z = left_fingertip_min_z()
                if z < lowest[0]:
                    lowest = (z, left_fingertip_center_xy(), t)
        grasp = [*lowest[1], lowest[0]]
        rod_pos = (grasp[0], grasp[1] - args_cli.grasp_offset_y, rod_pos[2])
        print(f"[INFO]: Left gripper goes down lowest at t={lowest[2]:.2f}s at x={grasp[0]:.3f} y={grasp[1]:.3f} "
              f"(fingertips z={grasp[2]:.3f}); rod placed at x={rod_pos[0]:.3f} y={rod_pos[1]:.3f} z={rod_pos[2]:.3f}")

    if args_cli.rod_pos is not None:
        rod_pos = tuple(args_cli.rod_pos)

    # recorded pass
    reset_to_start()
    if args_cli.place_rod_at_grasp or args_cli.rod_pos is not None:
        place_rod(rod_pos)
        with torch.inference_mode():
            for _ in range(5):
                env.step(action_at(0.0))
    scene_frames, head_frames, wrist_frames, rod_track, finger_log, tip_z, tip_xy = [], [], [], [], [], [], []
    finger_ids_l = robot.find_joints([f"gripper_l_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
    # --kinematic: joints replayed from the recording, in action order, and their ids
    kin_names = [j for name in term_names for j in (
        HEAD_LIFT_JOINTS if name == "head_lift_action"
        else ARM_JOINTS[name.split("_")[1]] if name.startswith("arm_")
        else [f"gripper_{name.split('_')[1]}_joint{i + 1}" for i in range(4)])]
    kin_ids = robot.find_joints(kin_names, preserve_order=True)[0]
    with torch.inference_mode():
        for step in range(num_steps):
            t = step / args_cli.fps
            if args_cli.kinematic:
                # set the joints to the recorded positions (velocity from the next sample) instead of tracking them
                q_now, q_next = action_at(t), action_at(t + 1.0 / args_cli.fps)
                robot.write_joint_state_to_sim(q_now, (q_next - q_now) * args_cli.fps, joint_ids=kin_ids)
            env.step(action_at(t))
            scene_frames.append(env.render())
            head_frames.append(unwrapped.scene["head_cam"].data.output["rgb"][0, ..., :3].cpu().numpy())
            wrist = [torch.rot90(unwrapped.scene[n].data.output["rgb"][0, ..., :3], k=1, dims=(0, 1)).cpu().numpy()
                     for n in WRIST_CAMERAS]
            wrist_frames.append(np.concatenate(wrist, axis=1))
            rod_track.append((rod.data.root_pos_w[0] - unwrapped.scene.env_origins[0]).tolist())
            tip_z.append(left_fingertip_min_z())
            tip_xy.append(left_fingertip_center_xy())
            if step % round(args_cli.fps) == 0:
                finger_log.append({
                    "t": round(t, 2),
                    "target": [round(v, 3) for v in robot.data.joint_pos_target[0, finger_ids_l].tolist()],
                    "actual": [round(v, 3) for v in robot.data.joint_pos[0, finger_ids_l].tolist()],
                })

    video_dir = os.path.abspath(args_cli.video_dir)
    os.makedirs(video_dir, exist_ok=True)
    fps = args_cli.fps
    iio.imwrite(os.path.join(video_dir, "scene.mp4"), np.stack(scene_frames), fps=fps)
    iio.imwrite(os.path.join(video_dir, "head_camera.mp4"), np.stack(head_frames), fps=fps)
    iio.imwrite(os.path.join(video_dir, "wrist_cameras.mp4"), np.stack(wrist_frames), fps=fps)
    rod_track = np.array(rod_track)
    summary = {
        "close_t": close_t, "grasp_point": grasp, "rod_start": rod_pos,
        "rod_end": rod_track[-1].tolist(), "rod_max_z": float(rod_track[:, 2].max()),
        "mimic_gripper": args_cli.mimic_gripper, "rigid_mimic": args_cli.rigid_mimic,
        "no_finger_self_collision": args_cli.no_finger_self_collision, "gripper_max": args_cli.gripper_max,
        "rod_radius": args_cli.rod_radius,
        "gripper_l_joints_1_to_4": finger_log,
        "left_fingertip_min_z": {"min": min(tip_z), "t_of_min": tip_z.index(min(tip_z)) / args_cli.fps,
                                 "at_close_t": tip_z[min(int(close_t * args_cli.fps), len(tip_z) - 1)],
                                 "per_second": [round(z, 4) for z in tip_z[::round(args_cli.fps)]]},
        # where the left gripper goes down: fingertip center (x, y) at the fingertips' lowest point
        "left_grasp_xy": [round(v, 4) for v in tip_xy[tip_z.index(min(tip_z))]],
    }
    with open(os.path.join(video_dir, "replay_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO]: Rod end position {np.round(rod_track[-1], 3).tolist()}, max height {rod_track[:, 2].max():.3f} "
          f"(start {rod_pos[2]:.3f})")
    print(f"[INFO]: Left gripper goes down at x={summary['left_grasp_xy'][0]:.3f} y={summary['left_grasp_xy'][1]:.3f}")
    print(f"[INFO]: Left fingertip lowest z {min(tip_z):.4f} at t={tip_z.index(min(tip_z)) / args_cli.fps:.2f}s"
          f" (at the gripper close, t={close_t:.2f}s: {summary['left_fingertip_min_z']['at_close_t']:.4f})")
    print(f"[INFO]: Saved replay videos to: {video_dir}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
