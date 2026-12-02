"""Render a free camera that starts exactly at the head camera and flies around the sim, to show how the look's room
works: the real lab is a photo painted on a box (floor + three walls) around the table, which lines up only from the
head camera's position (see ../look/bake_room.py).

The scene is the look server's (look_server.py): robot at a recorded real moment (a view of views.json), the task's
objects at their fitted poses, the look applied (lights, measured table, room, ...). A camera prim "VizCam" with the
head camera's lens (scaled up by --scale) is added under the env and moved along a key-framed path by writing its USD
xform ops. Writes raw renders only (no per-camera colour pipeline); compose_video.py adds colour, overlays, captions.

Writes to --out:
    frames/f_00000.png ...   the free camera's renders (RGB as rendered)
    head_sensor.png          the head camera's own render at the same moment (for colour / exposure reference)
    path.json                per frame: position, ROS-axes quaternion (wxyz), segment; head pose + intrinsics

Usage (container, repo root):
    real2sim/run.sh --gpu 5 --name look_flythrough real2sim/replay_test/look_video/render_flythrough.py \
        --out data_local/replay_test/look_video/cup05b
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--params", default="data_local/replay_test/look/scene_base_t2.json")
parser.add_argument("--look", default="data_local/replay_test/look/jobs_t2/t3_final.json")
parser.add_argument("--views", default="data_local/replay_test/look/jobs_t2/_real/views.json",
                    help="views.json written by look_server.py (q19 + fitted object poses per view)")
parser.add_argument("--view", default="cup05b")
parser.add_argument("--out", required=True)
parser.add_argument("--scale", type=float, default=2.0, help="render size relative to the head camera (672 x 376)")
parser.add_argument("--renders_per_frame", type=int, default=3)
parser.add_argument("--frames_scale", type=float, default=1.0, help="<1 for a quick test with fewer frames")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import os
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # replay_test (sim_scene)

import cv2
import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from pxr import Gf, UsdGeom

from sim_scene import REPO, build_scene, load_params, object_cfg, object_pose7

from real2sim.common.cameras import HEAD_CAMERA, REAL_HEAD_K, rod_rot_with_yaw
from real2sim.common.camera_poses import GL_TO_ROS, CameraPoses
from real2sim.common.look_apply import LookState
from real2sim.common.policy.sampler import STATE_JOINTS

FAR = 50.0


# ------------------------------------------------------------------------------------------------ path
def look_at(pos, target, up=(0.0, 0.0, 1.0)):
    """ROS camera axes (x right, y down, z forward) as the columns of a rotation matrix."""
    z = np.asarray(target, float) - np.asarray(pos, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def mat_to_quat(r):
    """wxyz quaternion of a rotation matrix."""
    w = np.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2
    y = np.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2
    z = np.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2
    x = np.copysign(x, r[2, 1] - r[1, 2])
    y = np.copysign(y, r[0, 2] - r[2, 0])
    z = np.copysign(z, r[1, 0] - r[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, s):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def build_path(head_pos, head_rot, k):
    """Key poses (env frame; robot base at the origin facing +x, table x 0.13-0.93, room x -1..3, y +-2.5, 2.5 m high)
    and frame counts at 30 fps. Returns [(pos, quat wxyz, segment name)]."""
    keys = {
        "head": (np.asarray(head_pos), head_rot),
        "behind": (np.array([-0.75, 0.0, 2.15]), look_at([-0.75, 0.0, 2.15], [1.7, 0.0, 0.85])),
        "side": (np.array([0.9, -2.25, 1.85]), look_at([0.9, -2.25, 1.85], [2.2, 0.7, 1.0])),
        # outside the box, high above its right-front corner: the whole "doll house" at once
        "overview": (np.array([-2.3, -2.9, 3.7]), look_at([-2.3, -2.9, 3.7], [1.3, 0.3, 0.8])),
    }
    plan = [("hold", "head", 45), ("move", "behind", 120), ("hold", "behind", 60), ("move", "side", 120),
            ("hold", "side", 60), ("move", "overview", 120), ("hold", "overview", 75), ("move", "head", 150),
            ("hold", "head", 60)]
    out, cur = [], "head"
    for kind, name, n in plan:
        n = max(2, int(round(n * k)))
        p0, r0 = keys[cur]
        p1, r1 = keys[name]
        q0, q1 = mat_to_quat(r0), mat_to_quat(r1)
        for i in range(n):
            s = (i + 1) / n if kind == "move" else 1.0
            e = s * s * (3 - 2 * s)                     # ease in and out
            out.append((p0 + e * (p1 - p0), slerp(q0, q1, e), f"{kind}:{name}"))
        cur = name
    return out


# ------------------------------------------------------------------------------------------------ scene
def main():
    out_dir = pathlib.Path(args_cli.out)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    device = args_cli.device
    p = load_params(str(REPO / args_cli.params), robot_semantic=False)
    cfg = build_scene(p, device, num_envs=1, camera_types=("rgb",), rod_kinematic=True, task="rod_pick")
    for name in ("block", "cup", "basket"):
        c = object_cfg(name, p, kinematic=True)
        c.init_state = c.init_state.replace(pos=(FAR, FAR + 2.0 * len(name), 0.0))
        setattr(cfg.scene, name, c)
    s = args_cli.scale
    W, H = int(round(HEAD_CAMERA["width"] * s)), int(round(HEAD_CAMERA["height"] * s))
    K = np.asarray(REAL_HEAD_K, float).reshape(3, 3).copy()
    K[:2] *= s
    cfg.scene.viz_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/VizCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K.flatten().tolist(), width=W, height=H,
                                                                 focal_length=10.4, clipping_range=(0.01, 100.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 1.5), rot=(1.0, 0.0, 0.0, 0.0), convention="world"))
    env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
    uw = env.unwrapped
    env.reset()
    sim, scene = uw.sim, uw.scene
    robot = scene["robot"]
    origin = scene.env_origins[0]

    look = json.load(open(REPO / args_cli.look))
    state = LookState(scene.env_prim_paths)
    state.apply(look)
    for _ in range(int(look.get("warm_look", 30))):
        sim.render()

    # robot and objects at the view's recorded moment
    view = [v for v in json.load(open(REPO / args_cli.views)) if v["id"] == args_cli.view][0]
    arm_ids = robot.find_joints([j for j in STATE_JOINTS if j.startswith("arm_")], preserve_order=True)[0]
    arm_cols = [i for i, j in enumerate(STATE_JOINTS) if j.startswith("arm_")]
    fingers = {sd: robot.find_joints([f"gripper_{sd}_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
               for sd in ("l", "r")}
    head_lift = robot.find_joints(STATE_JOINTS[16:], preserve_order=True)[0]
    q19 = torch.as_tensor(view["q19"], dtype=torch.float32, device=device)
    q = robot.data.default_joint_pos.clone()
    q[:, arm_ids] = q19[arm_cols]
    q[:, fingers["l"]] = float(q19[7])
    q[:, fingers["r"]] = float(q19[15])
    q[:, head_lift] = q19[16:]
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.set_joint_position_target(q)
    pose = view["pose"] if view["task"] != "rod_pick" else {"rod": view["pose"]}
    rod_rot0 = tuple(cfg.scene.rod.init_state.rot)
    for k, name in enumerate(("rod", "block", "cup", "basket")):
        if name in pose:
            pz = pose[name]
            x7 = ([pz["x"], pz["y"], pz["z"] + pz.get("dz", 0.0), *rod_rot_with_yaw(rod_rot0, pz["yaw_deg"])]
                  if name == "rod" else object_pose7(name, p, pz))
        else:
            x7 = [FAR, FAR + 2.0 * k, 0.0, 1.0, 0.0, 0.0, 0.0]
        x = torch.tensor([x7], dtype=torch.float32, device=device)
        x[:, :3] += origin
        scene[name].write_root_pose_to_sim(x)
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(dt=uw.physics_dt)
    for _ in range(int(look.get("warm", 12))):
        sim.render()

    # the head camera's pose (env frame, ROS axes) and its own render
    shim = types.SimpleNamespace(unwrapped=uw, robot=robot, device=device, num_envs=1, origins=scene.env_origins)
    cp = CameraPoses(shim, {"cam_left_head": "head_cam"})
    hp = cp.poses()["cam_left_head"][0].cpu().numpy()
    head_pos, head_q = hp[:3], hp[3:]
    head_rot = quat_to_mat(head_q)
    head = scene["head_cam"]
    head.update(dt=0.0, force_recompute=True)
    cv2.imwrite(str(out_dir / "head_sensor.png"), head.data.output["rgb"][0, ..., :3].cpu().numpy()[..., ::-1])
    head_K = head.data.intrinsic_matrices[0].cpu().numpy()
    print(f"[FLY] head camera at {np.round(head_pos, 3).tolist()}", flush=True)

    # the free camera
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(f"{scene.env_prim_paths[0]}/VizCam")
    assert prim.IsValid(), "no VizCam prim"
    print(f"[FLY] VizCam ops {[str(o) for o in UsdGeom.Xformable(prim).GetOrderedXformOps()]}", flush=True)
    t_attr, o_attr = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
    T, Q = type(t_attr.Get()), type(o_attr.Get())
    V = Gf.Vec3d if Q is Gf.Quatd else Gf.Vec3f
    viz = scene["viz_cam"]
    # the head camera's lens as the look set it (aperture, optical-centre offset): copy it, so that at the head
    # camera's pose the free camera shows exactly the head camera's picture (aperture sizes do not depend on pixels)
    head_prim = sim_utils.find_matching_prims(head.cfg.prim_path)[0]
    lens = {a: float(head_prim.GetAttribute(a).Get()) for a in
            ("focalLength", "horizontalAperture", "verticalAperture", "horizontalApertureOffset", "verticalApertureOffset")}
    for a, v in lens.items():
        prim.GetAttribute(a).Set(v)
    print(f"[FLY] head lens {lens}", flush=True)

    def set_pose(pos, quat):
        r_usd = quat_to_mat(quat) @ GL_TO_ROS                  # ROS camera axes -> the USD camera's (-z forward)
        qu = mat_to_quat(r_usd)
        t_attr.Set(T(*[float(v) for v in pos]))
        o_attr.Set(Q(float(qu[0]), V(*[float(v) for v in qu[1:]])))

    path = build_path(head_pos, head_rot, args_cli.frames_scale)
    rows = []
    for i, (pos, quat, seg) in enumerate(path):
        set_pose(pos, quat)
        for _ in range(args_cli.renders_per_frame + (10 if i == 0 else 0)):
            sim.render()
        viz.update(dt=0.0, force_recompute=True)
        rgb = viz.data.output["rgb"][0, ..., :3].cpu().numpy()
        cv2.imwrite(str(out_dir / "frames" / f"f_{i:05d}.png"), rgb[..., ::-1])
        rows.append({"pos": [round(float(v), 5) for v in pos], "quat": [round(float(v), 6) for v in quat], "seg": seg})
        if i % 50 == 0:
            print(f"[FLY] frame {i}/{len(path)} {seg}", flush=True)
    json.dump({"K": K.tolist(), "size": [W, H], "head_pos": head_pos.tolist(), "head_quat": head_q.tolist(),
               "head_K": head_K.tolist(), "head_lens": lens, "head_size": [HEAD_CAMERA["width"], HEAD_CAMERA["height"]],
               "view": args_cli.view, "look": args_cli.look, "fps": 30, "frames": rows},
              open(out_dir / "path.json", "w"), indent=1)
    print(f"[FLY] done: {len(rows)} frames in {out_dir}", flush=True)
    env.close()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
    simulation_app.close()
