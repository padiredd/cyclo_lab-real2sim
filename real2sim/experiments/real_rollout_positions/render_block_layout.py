"""Render the aligned block-pick sim from the phone camera of the real rollout videos (the camera locate_blocks.py
solved), once without blocks and once with one block at every real rollout position (all at once: moving a single
block between renders leaves fading RTX ghosts of its earlier positions). compose_block_layout.py turns these into the
real-vs-sim block layout image.

Scene = the look server's (replay_test sim_scene + a look json: lights, measured table, room), robot at its default
(yaml) start, kinematic blocks Block_00.. with the look's block (PinkCube) material. The free camera "PhoneCam" gets the
solved pinhole (f, centred principal point, no distortion) and pose; renders are raw RGB (no per-camera colour post).
The look's room covers only what the head camera sees, so behind the robot the phone view shows the empty stage.

Writes to --out: bg.png (no blocks), all.png (all blocks), meta.json (camera, points, block size + rest z, size).

Usage (container, repo root):
    real2sim/run.sh --gpu 5 --name block_layout real2sim/experiments/real_rollout_positions/render_block_layout.py \
        --out data_local/real_rollouts_dropbox/block_layout/sim
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--params", default="data_local/replay_test/look/scene_base_t2.json")
parser.add_argument("--look", default="data_local/replay_test/policy_rank/look_eval.json",
                    help="the look the block evals use (rollout_policy.py --real_look)")
parser.add_argument("--camera", default="data_local/real_rollouts_dropbox/block_positions.json",
                    help="locate_blocks.py output: 'camera' = rvec / t (world -> camera, OpenCV axes) + f at 3840 x 2160")
parser.add_argument("--points", default="data_local/replay_test/policy_rank/points_real_visual-dr.json")
parser.add_argument("--out", required=True)
parser.add_argument("--scale", type=float, default=0.5, help="render size relative to the phone video (3840 x 2160)")
parser.add_argument("--renders", type=int, default=40, help="renders per shot (lets the RTX history settle)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import pathlib
import sys

import cv2
import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from pxr import Gf, UsdGeom

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "replay_test"))   # sim_scene

from sim_scene import REPO, build_scene, load_params, object_cfg, object_pose7  # noqa: E402

from real2sim.common.camera_poses import GL_TO_ROS  # noqa: E402
from real2sim.common.look_apply import LookState  # noqa: E402

FAR = 50.0
VIDEO_W, VIDEO_H = 3840, 2160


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


def main():
    out_dir = pathlib.Path(args_cli.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args_cli.device
    cam = json.load(open(REPO / args_cli.camera))["camera"]
    points = json.load(open(REPO / args_cli.points))
    s = args_cli.scale
    W, H = int(round(VIDEO_W * s)), int(round(VIDEO_H * s))
    f = cam["f"] * s
    K = np.array([[f, 0.0, W / 2], [0.0, f, H / 2], [0.0, 0.0, 1.0]])

    p = load_params(str(REPO / args_cli.params), robot_semantic=False)
    cfg = build_scene(p, device, num_envs=1, camera_types=("rgb",), task="block_pick", objects=False)
    names = [f"Block_{i:02d}" for i in range(len(points))]
    for i, nm in enumerate(names):
        blk = object_cfg("block", p, kinematic=True, prim_name=nm)
        blk.init_state = blk.init_state.replace(pos=(FAR, FAR + 0.2 * i, 0.0))
        setattr(cfg.scene, nm.lower(), blk)
    cfg.scene.phone_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/PhoneCam", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K.flatten().tolist(), width=W, height=H,
                                                                 focal_length=10.4, clipping_range=(0.01, 100.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 1.5), rot=(1.0, 0.0, 0.0, 0.0), convention="world"))
    env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
    uw = env.unwrapped
    env.reset()
    sim, scene = uw.sim, uw.scene
    origin = scene.env_origins[0]

    look = json.load(open(REPO / args_cli.look))
    # the look colours the block prim "PinkCube": give every Block_XX the same entries
    for key in ("shaders", "attrs"):
        extra = [{**e, "prim": e["prim"].replace("/PinkCube/", f"/{nm}/")} for e in look.get(key) or []
                 if "/PinkCube/" in e.get("prim", "") for nm in names]
        if extra:
            look[key] = list(look[key]) + extra
    LookState(scene.env_prim_paths, strict=False).apply(look)   # no rod / cup / tray in this scene
    for _ in range(int(look.get("warm_look", 30))):
        sim.render()

    # the phone camera: OpenCV axes (x right, y down, z forward) = columns of R; USD cameras look along -z, +y up
    R = cv2.Rodrigues(np.asarray(cam["rvec"], float))[0]
    qu = mat_to_quat(R @ GL_TO_ROS)
    prim = sim_utils.get_current_stage().GetPrimAtPath(f"{scene.env_prim_paths[0]}/PhoneCam")
    assert prim.IsValid(), "no PhoneCam prim"
    t_attr, o_attr = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
    T, Q = type(t_attr.Get()), type(o_attr.Get())
    V = Gf.Vec3d if Q is Gf.Quatd else Gf.Vec3f
    t_attr.Set(T(*[float(v) for v in cam["t"]]))           # env frame: the prim lives under the env
    o_attr.Set(Q(float(qu[0]), V(*[float(v) for v in qu[1:]])))
    phone = scene["phone_cam"]

    def shot(poses, name):
        for nm, x7 in zip(names, poses):
            x = torch.tensor([x7], dtype=torch.float32, device=device)
            x[:, :3] += origin
            scene[nm.lower()].write_root_pose_to_sim(x)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=uw.physics_dt)
        for _ in range(args_cli.renders):
            sim.render()
        phone.update(dt=0.0, force_recompute=True)
        rgb = phone.data.output["rgb"][0, ..., :3].cpu().numpy()
        cv2.imwrite(str(out_dir / name), rgb[..., ::-1])

    shot([[FAR, FAR + 0.2 * i, 0.0, 1.0, 0.0, 0.0, 0.0] for i in range(len(names))], "bg.png")
    poses = [object_pose7("block", p, {"x": pt[0], "y": pt[1], "yaw_deg": pt[2] if len(pt) > 2 else 0.0})
             for pt in points]
    shot(poses, "all.png")
    json.dump({"K": K.tolist(), "size": [W, H], "scale": s, "camera": cam, "points": points,
               "block_size": list(p.block_size), "poses7": poses,
               "look": args_cli.look, "params": args_cli.params}, open(out_dir / "meta.json", "w"), indent=1)
    print(f"[LAYOUT] done: {len(points)} blocks in {out_dir}", flush=True)
    env.close()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
    simulation_app.close()
