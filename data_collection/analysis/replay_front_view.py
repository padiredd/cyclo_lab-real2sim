"""Replay recorded pick-cube episodes (their cube start poses and per-tick joint commands) with third-person cameras and
write one video with the episodes back to back: a wide front view over the board and a closer front view of the left
arm's workspace, side by side. Uses the same scene settings as the collection (pass the same flags).
Run (container, one GPU):
    data_collection/analysis/run_probe.sh 4 data_collection/analysis/replay_front_view.py front_preview \
        --set data_local/sim_demos/pick_cube_topdown_preview --episodes 0 1 2 3 4 --out pick_cube_topdown_preview_front \
        --board --robot sg2 --cad_gripper --wrist_calib data_collection/real_gripper/analysis/wrist_calib --table_in 29.25
Output: data_collection/analysis/videos/<out>.mp4
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--set", required=True)
p.add_argument("--episodes", type=int, nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--board", action="store_true")
p.add_argument("--robot", choices=("bg2", "sg2"), default="bg2")
p.add_argument("--cad_gripper", action="store_true")
p.add_argument("--wrist_calib", type=str, default=None)
p.add_argument("--table_in", type=float, default=None)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import imageio.v3 as iio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from collect_config import BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from scene import PickCubeScene  # noqa: E402


def look_at(eye, target, up):
    """Quaternion (w, x, y, z) of a camera at eye looking at target, Isaac Lab "world" convention (as photo_shoot.py)."""
    import math
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross(np.asarray(up, float), f)
    left /= np.linalg.norm(left)
    u = np.cross(f, left)
    R = np.stack([f, left, u], 1)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
VIEWS = {  # name: (eye, target, focal mm)
    "front": ((2.10, 0.0, 1.75), (0.30, 0.0, 0.95), 14.0),
    "front_close": ((1.35, 0.19, 1.05), (0.40, 0.19, 0.80), 20.0),
}

eps = []
for e in a.episodes:
    d = os.path.join(a.set, f"episode_{e:04d}")
    meta = json.load(open(os.path.join(d, "meta.json")))
    obs = np.load(os.path.join(d, "obs.npz"))
    eps.append((e, meta, obs["action"]))
n = len(eps)

cfg = CollectConfig(arm="l")
if a.board:
    cfg.scene.board = BoardConfig()
cfg.scene.robot = a.robot
cfg.scene.cad_gripper = a.cad_gripper
if a.wrist_calib:
    cfg.scene.wrist_calib = os.path.abspath(a.wrist_calib)
if a.table_in is not None:
    cfg.scene.table_raise = table_raise_for_inches(a.table_in)
cfg.scene.head_camera = False


def add_cams(env_cfg):
    for name, (eye, target, focal) in VIEWS.items():
        setattr(env_cfg.scene, f"view_{name}", CameraCfg(
            prim_path="{ENV_REGEX_NS}/view_" + name, update_period=0.0, height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=20.955, clipping_range=(0.01, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=eye, rot=look_at(eye, target, (0, 0, 1)), convention="world")))


scene = PickCubeScene(n, "cuda:0", cfg.cube, cfg.scene, cfg_hook=add_cams)
xy = torch.tensor([m["cube_init_xy_yaw"] for _, m, _ in eps], device=scene.device, dtype=torch.float32)
scene.reset(xy)
for name, (eye, target, focal) in VIEWS.items():   # offsets are world-absolute: put each camera at its own env's origin
    cam = scene.unwrapped.scene[f"view_{name}"]
    pos = scene.origins + torch.tensor(eye, device=scene.device, dtype=torch.float32)
    f = torch.tensor(target, device=scene.device, dtype=torch.float32) - torch.tensor(eye, device=scene.device, dtype=torch.float32)
    f = f / f.norm()
    up = torch.tensor([0.0, 0.0, 1.0], device=scene.device)
    left = torch.linalg.cross(up, f)
    left = left / left.norm()
    M = torch.stack([f, left, torch.linalg.cross(f, left)], 1)   # camera "world" convention: +x forward, +z up
    rot = mu.quat_from_matrix(M.unsqueeze(0)).repeat(n, 1)
    cam.set_world_poses(pos, rot, convention="world")
for _ in range(3):
    scene.step()
T = max(len(act) for _, _, act in eps)
frames = {name: [[] for _ in range(n)] for name in VIEWS}
for t in range(T):
    act = torch.stack([torch.tensor(a_[min(t, len(a_) - 1)], device=scene.device) for _, _, a_ in eps]).float()
    scene.set_arm_targets("l", act[:, 0:7])
    scene.set_gripper_targets("l", act[:, 7])
    scene.set_arm_targets("r", act[:, 8:15])
    scene.set_gripper_targets("r", act[:, 15])
    scene.step()
    for name in VIEWS:
        im = scene.unwrapped.scene[f"view_{name}"].data.output["rgb"][:, ..., :3].cpu().numpy()
        for i in range(n):
            if t < len(eps[i][2]):
                frames[name][i].append(im[i])
out = os.path.join(HERE, "videos", f"{a.out}.mp4")
os.makedirs(os.path.dirname(out), exist_ok=True)
video = []
for i, (e, meta, act) in enumerate(eps):
    for t in range(len(act)):
        row = np.concatenate([frames[name][i][t] for name in VIEWS], 1)
        im = Image.fromarray(row)
        ImageDraw.Draw(im).text((8, 6), f"episode {e}   {t / meta['fps']:.1f} s", fill=(255, 255, 0))
        video.append(np.asarray(im))
iio.imwrite(out, np.stack(video), fps=15)
print(f"[PROBE] wrote {out} ({len(video)} frames, {n} episodes)")
print("[PROBE] done")
