"""Photo shoot of the real-matched sim (SG2, Rev 1 pads, 29 in table, board, block at the sampling centre), robot at the
yaml start: world-fixed cameras around the robot plus the robot's own head and wrist cameras, to compare with photos
of the real setup taken from the same spots (each camera's eye position is saved, in m and in, from the robot base:
x forward, y to the robot's left, z up from the floor).
Run: real2sim/run.sh --gpu 4 --name photo_shoot' real2sim/assets/real_gripper/photo_shoot.py
Output: real2sim/assets/real_gripper/photos/<name>.png, cameras.json (then compose_photos.py for the collage)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--robot", choices=("bg2", "sg2"), default="sg2")
p.add_argument("--no_pads", action="store_true")
p.add_argument("--no_table_29in", action="store_true")
p.add_argument("--out", default=os.path.join(HERE, "photos"))
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from real2sim.common.collect_config import TABLE_29IN_RAISE, BoardConfig, CollectConfig  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

# name -> (title, eye, target, focal length mm, up hint); env frame, m. Grippers at the yaml start: tip midpoints
# (0.539, +-0.215, 0.909); head camera ~(0.07, 0, 1.57); table top 0.737, far edge/board x 1.245.
SHOTS = {
    "front": ("front, over the board", (2.10, 0.0, 1.75), (0.30, 0.0, 0.95), 14.0, (0, 0, 1)),
    "side_left": ("side, from the robot's left", (0.35, 2.40, 1.10), (0.35, 0.0, 0.90), 12.0, (0, 0, 1)),
    "top": ("top, looking straight down", (0.55, 0.0, 3.30), (0.55, 0.0, 0.74), 14.0, (1, 0, 0)),
    "three_quarter": ("3/4 from the front left", (1.70, 1.50, 1.65), (0.35, 0.0, 0.95), 14.0, (0, 0, 1)),
    "behind": ("behind the robot, over the head", (-0.70, 0.0, 2.05), (0.60, 0.0, 0.74), 14.0, (0, 0, 1)),
    "head_near": ("near the head, from the front", (0.60, 0.0, 1.62), (0.07, 0.0, 1.52), 18.0, (0, 0, 1)),
    "grippers_front": ("both grippers from the front", (1.05, 0.0, 0.95), (0.53, 0.0, 0.92), 15.0, (0, 0, 1)),
    "gripper_left_front": ("left gripper from the front", (0.95, 0.215, 0.95), (0.53, 0.215, 0.94), 24.0, (0, 0, 1)),
    "gripper_right_front": ("right gripper from the front", (0.95, -0.215, 0.95), (0.53, -0.215, 0.94), 24.0, (0, 0, 1)),
    "gripper_left_side_table": ("left gripper from the side at table height (tip-to-table gap)",
                                (0.54, 0.80, 0.80), (0.54, 0.215, 0.83), 24.0, (0, 0, 1)),
    "block_closeup": ("block and left fingertips from the front-left", (0.85, 0.50, 0.92), (0.51, 0.20, 0.83), 18.0, (0, 0, 1)),
}


def look_at(eye, target, up):
    """Quaternion (w, x, y, z) of a camera at eye looking at target, in Isaac Lab's "world" camera convention
    (forward +x, up +z)."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross(np.asarray(up, float), f)
    left /= np.linalg.norm(left)
    u = np.cross(f, left)
    R = np.stack([f, left, u], 1)   # columns: camera x (forward), y (left), z (up) in world
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return (w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w))
    i = int(np.argmax(np.diag(R)))   # 180 deg rotations
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[0], q[1 + i], q[1 + j], q[1 + k] = (R[k, j] - R[j, k]) / s, s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return tuple(q)


def add_cameras(env_cfg):
    for name, (_, eye, target, focal, up) in SHOTS.items():
        setattr(env_cfg.scene, f"shot_{name}", CameraCfg(
            prim_path="{ENV_REGEX_NS}/shot_" + name, update_period=0.0, height=720, width=960, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=20.955, clipping_range=(0.01, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=eye, rot=look_at(eye, target, up), convention="world")))


cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
cfg.scene.robot = a.robot
cfg.scene.rev1_pads = not a.no_pads
cfg.scene.table_raise = 0.0 if a.no_table_29in else TABLE_29IN_RAISE
scene = PickCubeScene(1, "cuda:0", cfg.cube, cfg.scene, cfg_hook=add_cameras)
cx, cy = 0.48, 0.19   # the 250-demo sets' block centre
scene.reset(torch.tensor([[cx, cy, 0.0]], device=scene.device))
for _ in range(90):   # the renderer keeps a ghost of the block's spawn spot for ~3 s
    scene.step()

os.makedirs(a.out, exist_ok=True)
cams = {}
for name, (title, eye, target, focal, _) in SHOTS.items():
    img = scene.unwrapped.scene[f"shot_{name}"].data.output["rgb"][0, ..., :3].cpu().numpy()
    Image.fromarray(img).save(os.path.join(a.out, f"{name}.png"))
    hfov = 2 * math.degrees(math.atan(20.955 / 2 / focal))
    cams[name] = {"title": title, "eye_m": eye, "target_m": target, "eye_in": [round(v / 0.0254, 1) for v in eye],
                  "focal_mm": focal, "hfov_deg": round(hfov, 1)}
w = scene.wrist_images()
own = {"cam_left_wrist": w["observation.images.rgb.cam_left_wrist"][0], "cam_right_wrist": w["observation.images.rgb.cam_right_wrist"][0],
       "cam_head": scene.head_image()[0]}
for name, img in own.items():
    Image.fromarray(img.cpu().numpy()).save(os.path.join(a.out, f"{name}.png"))
    cams[name] = {"title": f"robot's own {name.replace('cam_', '').replace('_', ' ')} camera"}
info = {"robot": a.robot, "rev1_pads": not a.no_pads, "table_top_z_m": scene.table_top_z,
        "block_xy_m": [cx, cy], "cameras": cams}
json.dump(info, open(os.path.join(a.out, "cameras.json"), "w"), indent=1)
print(f"[PROBE] {len(cams)} images in {a.out}, table top {scene.table_top_z:.4f} m")
print("[PROBE] done")
