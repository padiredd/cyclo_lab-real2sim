"""Head camera pose and intrinsics in the pick-cube scene (env frame), needed to project the real background images onto
the backdrop surfaces. The camera's own pos_w / quat_w keep the spawn pose (zero head joints, a level camera), so the pose
is composed from the head_link2 body pose (head_joint1 = 0.69 rad pitch at the yaml start) and the camera mount offset.
Writes real2sim/assets/surroundings/head_camera.json and a nominal head image next to it.
Run: real2sim/run.sh --gpu 4 real2sim/assets/surroundings/probe_head_pose.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import math

import imageio.v3 as iio
import torch

from real2sim.common.collect_config import BoardConfig, CollectConfig
from real2sim.common.scene import PickCubeScene
from real2sim.common.cameras import HEAD_CAMERA


cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
scene = PickCubeScene(1, "cuda:0", cfg.cube, cfg.scene)
scene.reset(torch.tensor([[*cfg.sampling.centre, 0.0]], device=scene.device))
for _ in range(10):
    scene.step()

head = scene.unwrapped.scene["head_cam"].data


def quat_to_R(q):
    w, x, y, z = q
    return torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# The camera data keeps the zero-joint pose even with update_latest_camera_pose, so compose it from the head_link2 body
# (which carries head_joint1 = 0.69 rad of pitch at the yaml start) and the mount offset of sim_cameras.HEAD_CAMERA.
link = scene.robot.find_bodies("head_link2")[0][0]
p_link = (scene.robot.data.body_pos_w[0, link] - scene.origins[0]).cpu()
R_link = quat_to_R(scene.robot.data.body_quat_w[0, link].tolist())
off = HEAD_CAMERA["offset"]
R_gl = quat_to_R(off.rot)                                   # OpenGL camera axes: +x right, +y up, -z forward
R_ros = R_link @ R_gl @ torch.diag(torch.tensor([1.0, -1.0, -1.0]))   # ROS optical: +x right, +y down, +z forward
pos = (p_link + R_link @ torch.tensor(off.pos)).tolist()
K = head.intrinsic_matrices[0].tolist()
print("[PROBE] camera data pose (not refreshed):", [round(v, 4) for v in (head.pos_w[0] - scene.origins[0]).tolist()])
out = {"pos_env": pos, "R_ros": R_ros.tolist(), "K": K, "width": 672, "height": 376,
       "note": "sim head camera (left ZED lens) at the yaml start pose, env frame; from probe_head_pose.py"}
with open(os.path.join(HERE, "head_camera.json"), "w") as f:
    json.dump(out, f, indent=1)

# check: project the board's top edge centre and compare with the row seen in the image
b = cfg.scene.board
th = math.radians(b.lean_deg)
top = torch.tensor([b.edge_x - b.thickness / 2 + b.height * math.sin(th), 0.0, b.base_z + b.height * math.cos(th)])
pc = R_ros.T @ (top - torch.tensor(pos))
uv = torch.tensor(K) @ (pc / pc[2])
img = head.output["rgb"][0, ..., :3].cpu().numpy()
iio.imwrite(os.path.join(HERE, "head_nominal.png"), img)
print("[PROBE] head cam pos (env):", [round(v, 4) for v in pos], "forward:", [round(v, 4) for v in R_ros[:, 2].tolist()])
print("[PROBE] K:", [[round(v, 2) for v in r] for r in K])
print("[PROBE] board top centre projects to (u, v):", [round(v, 1) for v in uv[:2].tolist()])
print("[PROBE] done")
