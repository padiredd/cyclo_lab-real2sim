"""Static preview of the domain randomization: N envs, each with its own random backdrop, table look and lights
(collect.py --dr), robot at the yaml start, block placed like the collector (optionally over --area). Saves the head
and left wrist images of every env as one grid per camera, and the per-env randomization in dr.json.
Run: real2sim/run.sh --gpu 4 --name preview_dr real2sim/tasks/block_pick/preview_dr.py --area 0.36 0.56 0.06 0.42
Output: data_local/outputs/real2sim/tasks/block_pick/preview_dr/{head_grid.png, wrist_grid.png, dr.json}
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--area", type=float, nargs=4)
p.add_argument("--split", default="train")
p.add_argument("--table_gain", type=float, help="Override TableRandConfig.texture_gain.")
p.add_argument("--backdrop_gain", type=float, help="Override SurroundingsConfig.texture_gain.")
p.add_argument("--out", default="data_local/outputs/real2sim/tasks/block_pick/preview_dr")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import numpy as np
import torch
from PIL import Image, ImageDraw

from real2sim.common.collect_config import BoardConfig, CollectConfig, LightRandConfig, SurroundingsConfig, TableRandConfig
from real2sim.common.sampling import sample_cube_poses
from real2sim.common.scene import PickCubeScene

cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
cfg.scene.surroundings = SurroundingsConfig(texture_split=a.split)
cfg.scene.table_rand = TableRandConfig(texture_split=a.split)
cfg.scene.light_rand = LightRandConfig()
if a.table_gain is not None: cfg.scene.table_rand.texture_gain = a.table_gain
if a.backdrop_gain is not None: cfg.scene.surroundings.texture_gain = a.backdrop_gain
if a.area: cfg.sampling.area = tuple(a.area)
scene = PickCubeScene(a.num_envs, "cuda:0", cfg.cube, cfg.scene)
gen = torch.Generator(device=scene.device).manual_seed(a.seed)
xy_yaw = sample_cube_poses(scene.num_envs, scene, cfg, "l", gen, scene.device)
scene.reset(xy_yaw, gen)
for _ in range(30):
    scene.step()

os.makedirs(a.out, exist_ok=True)


def label(env):
    d = scene.dr_info[env]
    b, t, l = d.get("backdrop", {}), d.get("table", {}), d.get("lights", {})
    bt = b.get("variant") or (f"{b.get('floor')}/{b.get('walls')}" if b.get("mode") == "texture" else "off")
    tt = t.get("texture") or t.get("mode", "")
    return f"{env}: bg {bt} | table {tt} | lights {l.get('mode', '')}"


def grid(images, cols=4):
    tiles = []
    for env, img in enumerate(images):
        im = Image.fromarray(img)
        ImageDraw.Draw(im).rectangle([0, im.height - 14, im.width, im.height], fill=(0, 0, 0))
        ImageDraw.Draw(im).text((3, im.height - 13), label(env), fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)


head = scene.head_image().cpu().numpy()
wrist = scene.wrist_images()["observation.images.rgb.cam_left_wrist"].cpu().numpy()
Image.fromarray(grid(head)).save(os.path.join(a.out, "head_grid.png"))
Image.fromarray(grid(wrist, cols=8)).save(os.path.join(a.out, "wrist_grid.png"))
json.dump({"cube_xy_yaw": xy_yaw.tolist(), "dr": scene.dr_info,
           "table_mean_grey": [round(float(h[250:, 150:520].mean()), 1) for h in head]},
          open(os.path.join(a.out, "dr.json"), "w"), indent=1)
for env in range(scene.num_envs):
    print(f"[PROBE] {label(env)}  table grey {head[env][250:, 150:520].mean():.0f}")
print("[PROBE] done")
