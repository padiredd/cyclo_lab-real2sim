"""Board preview: the pick-cube scene with the far-edge foam board (BoardConfig), rendered from the head camera, the
left wrist camera and a phone-like camera roughly where the real photo was taken (standing past the table's left end,
looking down along the far edge). Also prints the table's and the board's world bounds to check that the board stands
on the table top at the far edge.
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/analysis/preview_board.py preview_board --lean 20'
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--lean", type=float, default=20.0, help="Board lean from vertical (deg), top away from the robot.")
p.add_argument("--edge_x", type=float, help="Override BoardConfig.edge_x (m).")
p.add_argument("--face", type=float, help="Override the face grey level (linear RGB).")
p.add_argument("--tag", default="", help="Suffix for the output file names.")
p.add_argument("--no_board", action="store_true", help="Render the scene without the board (for comparison).")
p.add_argument("--eye", type=float, nargs=3, default=[1.05, 1.60, 1.45], help="Phone camera position (env frame, m).")
p.add_argument("--target", type=float, nargs=3, default=[1.30, 0.90, 0.74], help="Phone camera look-at point.")
p.add_argument("--out", default="data_collection/analysis/board")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import imageio.v3 as iio
import numpy as np
import torch
import omni.usd
from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

from collect_config import BoardConfig, CollectConfig
from scene import PickCubeScene

PHONE = {"name": "phone_cam", "width": 600, "height": 800}


def add_phone_camera(env_cfg):
    # portrait phone main camera: ~56 deg across the short side (26 mm-equivalent lens)
    setattr(env_cfg.scene, PHONE["name"], CameraCfg(
        prim_path="{ENV_REGEX_NS}/PhoneCam", update_period=0.0, height=PHONE["height"], width=PHONE["width"],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=19.7, horizontal_aperture=20.955, clipping_range=(0.05, 20.0))))


def bounds(path):
    stage = omni.usd.get_context().get_stage()
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return [round(v, 4) for v in r.GetMin()], [round(v, 4) for v in r.GetMax()]


cfg = CollectConfig(arm="l")
if not a.no_board:
    cfg.scene.board = BoardConfig(lean_deg=a.lean)
    if a.edge_x is not None: cfg.scene.board.edge_x = a.edge_x
    if a.face is not None: cfg.scene.board.face_color = (a.face,) * 3
scene = PickCubeScene(1, "cuda:0", cfg.cube, cfg.scene, cfg_hook=add_phone_camera)
scene.reset(torch.tensor([[*cfg.sampling.centre, 0.0]], device=scene.device))
cam = scene.unwrapped.scene[PHONE["name"]]
o = scene.origins
cam.set_world_poses_from_view(torch.tensor([a.eye], device=scene.device) + o,
                              torch.tensor([a.target], device=scene.device) + o)
for _ in range(20):   # let the renderer catch up with the moved camera
    scene.step()

head = scene.unwrapped.scene["head_cam"].data
print("[PROBE] head cam pos (env):", [round(v, 4) for v in (head.pos_w[0] - o[0]).tolist()],
      "quat_w_ros:", [round(v, 5) for v in head.quat_w_ros[0].tolist()],
      "K:", [[round(v, 2) for v in r] for r in head.intrinsic_matrices[0].tolist()])
print("[PROBE] table bounds (min, max):", bounds("/World/envs/env_0/Table"))
# the table mesh is a draped cloth with rounded edges: where does the flat top (vertices within 5 mm of the top) end?
_stage = omni.usd.get_context().get_stage()
_top = []
for prim in Usd.PrimRange(_stage.GetPrimAtPath("/World/envs/env_0/Table")):
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        _top += [m.Transform(v) for v in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
_zmax = max(v[2] for v in _top)
_flat = [v for v in _top if v[2] > _zmax - 0.005]
for _y0, _y1 in ((-0.5, 0.5), (-2, 2)):
    _band = [v for v in _flat if _y0 < v[1] < _y1]
    print(f"[PROBE] table flat top (|y| in {_y0}..{_y1}): x {min(v[0] for v in _band):.4f}..{max(v[0] for v in _band):.4f}"
          f"  y {min(v[1] for v in _band):.4f}..{max(v[1] for v in _band):.4f}  z_top {_zmax:.4f}")
for _x in [1.18 + 0.01 * i for i in range(17)]:        # top height across the rounded far edge (|y| < 0.5)
    _zs = [v[2] for v in _top if abs(v[0] - _x) < 0.005 and abs(v[1]) < 0.5]
    print(f"[PROBE] far-edge profile x {_x:.2f}: z max {max(_zs):.4f}" if _zs else f"[PROBE] x {_x:.2f}: no vertices")
for _sgn in (1, -1):                                  # fine side-edge profile where the tape patches sit
    for _y in [0.90 + 0.005 * i for i in range(40)]:
        _zs = [v[2] for v in _top if abs(v[1] - _sgn * _y) < 0.004 and abs(v[0] - 0.875) < 0.03]
        print(f"[PROBE] patch-edge profile y {_sgn * _y:+.3f}: z max {max(_zs):.4f} n {len(_zs)}" if _zs
              else f"[PROBE] patch-edge y {_sgn * _y:+.3f}: none")
for _y in [0.90 + 0.02 * i for i in range(14)]:        # same across the side edge (x in 0.5..1.0)
    _zs = [v[2] for v in _top if abs(abs(v[1]) - _y) < 0.01 and 0.5 < v[0] < 1.0]
    print(f"[PROBE] side-edge profile |y| {_y:.2f}: z max {max(_zs):.4f}" if _zs else f"[PROBE] |y| {_y:.2f}: no vertices")
if not a.no_board:
    print("[PROBE] board bounds (min, max):", bounds("/World/envs/env_0/Board"))
tag = ("no_board" if a.no_board else f"lean{a.lean:g}") + a.tag
os.makedirs(a.out, exist_ok=True)
imgs = {"head": scene.head_image()[0], "wrist_l": scene.wrist_images()["observation.images.rgb.cam_left_wrist"][0],
        "phone": cam.data.output["rgb"][0, ..., :3]}
for k, im in imgs.items():
    path = os.path.join(a.out, f"{tag}_{k}.png")
    iio.imwrite(path, im.cpu().numpy().astype(np.uint8))
    print("[PROBE] wrote", path)
print("[PROBE] done")
