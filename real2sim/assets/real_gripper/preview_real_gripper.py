"""Static check of the real-gripper scene: robot at the yaml start, block at the sampling centre, board on. Saves the
left/right wrist, head and a front close-up of the left gripper, and prints where the fingertips are: the midpoint of
the two pad faces (or the Rev 0 inner faces without pads) at the tip, its height above the table, and the gap between
the faces.
Run (one variant per GPU):
    real2sim/run.sh --gpu 4 --name rg_bg2 real2sim/assets/real_gripper/preview_real_gripper.py --tag bg2
    real2sim/run.sh --gpu 5 --name rg_sg2 real2sim/assets/real_gripper/preview_real_gripper.py --tag sg2_pads_29in --robot sg2 --rev1_pads --table_29in
Output: data_local/outputs/real2sim/assets/real_gripper/preview/<tag>/{wrist_left,wrist_right,head,closeup}.png, tips.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--robot", choices=("bg2", "sg2"), default="bg2")
p.add_argument("--rev1_pads", action="store_true")
p.add_argument("--table_29in", action="store_true")
p.add_argument("--cad_gripper", action="store_true", help="ROBOTIS CAD gripper visuals (cad/make_cad_layer.py), SG2 only")
p.add_argument("--wrist_calib", action="store_true", help="wrist camera corrections from wrist_calib/")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from real2sim.common.collect_config import TABLE_29IN_RAISE, BoardConfig, CollectConfig  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

from real2sim.assets.real_gripper import make_pad_layer as pad  # noqa: E402  pad geometry in the finger link frame

cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
cfg.scene.robot = a.robot
cfg.scene.rev1_pads = a.rev1_pads and not a.cad_gripper
cfg.scene.cad_gripper = a.cad_gripper
if a.wrist_calib:
    cfg.scene.wrist_calib = os.path.join(HERE, "wrist_calib")
cfg.scene.table_raise = TABLE_29IN_RAISE if a.table_29in else 0.0


def add_closeup(env_cfg):
    """A world-fixed camera 45 cm in front of the left gripper at the yaml start, looking back at the robot, so both
    fingers are side by side as in the user's photo."""
    env_cfg.scene.closeup_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/closeup_cam", update_period=0.0, height=480, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.99, 0.215, 0.95), rot=(0.0, 0.0, 0.0, 1.0), convention="world"))


scene = PickCubeScene(1, "cuda:0", cfg.cube, cfg.scene, cfg_hook=add_closeup)
cx, cy = cfg.sampling.centre
scene.reset(torch.tensor([[cx, cy, 0.0]], device=scene.device))
for _ in range(90):   # the renderer keeps a ghost of the block's spawn spot for ~3 s
    scene.step()

out = os.path.join(HERE, "..", "..", "..", "data_local/outputs/real2sim", "assets", "real_gripper", "preview", a.tag)
os.makedirs(out, exist_ok=True)
w = scene.wrist_images()
Image.fromarray(w["observation.images.rgb.cam_left_wrist"][0].cpu().numpy()).save(os.path.join(out, "wrist_left.png"))
Image.fromarray(w["observation.images.rgb.cam_right_wrist"][0].cpu().numpy()).save(os.path.join(out, "wrist_right.png"))
Image.fromarray(scene.head_image()[0].cpu().numpy()).save(os.path.join(out, "head.png"))
Image.fromarray(scene.unwrapped.scene["closeup_cam"].data.output["rgb"][0, ..., :3].cpu().numpy()).save(
    os.path.join(out, "closeup.png"))

# fingertip faces: the pad face (or the Rev 0 inner face) at the very tip, in each finger link's frame
face = pad.INNER_FACE + (pad.PLATE_PROUD + pad.FACE_THICK if a.rev1_pads else 0.0)
r, origin = scene.robot, scene.origins[0]
res = {"robot": a.robot, "rev1_pads": a.rev1_pads, "table_top_z": scene.table_top_z,
       "gripper_joint1": {s: float(scene.gripper_joint1(s)[0]) for s in "lr"}}
for side in "lr":
    pts = []
    for finger, sgn in pad.FINGERS.items():
        bid = r.find_bodies(f"gripper_{side}_{finger}")[0][0]
        local = torch.tensor([[0.0, sgn * face, pad.Z1 if a.rev1_pads else 0.040]], device=scene.device)
        pts.append(mu.quat_apply(r.data.body_quat_w[0:1, bid], local)[0] + r.data.body_pos_w[0, bid] - origin)
    mid = (pts[0] + pts[1]) / 2
    res[side] = {"tip_midpoint_env": [round(float(v), 4) for v in mid],
                 "tip_height_above_table_m": round(float(mid[2]) - scene.table_top_z, 4),
                 "face_gap_m": round(float((pts[0] - pts[1]).norm()), 4)}
    for cam in (f"{'left' if side == 'l' else 'right'}_wrist_cam",):
        res[side]["wrist_cam_env"] = [round(float(v), 4) for v in scene.unwrapped.scene[cam].data.pos_w[0] - origin]
json.dump(res, open(os.path.join(out, "tips.json"), "w"), indent=1)
print(f"[PROBE] {a.tag}: {json.dumps(res)}")
print("[PROBE] done")
