"""Standard real-vs-sim comparison with the wrist cameras exactly at the ROBOTIS URDF mount (no yaw tweak): left/right
wrist at the yaml start, and straight-on "photos" of the left gripper from both sides of its base frame (camera 2 m
out along +-x, 200 mm lens = nearly flat, upright along the gripper, like the user's photo).
Run (one GPU):
    real2sim/run.sh --gpu 4 --name rg_photo' real2sim/assets/real_gripper/calibration/photo_compare.py
Output: data_local/outputs/real2sim/assets/real_gripper/photo_compare/{wrist_left,wrist_right,gripper_px,gripper_nx}.png;
compose with compose_photo_compare.py (host).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher  # noqa: E402

CAD = "--cad" in sys.argv   # ROBOTIS CAD gripper visuals (cad/make_cad_layer.py) instead of the Rev 0 meshes + pads
app = AppLauncher(headless=True, enable_cameras=True).app

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from real2sim.common.collect_config import TABLE_29IN_RAISE, BoardConfig, CollectConfig  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

cfg = CollectConfig(arm="l")
cfg.scene.board = BoardConfig()
cfg.scene.robot = "sg2"
cfg.scene.rev1_pads = not CAD
cfg.scene.cad_gripper = CAD
cfg.scene.table_raise = TABLE_29IN_RAISE
cfg.scene.wrist_yaw_deg = 0.0     # exactly the ROBOTIS mount


def add_photo_cam(env_cfg):
    env_cfg.scene.photo_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/photo_cam", update_period=0.0, height=1600, width=1200, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=200.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)),
        offset=CameraCfg.OffsetCfg(pos=(2.0, 0.0, 2.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"))


scene = PickCubeScene(1, "cuda:0", cfg.cube, cfg.scene, cfg_hook=add_photo_cam)
cx, cy = cfg.sampling.centre
scene.reset(torch.tensor([[cx + 0.25, cy + 0.25, 0.0]], device=scene.device))   # block out of the wrist views
for _ in range(90):
    scene.step()

out = os.path.join(HERE, "..", "..", "..", "..", "data_local/outputs/real2sim", "assets", "real_gripper", "photo_compare_cad" if CAD else "photo_compare")
os.makedirs(out, exist_ok=True)
w = scene.wrist_images()
Image.fromarray(w["observation.images.rgb.cam_left_wrist"][0].cpu().numpy()).save(os.path.join(out, "wrist_left.png"))
Image.fromarray(w["observation.images.rgb.cam_right_wrist"][0].cpu().numpy()).save(os.path.join(out, "wrist_right.png"))

r = scene.robot
bid = r.find_bodies("arm_l_link7")[0][0]          # the gripper base is merged into link7 (fixed joint)
R7 = mu.matrix_from_quat(r.data.body_quat_w[0:1, bid])[0]
R = R7 @ torch.diag(torch.tensor([1.0, -1.0, -1.0], device=R7.device))    # gripper_l_joint rpy (0, pi, pi)
p = r.data.body_pos_w[0, bid] + R7 @ torch.tensor([0.0, 0.0, -0.078], device=R7.device)
centre = p + R[:, 2] * 0.045                          # mid-height of the gripper (base z 0..116 mm)
cam = scene.unwrapped.scene["photo_cam"]
for tag, sgn in (("px", 1.0), ("nx", -1.0)):
    pos = centre + sgn * R[:, 0] * 2.0   # 2 m with a 200 mm lens: nearly orthographic, ~21 x 28 cm field
    fwd = -sgn * R[:, 0]                              # look back at the gripper
    up = -R[:, 2]                                     # wrist at the top of the image, fingers pointing down
    left = torch.linalg.cross(up, fwd)
    M = torch.stack([fwd, left, up], 1)               # camera "world" convention: +x forward, +z up
    cam.set_world_poses(pos.unsqueeze(0), mu.quat_from_matrix(M.unsqueeze(0)), convention="world")
    for _ in range(8):
        scene.step()
    Image.fromarray(cam.data.output["rgb"][0, ..., :3].cpu().numpy()).save(os.path.join(out, f"gripper_{tag}.png"))
print("[PROBE] gripper joint1", float(scene.gripper_joint1("l")[0]))
print("[PROBE] done")
