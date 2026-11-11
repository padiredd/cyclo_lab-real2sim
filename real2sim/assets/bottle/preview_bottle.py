"""Render the LYTE bottle and cap on the sim table next to the user's photos (data_local/bottle_cap_photos/).

Rows (photo | render): the bottle without its cap from the front, slightly above (bottle_lyte_28oz.jpg); the neck with
the tamper band and threads (neck_finish.jpg); the cap from the side (cap_side.jpg); the cap upside down, inside
(cap_inside.jpg); then sim only: the bottle with the cap screwed on (the articulation) | the robot's head camera, and the
left wrist camera. Physics check: everything settles upright, the articulated cap stays seated.
Run (container, repo root):
  real2sim/run.sh --gpu 4 --name bottle_cap_preview real2sim/assets/bottle/preview_bottle.py
-> data_local/outputs/real2sim/assets/bottle/lyte_preview.png
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="data_local/outputs/real2sim/assets/bottle/lyte_preview.png")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
app = AppLauncher(a).app

import numpy as np   # noqa: E402
import torch   # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402
import isaaclab.sim as sim_utils   # noqa: E402
import isaaclab.utils.math as mu   # noqa: E402
from isaaclab.sensors import CameraCfg   # noqa: E402
from real2sim.common.collect_config import CollectConfig   # noqa: E402
from real2sim.assets.bottle.lyte_assets import bottle_cap_cfg, bottle_cfg, cap_cfg, enable_glass   # noqa: E402
from real2sim.common.scene import PickCubeScene   # noqa: E402
from real2sim.assets.bottle.screw import ScrewModel   # noqa: E402

dev = "cuda:0"
W, H = 600, 800
T = 0.7256
CAPPED, ALONE, CAP_UP, CAP_INV = (0.48, 0.19), (0.62, 0.40), (0.62, 0.06), (0.62, -0.04)
YAW180 = (0.0, 0.0, 0.0, 1.0)                    # the label's front (u = 0.5) faces +x, toward the cameras
INVERT = (0.0, 1.0, 0.0, 0.0)                    # 180 deg about x: the cap upside down, rim up
VIEWS = {   # name: (eye, target, focal mm) env frame
    "bottle_front": ((ALONE[0] + 0.40, ALONE[1] - 0.02, T + 0.30), (ALONE[0], ALONE[1], T + 0.11), 38.0),
    "neck": ((ALONE[0] + 0.11, ALONE[1] - 0.02, T + 0.225), (ALONE[0], ALONE[1], T + 0.197), 35.0),
    "cap_side": ((CAP_UP[0] + 0.11, CAP_UP[1], T + 0.012), (CAP_UP[0], CAP_UP[1], T + 0.0055), 30.0),
    "cap_inside": ((CAP_INV[0] + 0.09, CAP_INV[1] + 0.005, T + 0.10), (CAP_INV[0], CAP_INV[1], T + 0.008), 30.0),
    "capped": ((CAPPED[0] + 0.40, CAPPED[1] - 0.04, T + 0.26), (CAPPED[0], CAPPED[1], T + 0.12), 38.0),
    "capped_top": ((CAPPED[0] + 0.07, CAPPED[1] - 0.02, T + 0.40), (CAPPED[0], CAPPED[1], T + 0.20), 30.0),
}


def add(env_cfg):
    enable_glass(env_cfg)
    env_cfg.scene.bottle_cap = bottle_cap_cfg(CAPPED, yaw_quat=YAW180)
    env_cfg.scene.bottle_alone = bottle_cfg(ALONE, yaw_quat=YAW180)
    env_cfg.scene.cap_up = cap_cfg(CAP_UP, prim_path="{ENV_REGEX_NS}/CapUp")
    env_cfg.scene.cap_inv = cap_cfg(CAP_INV, yaw_quat=INVERT, z=T + 0.0115, prim_path="{ENV_REGEX_NS}/CapInv")
    for name, (_, _, f) in VIEWS.items():
        setattr(env_cfg.scene, f"cam_{name}", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/cam_{name}", update_period=0.0, height=H, width=W, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=f, horizontal_aperture=20.955, clipping_range=(0.01, 50.0))))


cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
scene = PickCubeScene(1, dev, cfg.cube, cfg.scene, cfg_hook=add)
isc, org = scene.unwrapped.scene, scene.origins
model = ScrewModel(isc["bottle_cap"]); model.attach(isc)
for name, (eye, tgt, _) in VIEWS.items():
    isc[f"cam_{name}"].set_world_poses_from_view(org + torch.tensor(eye, device=dev), org + torch.tensor(tgt, device=dev))
scene.reset(torch.tensor([[1.15, 0.9, 0.0]], device=dev))
model.reset()
for _ in range(30):
    scene.step()


def report(name, pos, quat):
    up = mu.quat_apply(quat[None], torch.tensor([[0.0, 0, 1]], device=dev))[0]
    print(f"[PROBE] {name}: z {float(pos[2] - org[0, 2]):.4f} (table {scene.table_top_z:.4f}), tilt "
          f"{math.degrees(math.acos(float(up[2].clamp(-1, 1)))):.1f} deg")


bc = isc["bottle_cap"].data
report("capped bottle", bc.body_pos_w[0, 0], bc.body_quat_w[0, 0])
turn, rise, rel = model.state()
print(f"[PROBE] screwed cap: turn {float(turn[0]):.2f} deg, rise {float(rise[0]) * 1000:.2f} mm, cap rim z "
      f"{float(bc.body_pos_w[0, 2, 2] - bc.body_pos_w[0, 0, 2]):.4f} above the bottle bottom (seat 0.2010)")
for n in ("bottle_alone", "cap_up", "cap_inv"):
    report(n, isc[n].data.root_pos_w[0], isc[n].data.root_quat_w[0])
shots = {n: isc[f"cam_{n}"].data.output["rgb"][0, ..., :3].cpu().numpy() for n in VIEWS}
shots["head"] = scene.head_image()[0].cpu().numpy()
shots["wrist"] = scene.wrist_images()["observation.images.rgb.cam_left_wrist"][0].cpu().numpy()
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
except OSError:
    font = ImageFont.load_default()


def fit(img, h):
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    return img.resize((round(img.width * h / img.height), h))


P = "data_local/bottle_cap_photos"
rows = [("photo: bottle", f"{P}/bottle_lyte_28oz.jpg", "sim: bottle (cap off)", "bottle_front"),
        ("photo: neck finish", f"{P}/neck_finish.jpg", "sim: neck, tamper band", "neck"),
        ("photo: cap side", f"{P}/cap_side.jpg", "sim: cap side", "cap_side"),
        ("photo: cap inside", f"{P}/cap_inside.jpg", "sim: cap upside down", "cap_inside"),
        ("sim: cap screwed on", "@capped", "sim: from above (as a wrist camera)", "capped_top"),
        ("sim: head camera", "@head", "sim: left wrist camera", "wrist")]
tiles = []
for lab_a, left, lab_b, right in rows:
    L = fit(shots[left[1:]], H) if left.startswith("@") else fit(Image.open(left).convert("RGB"), H)
    R = fit(shots[right], H) if right else Image.new("RGB", (1, H), (252, 252, 251))
    row = Image.new("RGB", (L.width + R.width + 10, H), (252, 252, 251))
    row.paste(L, (0, 0)); row.paste(R, (L.width + 10, 0))
    dr = ImageDraw.Draw(row)
    for x, lab in ((0, lab_a), (L.width + 10, lab_b)):
        if lab:
            dr.rectangle([x, 0, x + 12 * len(lab) + 12, 30], fill=(0, 0, 0)); dr.text((x + 6, 4), lab, fill=(255, 255, 255), font=font)
    tiles.append(row)
pairs = [tiles[i:i + 2] for i in range(0, len(tiles), 2)]     # two rows side by side
Wt = max(sum(t.width for t in pr) + 10 * (len(pr) - 1) for pr in pairs)
sheet = Image.new("RGB", (Wt, len(pairs) * (H + 10)), (252, 252, 251))
for k, pr in enumerate(pairs):
    x = 0
    for t in pr:
        sheet.paste(t, (x, k * (H + 10))); x += t.width + 10
sheet.save(a.out)
print(f"[PROBE] wrote {a.out}")
print("[PROBE] done", flush=True)
os._exit(0)
