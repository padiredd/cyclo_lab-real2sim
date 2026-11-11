"""Render the mesh drawer unit next to the user's photos and check its physics.

The unit stands on the sim table (x 0.80, facing the robot), top drawer fully open, middle half open, bottom closed; a
block is dropped into the open top drawer. Sheet rows (photo | render): front (IMG 1), top three-quarter (IMG 3), back
with the X-brace (IMG 4); then sim only: side view of the open drawers | the robot's head camera.
Physics check (printed as [PROBE]): drawer joints hold the positions they were reset to, the block rests on the
drawer floor, the frame does not move (fixed base), and a 10 N pull slides the bottom drawer out to its 9 in stop.
Run (container, repo root):
  real2sim/run.sh --gpu 5 --name drawer_preview real2sim/assets/drawer_unit/preview_drawer.py
-> data_local/outputs/real2sim/assets/drawer_unit/drawer_preview.png
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="data_local/outputs/real2sim/assets/drawer_unit/drawer_preview.png")
p.add_argument("--photos", default="data_local/drawer_unit_photos")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
app = AppLauncher(a).app

import numpy as np   # noqa: E402
import torch   # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402
import isaaclab.sim as sim_utils   # noqa: E402
from isaaclab.sensors import CameraCfg   # noqa: E402
from real2sim.common.collect_config import CollectConfig   # noqa: E402
from real2sim.assets.drawer_unit.drawer_assets import TRAVEL, drawer_unit_cfg   # noqa: E402
from real2sim.common.scene import PickCubeScene   # noqa: E402

dev = "cuda:0"
W, H = 600, 800
T = 0.7256                                   # table top: the unit stands on it
C = (0.80, 0.0)                              # unit centre (env frame); yaw 180 -> its front faces the robot (-x)
OPEN = (TRAVEL, 0.11, 0.0)                   # top, middle, bottom
VIEWS = {   # name: (eye, target, focal mm), env frame
    "front": ((C[0] - 0.60, C[1] - 0.62, T + 1.00), (C[0], C[1], T + 0.24), 26.0),   # from above the robot's right arm (yaml start pose), looking down at the front
    "top34": ((C[0] - 0.62, C[1] - 0.50, T + 1.25), (C[0], C[1], T + 0.33), 28.0),
    "back34": ((C[0] + 0.75, C[1] + 0.55, T + 1.05), (C[0], C[1], T + 0.30), 28.0),
    "side_open": ((C[0] - 0.25, C[1] - 1.05, T + 0.75), (C[0] - 0.08, C[1], T + 0.33), 30.0),
}


def add(env_cfg):
    env_cfg.scene.drawer_unit = drawer_unit_cfg(C, yaw_deg=180.0, z=T, fixed=True, open_m=OPEN)
    for name, (_, _, f) in VIEWS.items():
        setattr(env_cfg.scene, f"cam_{name}", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/cam_{name}", update_period=0.0, height=H, width=W, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=f, horizontal_aperture=20.955, clipping_range=(0.01, 50.0))))


cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
scene = PickCubeScene(1, dev, cfg.cube, cfg.scene, cfg_hook=add)
isc, org = scene.unwrapped.scene, scene.origins
unit = isc["drawer_unit"]
print(f"[PROBE] joints {unit.joint_names}, limits {unit.data.joint_pos_limits[0].cpu().numpy().round(4).tolist()}, "
      f"bodies {unit.body_names}")
for name, (eye, tgt, _) in VIEWS.items():
    isc[f"cam_{name}"].set_world_poses_from_view(org + torch.tensor(eye, device=dev), org + torch.tensor(tgt, device=dev))
scene.reset(torch.tensor([[0.45, 0.35, 0.0]], device=dev))      # block parked on the table first
# the env's reset only resets the robot: open the drawers explicitly (a task would do the same, or use init_state via
# the articulation's reset events)
q0 = torch.tensor([OPEN], device=dev)
unit.write_joint_state_to_sim(q0, torch.zeros_like(q0)); unit.reset()
for _ in range(30):
    scene.step()
# drop the block into the open top drawer: the drawer's centre is TRAVEL in front of the frame's rest position
top_floor_z = T + 0.372                                           # build_drawer_usd: floors z 0.372, 0.222, 0.071
drawer_x = C[0] - (0.0134 + TRAVEL)                               # rest centre x 0.0134 (local) -> toward the robot
pose = torch.zeros(1, 7, device=dev)
pose[0, :3] = org[0] + torch.tensor([drawer_x, C[1], top_floor_z + 0.12], device=dev); pose[0, 3] = 1.0
scene.cube.write_root_pose_to_sim(pose); scene.cube.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
for _ in range(90):
    scene.step()
q = unit.data.joint_pos[0].cpu().numpy()
root = (unit.data.root_pos_w[0] - org[0]).cpu().numpy()
cube_z = float(scene.cube.data.root_pos_w[0, 2] - org[0, 2])
print(f"[PROBE] after settling: joints {q.round(4).tolist()} (set {[round(o, 4) for o in OPEN]}); frame at "
      f"{root.round(4).tolist()} (set {C + (T,)}); block z {cube_z:.4f} = floor {top_floor_z:.4f} + "
      f"{cube_z - top_floor_z:.4f} (expect ~0.004 collider + half block {cfg.cube.size[2] / 2:.4f})")
shots = {n: isc[f"cam_{n}"].data.output["rgb"][0, ..., :3].cpu().numpy() for n in VIEWS}
shots["head"] = scene.head_image()[0].cpu().numpy()
# pull test: 10 N on the bottom drawer for 1.5 s -> it should slide out to the 9 in stop
k = unit.joint_names.index("drawer_bottom")
eff = torch.zeros(1, unit.num_joints, device=dev); eff[0, k] = 10.0
trace = []
for t in range(45):                                               # scene.step = 1/30 s (sim dt 1/60, decimation 2)
    unit.set_joint_effort_target(eff); unit.write_data_to_sim()
    scene.step()
    if t < 6 or t % 15 == 14:
        trace.append((round((t + 1) / 30, 3), round(float(unit.data.joint_pos[0, k]), 4)))
print(f"[PROBE] 10 N pull on drawer_bottom (damping 20 N s/m -> 0.5 m/s terminal), (t s, x m): {trace} (stop {TRAVEL:.4f})")
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
except OSError:
    font = ImageFont.load_default()


def fit(img, h):
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    return img.resize((round(img.width * h / img.height), h))


rows = [("photo 1: front", f"{a.photos}/img1.jpg", "sim: front (top open, middle half)", "front"),
        ("photo 3: from above", f"{a.photos}/img3.jpg", "sim: from above", "top34"),
        ("photo 4: back, X-brace", f"{a.photos}/img4.jpg", "sim: back", "back34"),
        ("sim: side, drawers open", "@side_open", "sim: robot head camera", "head")]
tiles = []
for lab_a, left, lab_b, right in rows:
    if left.startswith("@"):
        Lt = fit(shots[left[1:]], H)
    elif os.path.exists(left):
        Lt = fit(Image.open(left).convert("RGB"), H)
    else:
        Lt = Image.new("RGB", (W, H), (200, 200, 200))
    R = fit(shots[right], H)
    row = Image.new("RGB", (Lt.width + R.width + 10, H), (252, 252, 251))
    row.paste(Lt, (0, 0)); row.paste(R, (Lt.width + 10, 0))
    dr = ImageDraw.Draw(row)
    for x, lab in ((0, lab_a), (Lt.width + 10, lab_b)):
        dr.rectangle([x, 0, x + 12 * len(lab) + 12, 30], fill=(0, 0, 0)); dr.text((x + 6, 4), lab, fill=(255, 255, 255), font=font)
    tiles.append(row)
pairs = [tiles[i:i + 2] for i in range(0, len(tiles), 2)]
Wt = max(sum(t.width for t in pr) + 10 * (len(pr) - 1) for pr in pairs)
sheet = Image.new("RGB", (Wt, len(pairs) * (H + 10)), (252, 252, 251))
for kk, pr in enumerate(pairs):
    x = 0
    for t in pr:
        sheet.paste(t, (x, kk * (H + 10))); x += t.width + 10
sheet.save(a.out)
print(f"[PROBE] wrote {a.out}")
print("[PROBE] done", flush=True)
os._exit(0)
