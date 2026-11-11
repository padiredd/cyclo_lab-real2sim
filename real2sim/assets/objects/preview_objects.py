"""Render the object (--object can | cup | bottle) and the tray on the sim table next to the user's photos, side by side.

Rows (photo | render): the object (can: from the side, can_pepsi_mini.jpg; cup: from above, cup_top_3p5in.jpg, plus a
side view; bottle: from the side, bottle_bodyarmor_28oz.jpg, then with the cap lifted off and standing beside it), the tray from above (tray_top.jpg), the tray at an angle from the table edge (tray_on_table_11in.jpg); last
row: the robot's head and left wrist cameras at the yaml start. Also checks the physics: both settle upright.
Run (inside the container, from the repo root):
  real2sim/run.sh --gpu 5 --name can_tray_asset_preview real2sim/assets/objects/preview_objects.py
-> data_local/outputs/real2sim/assets/objects/asset_preview.png
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse, math, os, sys
HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--object", choices=("can", "cup", "bottle"), default="cup")
p.add_argument("--can_xy", type=float, nargs=2, default=[0.48, 0.19], help="object position (m)")
p.add_argument("--tray_xy", type=float, nargs=2, default=[0.53, -0.06])
p.add_argument("--out", default="data_local/outputs/real2sim/assets/objects/asset_preview.png")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
app = AppLauncher(a).app
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import isaaclab.sim as sim_utils
import isaaclab.utils.math as mu
from isaaclab.sensors import CameraCfg
from real2sim.assets.objects.objects import CAP_SEAT_Z, bottle_cfg, can_cfg, cap_cfg, cup_cfg, tray_cfg
from real2sim.common.collect_config import CollectConfig
from real2sim.common.scene import PickCubeScene
dev = "cuda:0"
W, H = 640, 480
OBJ_H = {"can": 0.104, "cup": 0.140, "bottle": 0.210}[a.object]     # m, the views back off for taller objects
TABLE = 0.7256
VIEWS = {   # name: (eye, target, focal length mm) in the env frame
    "obj_side": ((a.can_xy[0] + 0.40 + 1.3 * (OBJ_H - 0.104), a.can_xy[1] - 0.08, TABLE + 0.6 * OBJ_H + 0.05),
                 (a.can_xy[0], a.can_xy[1], TABLE + 0.6 * OBJ_H), 30.0),
    "obj_top": ((a.can_xy[0] + 0.001, a.can_xy[1], TABLE + OBJ_H + 0.29), (a.can_xy[0], a.can_xy[1], TABLE + 0.5 * OBJ_H), 24.0),
    "tray_top": ((a.tray_xy[0] + 0.001, a.tray_xy[1], 1.33), (a.tray_xy[0], a.tray_xy[1], 0.73), 16.0),
    "tray_angle": ((a.tray_xy[0] - 0.42, a.tray_xy[1] - 0.05, 1.12), (a.tray_xy[0], a.tray_xy[1], 0.74), 18.0),
}


def add_objects(env_cfg):
    env_cfg.scene.obj = {"can": can_cfg, "cup": cup_cfg, "bottle": bottle_cfg}[a.object](tuple(a.can_xy))
    if a.object == "bottle":                                    # label front faces the robot; turn it to the side camera
        env_cfg.scene.obj.init_state.rot = (0.0, 0.0, 0.0, 1.0)
        env_cfg.scene.cap = cap_cfg(tuple(a.can_xy))
    env_cfg.scene.tray = tray_cfg(tuple(a.tray_xy))
    for name, (_, _, f) in VIEWS.items():
        setattr(env_cfg.scene, f"cam_{name}", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/cam_{name}", update_period=0.0, height=H, width=W, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=f, horizontal_aperture=20.955, clipping_range=(0.01, 50.0))))


cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
scene = PickCubeScene(1, dev, cfg.cube, cfg.scene, cfg_hook=add_objects)
org = scene.origins
for name, (eye, tgt, _) in VIEWS.items():
    scene.unwrapped.scene[f"cam_{name}"].set_world_poses_from_view(org + torch.tensor(eye, device=dev), org + torch.tensor(tgt, device=dev))
scene.reset(torch.tensor([[1.15, 0.6, 0.0]], device=dev))         # block parked out of view
for _ in range(30):
    scene.step()
for obj in ("obj", "tray"):
    d = scene.unwrapped.scene[obj].data
    z = float(d.root_pos_w[0, 2] - org[0, 2]); up = mu.quat_apply(d.root_quat_w[0:1], torch.tensor([[0.0, 0, 1]], device=dev))[0]
    print(f"[PROBE] {obj}: settled at z {z:.4f} (table {scene.table_top_z:.4f}), tilt {math.degrees(math.acos(float(up[2].clamp(-1, 1)))):.1f} deg, "
          f"xy {[round(float(v), 3) for v in d.root_pos_w[0, :2] - org[0, :2]]}")

shots = {name: scene.unwrapped.scene[f"cam_{name}"].data.output["rgb"][0, ..., :3].cpu().numpy() for name in VIEWS}
if a.object == "bottle":   # the cap: report its seat on the neck, then lift it off and stand it on the table beside the bottle
    cap = scene.unwrapped.scene["cap"]
    seat = float(cap.data.root_pos_w[0, 2] - org[0, 2]) - scene.table_top_z
    print(f"[PROBE] cap: seated {seat:.4f} m above the table (expected {CAP_SEAT_Z:.4f}), "
          f"xy offset from the bottle {[round(float(v) * 1000, 1) for v in cap.data.root_pos_w[0, :2] - scene.unwrapped.scene['obj'].data.root_pos_w[0, :2]]} mm")
    pose = torch.tensor([[a.can_xy[0] - 0.02, a.can_xy[1] - 0.085, scene.table_top_z + 0.001, 1.0, 0.0, 0.0, 0.0]], device=dev)
    pose[0, :3] += org[0]
    cap.write_root_pose_to_sim(pose); cap.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    for _ in range(30):
        scene.step()
    print(f"[PROBE] cap on the table: z {float(cap.data.root_pos_w[0, 2] - org[0, 2]) - scene.table_top_z:.4f} m; "
          f"bottle z {float(scene.unwrapped.scene['obj'].data.root_pos_w[0, 2] - org[0, 2]) - scene.table_top_z:.4f} m")
    shots["cap_off"] = scene.unwrapped.scene["cam_obj_side"].data.output["rgb"][0, ..., :3].cpu().numpy()
shots["head"] = scene.head_image()[0].cpu().numpy()
shots["wrist"] = scene.wrist_images()["observation.images.rgb.cam_left_wrist"][0].cpu().numpy()
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except OSError:
    font = ImageFont.load_default()


def fit(img, h):
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    return img.resize((round(img.width * h / img.height), h))


first = {"can": [("photo: can", "data_local/can_tray_photos/can_pepsi_mini.jpg", "sim: can", "obj_side")],
         "cup": [("photo: cup from above", "data_local/can_tray_photos/cup_top_3p5in.jpg", "sim: cup from above", "obj_top"),
                 ("sim: cup from the side", "@obj_side", "", None)],
         "bottle": [("photo: bottle", "data_local/can_tray_photos/bottle_bodyarmor_28oz.jpg", "sim: bottle", "obj_side"),
                    ("sim: cap lifted off, standing beside the bottle", "@cap_off", "", None)]}[a.object]
rows = first + [
        ("photo: tray from above", "data_local/can_tray_photos/tray_top.jpg", "sim: tray from above", "tray_top"),
        ("photo: tray on the table", "data_local/can_tray_photos/tray_on_table_11in.jpg", "sim: tray at an angle", "tray_angle"),
        ("sim: head camera", None, "sim: left wrist camera", None)]
tiles = []
for lab_a, photo, lab_b, view in rows:
    if photo is not None and photo.startswith("@"):
        left = right = fit(shots[photo[1:]], H)
        right = Image.new("RGB", (1, H), (252, 252, 251))
    elif photo is not None:
        left, right = fit(Image.open(photo).convert("RGB"), H), fit(shots[view], H)
    else:
        left, right = fit(shots["head"], H), fit(shots["wrist"], H)
    row = Image.new("RGB", (left.width + right.width + 10, H), (252, 252, 251))
    row.paste(left, (0, 0)); row.paste(right, (left.width + 10, 0))
    dr = ImageDraw.Draw(row)
    for x, lab in ((0, lab_a), (left.width + 10, lab_b)) if lab_b else ((0, lab_a),):
        dr.rectangle([x, 0, x + 12 * len(lab) + 10, 28], fill=(0, 0, 0)); dr.text((x + 6, 4), lab, fill=(255, 255, 255), font=font)
    tiles.append(row)
Wt = max(t.width for t in tiles)
sheet = Image.new("RGB", (Wt, sum(t.height + 10 for t in tiles)), (252, 252, 251))
y = 0
for t in tiles:
    sheet.paste(t, (0, y)); y += t.height + 10
sheet.save(a.out)
print(f"[PROBE] wrote {a.out}")
print("[PROBE] done", flush=True); os._exit(0)
