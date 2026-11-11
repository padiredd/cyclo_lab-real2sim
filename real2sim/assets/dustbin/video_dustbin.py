"""Preview + physics check + video of the pedal dustbin, free-standing on the sim table with the pedal toward the robot.
1) photo-vs-render sheet (4 fixed cameras matching the user's photos) -> analysis/dustbin_preview.png
2) video (orbit camera): the pedal is pressed by a force on the PEDAL PLATE (not a joint torque), the lid opens, a block
   is dropped in, the pedal is released and the lid falls shut; then once more -> analysis/dustbin.mp4 (+ _strip.png)
[PROBE] lines: joints/limits, lid-vs-pedal ratio (mimic), force needed, block inside, how far the free bin moved.
Run (container, repo root):
  real2sim/run.sh --gpu 5 --name dustbin_video real2sim/assets/dustbin/video_dustbin.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="data_local/outputs/real2sim/assets/dustbin/dustbin.mp4")
p.add_argument("--photos", default="data_local/dustbin_photos")
p.add_argument("--press_n", type=float, default=25.0)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
app = AppLauncher(a).app

import imageio_ffmpeg   # noqa: E402
import numpy as np   # noqa: E402
import torch   # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402
import isaaclab.sim as sim_utils   # noqa: E402
from isaaclab.sensors import CameraCfg   # noqa: E402
from real2sim.common.collect_config import CollectConfig   # noqa: E402
from real2sim.assets.dustbin.dustbin_assets import dustbin_cfg   # noqa: E402
from real2sim.common.scene import PickCubeScene   # noqa: E402

dev = "cuda:0"
W, H, FPS = 960, 720, 30
PW, PH = 600, 800
T = 0.7256
C = (0.72, 0.0)                               # bin centre; yaw 180 -> pedal toward the robot (-x), hinge at +x
ORBIT = dict(r=0.80, h=T + 0.72, deg_per_s=15.0, start_deg=215.0)
VIEWS = {   # name: (photo, eye, target, focal mm)   env frame
    "front": ("img1.jpg", (C[0] - 0.36, C[1] - 0.03, T + 0.50), (C[0], C[1], T + 0.13), 30.0),
    "back": ("img2.jpg", (C[0] + 0.33, C[1] - 0.25, T + 0.45), (C[0], C[1], T + 0.14), 30.0),
    "side": ("img3.jpg", (C[0] - 0.08, C[1] - 0.42, T + 0.46), (C[0], C[1], T + 0.13), 30.0),
    "pedal": ("img4.jpg", (C[0] - 0.26, C[1] + 0.17, T + 0.20), (C[0] - 0.11, C[1], T + 0.03), 30.0),
}


def add(env_cfg):
    env_cfg.scene.dustbin = dustbin_cfg(C, yaw_deg=180.0, z=T, fixed=False)
    env_cfg.scene.cam_orbit = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_orbit", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))
    for name, (_, _, _, f) in VIEWS.items():
        setattr(env_cfg.scene, f"cam_{name}", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/cam_{name}", update_period=0.0, height=PH, width=PW, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=f, horizontal_aperture=20.955, clipping_range=(0.01, 50.0))))


cfg = CollectConfig(arm="l")
scene = PickCubeScene(1, dev, cfg.cube, cfg.scene, cfg_hook=add)
isc, org = scene.unwrapped.scene, scene.origins
unit, cam = isc["dustbin"], isc["cam_orbit"]
LID, PED = unit.joint_names.index("lid"), unit.joint_names.index("pedal")
pedal_body = unit.body_names.index("Pedal")
print(f"[PROBE] fixed base: {unit.is_fixed_base}")
print(f"[PROBE] joints {unit.joint_names}, limits deg {np.degrees(unit.data.joint_pos_limits[0].cpu().numpy()).round(1).tolist()}, "
      f"bodies {unit.body_names}")
scene.reset(torch.tensor([[0.42, 0.30, 0.0]], device=dev))      # block parked on the table
for name, (_, eye, tgt, _) in VIEWS.items():
    isc[f"cam_{name}"].set_world_poses_from_view(org + torch.tensor(eye, device=dev), org + torch.tensor(tgt, device=dev))
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
except OSError:
    font = ImageFont.load_default()
press = [0.0]                                # N, down (world -z) on the pedal body


def apply_press():
    f = torch.zeros(1, 1, 3, device=dev); f[0, 0, 2] = -press[0]
    unit.set_external_force_and_torque(f, torch.zeros(1, 1, 3, device=dev), body_ids=[pedal_body], is_global=True)
    unit.write_data_to_sim()


def angles():
    q = unit.data.joint_pos[0].cpu().numpy()
    return math.degrees(q[LID]), math.degrees(q[PED])


# ---- 1) settle, photo-vs-render sheet (lid shut)
for _ in range(45):
    apply_press(); scene.step()
root0 = (unit.data.root_pos_w[0] - org[0]).cpu().numpy()
print(f"[PROBE] settled: root {root0.round(4).tolist()} (spawn {C[0]}, {C[1]}, {T}), lid/pedal deg {tuple(round(v, 2) for v in angles())}")
rows = []
for name, (photo, _, _, _) in VIEWS.items():
    r = Image.fromarray(np.ascontiguousarray(isc[f"cam_{name}"].data.output["rgb"][0, ..., :3].cpu().numpy()))
    ph = Image.open(os.path.join(a.photos, photo)).convert("RGB").resize((PW, PH))
    rows.append((ph, r))
sheet = Image.new("RGB", (4 * PW + 30, 2 * PH + 10), (255, 255, 255))
for k, (ph, r) in enumerate(rows):
    sheet.paste(ph, (k * (PW + 10), 0)); sheet.paste(r, (k * (PW + 10), PH + 10))
sheet.save(a.out.replace("dustbin.mp4", "dustbin_preview.png"))

# ---- 2) video
writer = None
frames, strip, label = [0], [], ["lid shut"]


def tick():
    global writer
    t = frames[0] / FPS
    th = math.radians(ORBIT["start_deg"] + ORBIT["deg_per_s"] * t)
    eye = torch.tensor([C[0] + ORBIT["r"] * math.cos(th), C[1] + ORBIT["r"] * math.sin(th), ORBIT["h"]], device=dev)
    cam.set_world_poses_from_view(org + eye, org + torch.tensor([C[0], C[1], T + 0.16], device=dev))
    apply_press(); scene.step()
    lid, ped = angles()
    im = Image.fromarray(np.ascontiguousarray(cam.data.output["rgb"][0, ..., :3].cpu().numpy())); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 34], fill=(0, 0, 0))
    d.text((8, 5), f"{t:5.1f} s   {label[0]}    lid {lid:4.1f} deg   pedal {ped:4.1f} deg", fill=(255, 255, 255), font=font)
    img = np.asarray(im)
    if frames[0] >= 15:                                           # the first frames after a camera jump are denoiser noise
        if writer is None:
            writer = imageio_ffmpeg.write_frames(a.out, (W, H), fps=FPS, codec="libx264", pix_fmt_in="rgb24",
                                                 output_params=["-pix_fmt", "yuv420p", "-crf", "20"])
            writer.send(None)
        writer.send(np.ascontiguousarray(img).tobytes())
        if frames[0] % (2 * FPS) == 0:
            strip.append(Image.fromarray(img).resize((W // 3, H // 3)))
    frames[0] += 1


def run(seconds, force=0.0, text=None):
    press[0] = force
    if text:
        label[0] = text
    for _ in range(int(seconds * FPS)):
        tick()


run(2.0, text="lid shut")
run(2.5, a.press_n, f"press the pedal ({a.press_n:.0f} N on the plate)")
lid_open, ped_down = angles()
print(f"[PROBE] pressed {a.press_n:.0f} N: lid {lid_open:.1f} deg, pedal {ped_down:.1f} deg, ratio {lid_open / max(ped_down, 1e-6):.2f}")
# drop the block in through the open top
pose = torch.zeros(1, 7, device=dev)
pose[0, :3] = org[0] + torch.tensor([C[0] - 0.02, C[1], T + 0.36], device=dev); pose[0, 3] = 1.0
scene.cube.write_root_pose_to_sim(pose); scene.cube.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
run(2.0, a.press_n, "drop a block in")
run(2.5, 0.0, "release: the lid falls shut")
lid_shut, ped_up = angles()
cube = (scene.cube.data.root_pos_w[0] - org[0]).cpu().numpy()
print(f"[PROBE] released: lid {lid_shut:.2f} deg, pedal {ped_up:.2f} deg; block at {cube.round(4).tolist()} "
      f"(bin floor z {T + 0.016:.4f}, r from the axis {math.hypot(cube[0] - C[0], cube[1] - C[1]):.3f})")
run(2.5, a.press_n, "press again")
run(1.5, a.press_n, "the block is inside")
run(2.5, 0.0, "release")
# smallest force that opens the lid fully (no video)
if writer is not None:
    writer.close()
need = None
for f in (4, 6, 8, 10, 12, 15, 20):
    press[0] = float(f)
    for _ in range(60):
        apply_press(); scene.step()
    lid, _ = angles()
    press[0] = 0.0
    for _ in range(45):
        apply_press(); scene.step()
    print(f"[PROBE] {f:>2} N on the pedal -> lid {lid:.1f} deg")
    if need is None and lid > 70.0:
        need = f
root1 = (unit.data.root_pos_w[0] - org[0]).cpu().numpy()
quat = unit.data.root_quat_w[0].cpu().numpy()
print(f"[PROBE] force to open fully ~{need} N; free bin moved {np.linalg.norm(root1 - root0) * 1000:.1f} mm over the run, quat {quat.round(4).tolist()}")
sh = Image.new("RGB", (len(strip) * (W // 3 + 4), H // 3), (255, 255, 255))
for k, s in enumerate(strip):
    sh.paste(s, (k * (W // 3 + 4), 0))
sh.save(a.out.replace(".mp4", "_strip.png"))
print(f"[PROBE] {frames[0]} frames -> {a.out}")
print("[PROBE] done", flush=True)
os._exit(0)
