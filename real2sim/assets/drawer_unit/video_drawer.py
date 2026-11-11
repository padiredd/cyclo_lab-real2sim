"""Video of the mesh drawer unit: the camera orbits the unit standing on the sim table while each drawer is pulled open
by a physics force (6 N on its joint), held, and pushed shut; then the top drawer is opened, a block is dropped into it
and it is pulled out and pushed back with the block riding inside. Overlay: the three joint positions.
Run (container, repo root):
  real2sim/run.sh --gpu 5 --name drawer_video real2sim/assets/drawer_unit/video_drawer.py
-> data_local/outputs/real2sim/assets/drawer_unit/drawer_unit.mp4 (+ drawer_unit_strip.png, one frame every 2 s)
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
from isaaclab.app import AppLauncher   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", default="data_local/outputs/real2sim/assets/drawer_unit/drawer_unit.mp4")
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
from real2sim.assets.drawer_unit.drawer_assets import JOINTS, TRAVEL, drawer_unit_cfg   # noqa: E402
from real2sim.common.scene import PickCubeScene   # noqa: E402

dev = "cuda:0"
W, H, FPS = 960, 720, 30                     # one scene.step = 1/30 s = one frame
T = 0.7256
C = (0.80, 0.0)
PULL = 6.0                                   # N on the drawer joint (damping 20 N s/m in the cfg)
ORBIT = dict(r=1.00, h=T + 1.25, deg_per_s=18.0, start_deg=200.0)   # eye circles the unit from above the robot's raised arms


def add(env_cfg):
    env_cfg.scene.drawer_unit = drawer_unit_cfg(C, yaw_deg=180.0, z=T, fixed=True)
    env_cfg.scene.cam_orbit = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_orbit", update_period=0.0, height=H, width=W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))


cfg = CollectConfig(arm="l")
scene = PickCubeScene(1, dev, cfg.cube, cfg.scene, cfg_hook=add)
isc, org = scene.unwrapped.scene, scene.origins
unit, cam = isc["drawer_unit"], isc["cam_orbit"]
scene.reset(torch.tensor([[0.45, 0.35, 0.0]], device=dev))      # block parked on the table
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
except OSError:
    font = ImageFont.load_default()
writer = None
frames, strip = [0], []
eff = torch.zeros(1, unit.num_joints, device=dev)
label = ["closed"]


def tick():
    t = frames[0] / FPS
    th = math.radians(ORBIT["start_deg"] + ORBIT["deg_per_s"] * t)
    eye = torch.tensor([C[0] + ORBIT["r"] * math.cos(th), C[1] + ORBIT["r"] * math.sin(th), ORBIT["h"]], device=dev)
    tgt = torch.tensor([C[0], C[1], T + 0.28], device=dev)
    cam.set_world_poses_from_view(org + eye, org + tgt)
    unit.set_joint_effort_target(eff); unit.write_data_to_sim()
    scene.step()
    img = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
    q = unit.data.joint_pos[0].cpu().numpy()
    im = Image.fromarray(np.ascontiguousarray(img)); d = ImageDraw.Draw(im)
    txt = f"{t:5.1f} s   {label[0]}    " + "   ".join(f"{n[7:]} {v * 100:4.1f} cm" for n, v in zip(JOINTS, q))
    d.rectangle([0, 0, W, 34], fill=(0, 0, 0)); d.text((8, 5), txt, fill=(255, 255, 255), font=font)
    img = np.asarray(im)
    global writer
    if frames[0] < 15:                                            # the first frames after a camera jump are denoiser noise
        frames[0] += 1
        return
    if writer is None:
        writer = imageio_ffmpeg.write_frames(a.out, (W, H), fps=FPS, codec="libx264", pix_fmt_in="rgb24",
                                             output_params=["-pix_fmt", "yuv420p", "-crf", "20"])
        writer.send(None)
    writer.send(np.ascontiguousarray(img).tobytes())
    if frames[0] % (2 * FPS) == 0:
        strip.append(Image.fromarray(img).resize((W // 3, H // 3)))
    frames[0] += 1


def run(seconds, force=None, joint=None, text=None):
    eff.zero_()
    if joint is not None:
        eff[0, JOINTS.index(joint)] = force
    if text:
        label[0] = text
    for _ in range(int(seconds * FPS)):
        tick()


run(1.5, text="closed")
for j in ("drawer_top", "drawer_middle", "drawer_bottom"):
    n = j[7:]
    run(1.5, PULL, j, f"pull {n} drawer ({PULL:.0f} N)")
    run(1.0, text=f"{n} open: {float(unit.data.joint_pos[0, JOINTS.index(j)]) * 100:.1f} cm (stop {TRAVEL * 100:.1f})")
    run(1.5, -PULL, j, f"push {n} drawer shut")
    run(0.5, text="closed")
# block into the open top drawer, then slide it out and back with the block inside
run(1.5, PULL, "drawer_top", "pull top drawer")
pose = torch.zeros(1, 7, device=dev)
pose[0, :3] = org[0] + torch.tensor([C[0] - (0.0134 + TRAVEL), C[1], T + 0.372 + 0.15], device=dev); pose[0, 3] = 1.0
scene.cube.write_root_pose_to_sim(pose); scene.cube.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
run(1.5, text="drop a block into the top drawer")
run(1.5, -PULL, "drawer_top", "push shut with the block inside")
run(1.0, text="closed")
run(1.5, PULL, "drawer_top", "pull open again")
run(2.0, text="the block rides along")
writer.close()
sheet = Image.new("RGB", (len(strip) * (W // 3 + 4), H // 3), (255, 255, 255))
for k, s in enumerate(strip):
    sheet.paste(s, (k * (W // 3 + 4), 0))
sheet.save(a.out.replace(".mp4", "_strip.png"))
bz = float(scene.cube.data.root_pos_w[0, 2] - org[0, 2])
print(f"[PROBE] {frames[0]} frames ({frames[0] / FPS:.1f} s) -> {a.out}; final joints "
      f"{unit.data.joint_pos[0].cpu().numpy().round(4).tolist()}, block z {bz:.4f} (top drawer floor {T + 0.372:.4f})")
print("[PROBE] done", flush=True)
os._exit(0)
