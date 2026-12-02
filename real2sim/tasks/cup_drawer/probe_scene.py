"""Probe the cup + sideways-drawer scene (README.md): build it, measure it, test the beads.

Scene (--real_setup robot/table): the mesh drawer unit on the robot's LEFT, turned so its front faces the robot's
centreline (unit yaw -90 deg: the drawers slide out toward -y), the bottom drawer open by --open; the hollow blue cup
(cup_basket's cup_hollow.usda) on the table at --cup_xy with --n_beads beads (spheres, --bead_r) inside; the pick-cube
block parked on the right.
Prints ([PROBE]):
  - left arm link positions (arm_l_link1..7) and the TCP at the start pose: where the elbow/forearm are
  - each drawer's front-strip outer-face centre (env frame) and the bottom drawer's shut position
  - beads: how many settle inside the upright cup; then one env per tilt angle (--tilts): the cup is turned about its
    bottom edge to that angle, held, and the beads still inside are counted (the spill curve for the success rule)
Writes <out>/probe.png: head camera and an overview camera of env 0 (cup upright, drawer open).
Usage (repo root):
  real2sim/run.sh --gpu 1 --name cupdrawer_probe real2sim/tasks/cup_drawer/probe_scene.py --real_setup \
      --out data_local/outputs/real2sim/tasks/cup_drawer/probe
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import math
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--unit_xy", type=float, nargs=2, default=(0.45, 0.55))
p.add_argument("--unit_yaw", type=float, default=-90.0)
p.add_argument("--open", type=float, default=0.15, help="opening of --drawer (m)")
p.add_argument("--drawer", choices=("top", "middle", "bottom"), default="bottom", help="which drawer starts open")
p.add_argument("--cup_xy", type=float, nargs=2, default=(0.40, 0.05))
p.add_argument("--cup_z", type=float, default=0.0, help="cup bottom height above the table (0.559 = on top of the unit)")
p.add_argument("--cup_usd", default="cup_handover.usda")
p.add_argument("--view_eye", type=float, nargs=3, default=(1.25, -0.35, 0.75), help="overview camera eye (z above table)")
p.add_argument("--view_target", type=float, nargs=3, default=(0.42, 0.33, 0.28))
p.add_argument("--n_beads", type=int, default=30)
p.add_argument("--bead_r", type=float, default=0.005)
p.add_argument("--bead_mass", type=float, default=0.002)
p.add_argument("--tilts", type=float, nargs="+", default=(0, 15, 30, 45, 60, 90))
p.add_argument("--robot", choices=("bg2", "sg2"), default="bg2")
p.add_argument("--cad_gripper", action="store_true"); p.add_argument("--wrist_calib", default=None)
p.add_argument("--table_in", type=float, default=None); p.add_argument("--board", action="store_true")
AppLauncher.add_app_launcher_args(p)
add_preset_args(p)
a = p.parse_args(expand_presets())
a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402

from real2sim.assets.drawer_unit.drawer_assets import JOINTS, TRAVEL, drawer_unit_cfg  # noqa: E402
from real2sim.assets.objects.objects import cup_cfg  # noqa: E402
from real2sim.assets.objects.object_specs import ObjectConfig  # noqa: E402
from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP, BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

LIP_LOCAL = (0.158, 0.0, 0.114)          # drawer body frame -> front-strip outer-face centre (drawer_close/run_drawer.py)
CUP = ObjectConfig()                      # height 0.1397, bottom radius 0.03175
CUP_RIM_R = 0.0445                        # 3.5 in across the rim (object_specs comment)
dev = "cuda:0"
cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
cfg.scene.robot = a.robot; cfg.scene.cad_gripper = a.cad_gripper
if a.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(a.wrist_calib)
apply_real_sim_args(a, cfg.scene)
if a.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(a.table_in)
if a.board: cfg.scene.board = BoardConfig()
TABLE = SCANNED_TABLE_TOP + cfg.scene.table_raise
N = len(a.tilts)


def bead_start_positions(n, r, cup_xy, z0):
    """Layers of beads on a hex-ish grid inside the cup's bottom circle, starting just above the cup floor."""
    pts, inner = [], CUP.bottom_radius - 0.004 - r
    z, layer = z0 + r + 0.006, 0
    while len(pts) < n:
        step = 2 * r + 0.001
        off = (step / 2) * (layer % 2)
        for gx in np.arange(-inner, inner + 1e-9, step):
            for gy in np.arange(-inner, inner + 1e-9, step):
                if math.hypot(gx + off, gy + off) <= inner and len(pts) < n:
                    pts.append((cup_xy[0] + gx + off, cup_xy[1] + gy + off, z))
        z += 2 * r + 0.002; layer += 1
    return pts


BEADS0 = bead_start_positions(a.n_beads, a.bead_r, a.cup_xy, TABLE + a.cup_z + (0.05 if a.cup_usd == "cup_handover.usda" else 0.0))


def hook(env_cfg):
    env_cfg.scene.drawer_unit = drawer_unit_cfg(tuple(a.unit_xy), yaw_deg=a.unit_yaw, z=TABLE, fixed=True)
    env_cfg.scene.cup = cup_cfg(tuple(a.cup_xy), z=TABLE + a.cup_z + 0.001, hollow=True, usd=a.cup_usd)
    env_cfg.scene.beads = RigidObjectCollectionCfg(rigid_objects={
        f"bead_{k}": RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Bead_{k}",
            spawn=sim_utils.SphereCfg(
                radius=a.bead_r, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=a.bead_mass),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.3, restitution=0.1),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.25, 0.1))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=BEADS0[k]))
        for k in range(a.n_beads)})
    env_cfg.scene.cam_over = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_over", update_period=0.0, height=900, width=1200, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.01, 50.0)))


scene = PickCubeScene(N, dev, cfg.cube, cfg.scene, cfg_hook=hook)
isc, org = scene.unwrapped.scene, scene.origins
unit, cup, beads = isc["drawer_unit"], isc["cup"], isc["beads"]
eye = torch.tensor([a.view_eye[0], a.view_eye[1], TABLE + a.view_eye[2]], device=dev)
tgt = torch.tensor([a.view_target[0], a.view_target[1], TABLE + a.view_target[2]], device=dev)
isc["cam_over"].set_world_poses_from_view(org + eye, org + tgt)
scene.reset(torch.tensor([[0.30, -0.45, 0.0]] * N, device=dev))
jid = [unit.joint_names.index(j) for j in JOINTS]
q = torch.zeros(N, unit.num_joints, device=dev); q[:, jid[("top", "middle", "bottom").index(a.drawer)]] = a.open
unit.write_joint_state_to_sim(q, torch.zeros_like(q)); unit.reset()
# beads back to their start (scene.reset settles for a while before the drawer is set)
bp = torch.tensor(BEADS0, dtype=torch.float32, device=dev)[None].expand(N, -1, -1) + org[:, None]
pose = torch.cat([bp, torch.tensor([1.0, 0, 0, 0], device=dev).expand(N, a.n_beads, 4)], -1)
beads.write_object_link_pose_to_sim(pose); beads.write_object_velocity_to_sim(torch.zeros(N, a.n_beads, 6, device=dev))
for _ in range(60):
    scene.step()


def inside(env_ids=None):
    """(N,) beads inside the cup: in the cup frame, between floor and rim height and within the wall radius."""
    cp, cq = cup.data.root_pos_w, cup.data.root_quat_w
    b = beads.data.object_pos_w                                   # (N, B, 3)
    loc = mu.quat_apply(mu.quat_inv(cq)[:, None].expand(-1, b.shape[1], -1), b - cp[:, None])
    rr = torch.linalg.norm(loc[..., :2], dim=-1)
    lim = CUP.bottom_radius + (CUP_RIM_R - CUP.bottom_radius) * (loc[..., 2] / CUP.height).clamp(0, 1)
    return ((loc[..., 2] > -0.005) & (loc[..., 2] < CUP.height) & (rr < lim)).sum(-1)


# ---------------------------------------------------------------- geometry report
ik = ArmIK(scene.robot, "l", dev)
names = [f"arm_l_link{i}" for i in range(1, 8)]
ids = scene.robot.find_bodies(names, preserve_order=True)[0]
lp = (scene.robot.data.body_pos_w[0, ids] - org[0]).cpu().numpy()
tcp, _ = ik.tcp_pose_w()
print(f"[PROBE] table top {TABLE:.4f}; left arm joints {ik.q()[0].cpu().numpy().round(3).tolist()}", flush=True)
for nm, v in zip(names, lp):
    print(f"[PROBE] {nm}: {v.round(3).tolist()}", flush=True)
print(f"[PROBE] TCP: {(tcp[0] - org[0]).cpu().numpy().round(3).tolist()}", flush=True)
lip = torch.tensor(LIP_LOCAL, device=dev)
for nm in ("DrawerTop", "DrawerMiddle", "DrawerBottom"):
    b = unit.find_bodies(nm)[0][0]
    pq = unit.data.body_quat_w[0:1, b]
    pp = unit.data.body_pos_w[0:1, b] + mu.quat_apply(pq, lip[None]) - org[0:1]
    print(f"[PROBE] {nm} front strip: {pp[0].cpu().numpy().round(3).tolist()} (z above table "
          f"{float(pp[0, 2]) - TABLE:.3f})", flush=True)
out_axis = mu.quat_apply(unit.data.root_quat_w[0:1], torch.tensor([[1.0, 0, 0]], device=dev))[0].cpu().numpy()
print(f"[PROBE] unit out-axis (drawers slide out along) {out_axis.round(3).tolist()}; bottom drawer open "
      f"{float(unit.data.joint_pos[0, jid[2]]):.3f} of {TRAVEL:.4f}", flush=True)
cpw = (cup.data.root_pos_w[0] - org[0]).cpu().numpy()
print(f"[PROBE] cup at {cpw.round(3).tolist()}; beads inside upright: {inside().cpu().numpy().tolist()} of {a.n_beads}",
      flush=True)
# ---------------------------------------------------------------- images (upright)
head = scene.head_image()[0].cpu().numpy().astype(np.uint8)
over = isc["cam_over"].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
os.makedirs(a.out, exist_ok=True)
Image.fromarray(over).save(os.path.join(a.out, "overview.png"))          # full resolution (the sheet below is downsized)
# ---------------------------------------------------------------- tilt test: env i -> a.tilts[i], about the bottom edge
c0p, c0q = cup.data.root_pos_w.clone(), cup.data.root_quat_w.clone()
axis = torch.tensor([1.0, 0.0, 0.0], device=dev)                 # tip toward -y (away from the drawer unit's side)
pivot = c0p + torch.tensor([0.0, -CUP.bottom_radius, 0.0], device=dev)
target = torch.tensor([math.radians(t) for t in a.tilts], device=dev)
steps = 60
for k in range(steps + 45):
    ang = target * min(1.0, (k + 1) / steps)
    rq = mu.quat_from_angle_axis(ang, axis.expand(N, 3))
    pos = pivot + mu.quat_apply(rq, c0p - pivot)
    cup.write_root_pose_to_sim(torch.cat([pos, mu.quat_mul(rq, c0q)], -1))
    cup.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev))
    scene.step()
kept = inside().cpu().numpy()
print("[PROBE] tilt deg -> beads still inside: " + ", ".join(f"{t:g}: {int(v)}" for t, v in zip(a.tilts, kept)), flush=True)
# ---------------------------------------------------------------- sheet
os.makedirs(a.out, exist_ok=True)
tilt_img = isc["cam_over"].data.output["rgb"][N - 1, ..., :3].cpu().numpy().astype(np.uint8)
tiles = [Image.fromarray(x) for x in (head, over, tilt_img)]
h = 360
tiles = [t.resize((round(t.width * h / t.height), h)) for t in tiles]
sheet = Image.new("RGB", (sum(t.width for t in tiles) + 20, h + 26), (255, 255, 255))
x = 0
for t, lab in zip(tiles, ("head camera", f"overview ({a.drawer} drawer {a.open * 100:.0f} cm open)", f"overview, cup tilted {a.tilts[-1]:g} deg")):
    sheet.paste(t, (x, 26)); ImageDraw.Draw(sheet).text((x + 4, 6), lab, fill=(0, 0, 0)); x += t.width + 10
sheet.save(os.path.join(a.out, "probe.png"))
print(f"[PROBE] wrote {a.out}/probe.png", flush=True)
print("[PROBE] done", flush=True)
os._exit(0)
