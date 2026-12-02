"""Check the panda plush in the real-setup scene (SG2 + CAD gripper, 29.25 in table, board): looks, settling, grasps.

1. Sheet data_local/outputs/real2sim/assets/softtoy/softtoy_preview.png: photo | sim from the front and from the back
   (cameras placed like the phone, ~19 cm over the table, ~16 cm away, 26 mm-equivalent lens), the head camera and
   the left wrist camera at the yaml start, and a close-up from the side.
2. [PROBE] lines: where the toy settled on the table (height, tilt, drift).
3. Grasp tests with the left arm (common/grasp_planner.py, top-down, fingers closing across the toy's y axis):
     head   pad tips 12 mm below the head centre (the pads close on the cheeks)
     body   pad tips 33 mm above the table, 12 mm below the body's middle (the pads close on the arms + belly)
   each: open 0.2577 (87 mm), close 0.79, lift 12 cm, hold; [PROBE] lift, gripper joint, tilt of the toy while held
   and how far it slid in the hand; video softtoy_grasp_<target>.mp4 (side view | left wrist camera).
Run (container or host): real2sim/run.sh --gpu 4 --name softtoy_preview real2sim/assets/softtoy/preview_softtoy.py
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import dataclasses
import math
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--xy", type=float, nargs=2, default=[0.46, 0.18], help="toy position, env frame (m)")
p.add_argument("--yaw", type=float, default=180.0, help="deg; 180 = face toward the robot")
p.add_argument("--grasps", nargs="*", default=["head", "body"], choices=["head", "body"])
p.add_argument("--usd", default=None, help="default panda_plush.usda, or panda_plush_deformable.usda with --deformable")
p.add_argument("--deformable", action="store_true", help="the FEM soft-body version (softtoy_deformable_cfg)")
p.add_argument("--spawn_dz", type=float, default=0.001, help="m above the table top at spawn (soft body: its collision "
               "mesh may reach below the render mesh)")
p.add_argument("--settle_only", action="store_true", help="print the first 3 s after placing the toy, no grasps")
p.add_argument("--out_dir", default="data_local/outputs/real2sim/assets/softtoy")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args(); a.headless = True; a.enable_cameras = True
os.makedirs(a.out_dir, exist_ok=True)
app = AppLauncher(a).app

import imageio_ffmpeg            # noqa: E402
import numpy as np               # noqa: E402
import torch                     # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402

import isaaclab.sim as sim_utils             # noqa: E402
import isaaclab.utils.math as mu             # noqa: E402
from isaaclab.sensors import CameraCfg       # noqa: E402

from real2sim.assets.softtoy.softtoy_assets import HEAD_CENTRE, PHYSICS_HZ, softtoy_cfg, softtoy_deformable_cfg   # noqa: E402
from real2sim.common.arm_ik import ArmIK                                         # noqa: E402
from real2sim.common.collect_config import BoardConfig, CollectConfig, table_raise_for_inches   # noqa: E402
from real2sim.common.grasp_planner import DONE, HOLD, LIFT, PHASES, GraspPlanner   # noqa: E402
from real2sim.common.scene import PickCubeScene                                   # noqa: E402

dev = "cuda:0"
REPO = pathlib.Path(__file__).resolve().parents[3]
PHOTOS = REPO / "data_local" / "softtoy_photos"
TABLE0 = 0.7256
RAISE = table_raise_for_inches(29.25)
PORTRAIT = (480, 640)                          # W, H: like the phone photos (3:4)
SIDE = (640, 480)
SUFFIX = "_deformable" if a.deformable else ""
PHONE_FOCAL = 20.955 / 2 / math.tan(math.radians(26.6))   # 26 mm-equivalent lens in portrait: 53 deg across
BODY_POINT = (-0.004, 0.0, 0.045)              # m, asset frame: the body grasp centre (belly + arms)
TARGETS = {"head": (HEAD_CENTRE, 0.012), "body": (BODY_POINT, 0.012)}   # point, pad tips below it (m)


def add(env_cfg):
    env_cfg.scene.cube.spawn.visible = False
    env_cfg.scene.cube.init_state.pos = (1.15, 0.90, env_cfg.scene.cube.init_state.pos[2])
    make = softtoy_deformable_cfg if a.deformable else softtoy_cfg
    usd = a.usd or ("panda_plush_deformable.usda" if a.deformable else "panda_plush.usda")
    env_cfg.scene.toy = make(tuple(a.xy), a.yaw, z=TABLE0 + RAISE + a.spawn_dz, usd=usd)
    if a.deformable:
        env_cfg.scene.replicate_physics = False                     # deformables do not replicate
        env_cfg.sim.dt = 1.0 / PHYSICS_HZ                           # the soft body sags at 60 Hz
        env_cfg.decimation = round(PHYSICS_HZ / cfg.scene.fps)
        env_cfg.sim.render_interval = env_cfg.decimation
    for name, (w, h), f in (("front", PORTRAIT, PHONE_FOCAL), ("back", PORTRAIT, PHONE_FOCAL), ("side", SIDE, 24.0),
                            ("close", SIDE, 30.0)):
        setattr(env_cfg.scene, f"cam_{name}", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/cam_{name}", update_period=0.0, height=h, width=w, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=f, horizontal_aperture=20.955, clipping_range=(0.01, 50.0))))


cfg = CollectConfig(arm="l")
cfg.scene = dataclasses.replace(cfg.scene, robot="sg2", cad_gripper=True, head_camera=True, table_raise=RAISE,
                                board=BoardConfig(),
                                wrist_calib=str(REPO / "real2sim/assets/real_gripper/wrist_calib"))
scene = PickCubeScene(1, dev, cfg.cube, cfg.scene, cfg_hook=add)
isc, org = scene.unwrapped.scene, scene.origins
toy = isc["toy"]
scene.reset(torch.tensor([[1.15, 0.90, 0.0]], device=dev))      # robot to the yaml start, block parked out of view
TABLE = scene.table_top_z
yaw_q = torch.tensor([[math.cos(math.radians(a.yaw) / 2), 0.0, 0.0, math.sin(math.radians(a.yaw) / 2)]], device=dev)


if a.deformable:
    # the soft body has no pose, only nodes: its pose = the best rigid fit (Kabsch) of the nodes to their rest shape
    rest_w = toy.data.default_nodal_state_w[0, :, :3].clone()          # at the spawn pose
    p0 = org[0] + torch.tensor([a.xy[0], a.xy[1], TABLE0 + RAISE + a.spawn_dz], device=dev)
    R0 = mu.matrix_from_quat(yaw_q)[0]
    rest_l = (rest_w - p0) @ R0                                         # nodes in the asset frame
    HEAD_IDS = rest_l[:, 2] > 0.075


def toy_frame():
    """(R (3, 3), t (3,)): toy frame -> world."""
    if not a.deformable:
        return mu.matrix_from_quat(toy.data.root_quat_w[0:1])[0], toy.data.root_pos_w[0]
    w = toy.data.nodal_pos_w[0]
    lc, wc = rest_l.mean(0), w.mean(0)
    U, S, Vt = torch.linalg.svd((rest_l - lc).T @ (w - wc))
    d = torch.sign(torch.det(Vt.T @ U.T))
    R = Vt.T @ torch.diag(torch.tensor([1.0, 1.0, float(d)], device=dev)) @ U.T
    return R, wc - R @ lc


def deformation():
    """Soft body only: (head width across y in mm, largest node offset from the rigid fit in mm)."""
    if not a.deformable:
        return float("nan"), float("nan")
    R, t = toy_frame()
    loc = (toy.data.nodal_pos_w[0] - t) @ R
    hy = loc[HEAD_IDS, 1]
    return 1000 * float(hy.max() - hy.min()), 1000 * float((loc - rest_l).norm(dim=-1).max())


def place_toy():
    if a.deformable:
        toy.write_nodal_state_to_sim(toy.data.default_nodal_state_w.clone())
        return
    pose = torch.cat([org[0:1] + torch.tensor([[a.xy[0], a.xy[1], TABLE + a.spawn_dz]], device=dev), yaw_q], -1)
    toy.write_root_pose_to_sim(pose); toy.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))


def toy_state():
    R, t = toy_frame()
    tilt = math.degrees(math.acos(float(R[2, 2].clamp(-1, 1))))
    return t - org[0], tilt


def toy_point_w(local):
    R, t = toy_frame()
    return (t + R @ torch.tensor(local, device=dev))[None]


def toy_quat_w():
    return mu.quat_from_matrix(toy_frame()[0][None])


def look(name, eye, tgt):
    isc[f"cam_{name}"].set_world_poses_from_view(org[0:1] + torch.tensor([eye], device=dev),
                                                  org[0:1] + torch.tensor([tgt], device=dev))


def shot(name):
    return isc[f"cam_{name}"].data.output["rgb"][0, ..., :3].cpu().numpy()


# ---------------------------------------------------------------- 1-2: settle + looks
place_toy()
if a.deformable:
    print(f"[PROBE] soft body: {rest_l.shape[0]} simulation nodes, lowest node {1000 * float(rest_l[:, 2].min()):+.1f} mm "
          f"(asset frame), {toy.max_collision_vertices_per_body} collision vertices", flush=True)
for k in range(3 * cfg.scene.fps if a.settle_only else 45):
    scene.step()
    if a.settle_only and k % 3 == 0:
        pos, tilt = toy_state()
        print(f"[PROBE] t {k / cfg.scene.fps:.2f} s: origin z {1000 * (float(pos[2]) - TABLE):+.1f} mm, tilt {tilt:.1f} deg, "
              f"xy {1000 * (float(pos[0]) - a.xy[0]):+.1f} {1000 * (float(pos[1]) - a.xy[1]):+.1f} mm, deformation "
              f"{deformation()[1]:.1f} mm", flush=True)
pos, tilt = toy_state()
hw0, dmax = deformation()
print(f"[PROBE] settled ({'soft body' if a.deformable else 'rigid'}): bottom {1000 * (float(pos[2]) - TABLE):+.1f} mm from the "
      f"table top ({TABLE:.4f}), tilt {tilt:.1f} deg, drift {1000 * math.hypot(float(pos[0]) - a.xy[0], float(pos[1]) - a.xy[1]):.1f} mm"
      + (f", head nodes {hw0:.1f} mm across, sag (largest node offset) {dmax:.1f} mm" if a.deformable else ""), flush=True)
x, y = float(pos[0]), float(pos[1])
face = -1.0 if abs(a.yaw - 180.0) < 90 else 1.0             # the face looks along world -x at yaw 180
look("front", (x + face * 0.16, y, TABLE + 0.19), (x, y, TABLE + 0.065))
look("back", (x - face * 0.16, y, TABLE + 0.19), (x, y, TABLE + 0.065))
look("close", (x + face * 0.10, y - 0.17, TABLE + 0.10), (x, y, TABLE + 0.06))
look("side", (x + 0.30, y - 0.40, TABLE + 0.22), (x, y, TABLE + 0.11))   # clear of the right arm (at y ~ -0.25, x < 0.45)
for _ in range(6):
    scene.step()
shots = {n: shot(n) for n in ("front", "back", "close")}
shots["head"] = scene.head_image()[0].cpu().numpy()
shots["wrist"] = scene.wrist_images()["observation.images.rgb.cam_left_wrist"][0].cpu().numpy()
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
except OSError:
    font = ImageFont.load_default()


def fit(img, h):
    img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    return img.resize((round(img.width * h / img.height), h))


def row(items, h=480):
    tiles = [fit(img, h) for img, _ in items]
    out = Image.new("RGB", (sum(t.width for t in tiles) + 10 * (len(tiles) - 1), h), (252, 252, 251))
    xo = 0
    for t, (_, lab) in zip(tiles, items):
        out.paste(t, (xo, 0))
        dr = ImageDraw.Draw(out)
        dr.rectangle([xo, 0, xo + 11 * len(lab) + 12, 26], fill=(0, 0, 0)); dr.text((xo + 6, 3), lab, fill=(255, 255, 255), font=font)
        xo += t.width + 10
    return out


def sheet(rows, path):
    W = max(r.width for r in rows)
    out = Image.new("RGB", (W, sum(r.height + 10 for r in rows)), (252, 252, 251))
    yo = 0
    for r in rows:
        out.paste(r, (0, yo)); yo += r.height + 10
    out.save(path)


photo = lambda k: Image.open(PHOTOS / f"img{k}_small.jpg").convert("RGB")
sheet([row([(photo(1), "photo: front"), (shots["front"], "sim: front"), (photo(2), "photo: back"), (shots["back"], "sim: back")]),
       row([(shots["head"], "sim: head camera"), (shots["wrist"], "sim: left wrist camera"), (shots["close"], "sim: close-up")])],
      f"{a.out_dir}/softtoy_preview{SUFFIX}.png")
print(f"[PROBE] wrote {a.out_dir}/softtoy_preview{SUFFIX}.png", flush=True)

if a.settle_only:
    print("[PROBE] done", flush=True); os._exit(0)
# ---------------------------------------------------------------- 3: grasps
ik = ArmIK(scene.robot, "l", dev, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
           damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
results = {}
for target in a.grasps:
    scene.reset(torch.tensor([[1.15, 0.90, 0.0]], device=dev))
    place_toy()
    for _ in range(30):
        scene.step()
    point, below = TARGETS[target]
    gcfg = dataclasses.replace(cfg.grasp, pad_tip_below_centre=below)
    planner = GraspPlanner(ik, gcfg, cfg.scene.fps, dev)
    z0 = float(toy_state()[0][2])
    planner.plan(toy_point_w(point), toy_quat_w(), table_top_w=TABLE + org[0:1, 2])
    hw_rest = deformation()[0]
    writer = None
    tips = lambda: float((scene.robot.data.body_pos_w[0, ik.tip_ids[0]] - scene.robot.data.body_pos_w[0, ik.tip_ids[1]]).norm())
    d_open = tips()                                                     # fingertip-link distance at the 87 mm opening
    strip, rel0, hold_q, d_hold, tilts, t, squash = [], None, None, None, [], 0, None
    while int(planner.phase[0]) < DONE and t < 400:
        pos_t, quat_t, grip = planner.targets()
        scene.set_arm_targets("l", ik.step(pos_t, quat_t))
        scene.set_gripper_targets("l", grip)
        scene.step()
        planner.advance()
        t += 1
        ph = int(planner.phase[0])
        tcp, _ = ik.tcp_pose_w()
        rel = toy_state()[0] + org[0] - tcp[0]                          # toy relative to the hand
        if ph == HOLD:
            hold_q, d_hold = float(scene.gripper_joint1("l")[0]), tips()
            squash = deformation()
        if ph == LIFT and rel0 is None:
            rel0 = rel.clone()
        if ph > LIFT:
            tilts.append(toy_state()[1])
        wrist = np.asarray(fit(scene.wrist_images()["observation.images.rgb.cam_left_wrist"][0].cpu().numpy(), SIDE[1]))
        frame = np.concatenate([shot("side")] + ([shot("close")] if a.deformable else []) + [wrist], 1)
        frame = frame[:, : frame.shape[1] // 8 * 8]                     # libx264: width a multiple of the block size
        img = Image.fromarray(np.ascontiguousarray(frame))
        ImageDraw.Draw(img).text((8, 6), f"{target} grasp  {PHASES[ph]}  t {t / cfg.scene.fps:.1f} s", fill=(255, 255, 255), font=font)
        if writer is None:
            writer = imageio_ffmpeg.write_frames(f"{a.out_dir}/softtoy_grasp_{target}{SUFFIX}.mp4", img.size, fps=cfg.scene.fps,
                                                 codec="libx264", pix_fmt_in="rgb24", quality=8, macro_block_size=8)
            writer.send(None)
        writer.send(np.ascontiguousarray(np.asarray(img)))
        if t % 15 == 0:
            strip.append(img)
    for _ in range(2 * cfg.scene.fps):                                  # hold 2 s more in the air
        scene.step()
    tcp, _ = ik.tcp_pose_w()
    rel1 = toy_state()[0] + org[0] - tcp[0]
    lift = float(toy_state()[0][2]) - z0
    slid = float((rel1 - rel0).norm()) * 1000 if rel0 is not None else float("nan")
    held = lift > 0.08
    results[target] = held
    print(f"[PROBE] {target} grasp: {'HELD' if held else 'DROPPED/MISSED'}, toy lift {100 * lift:.1f} cm (hand lift "
          f"{100 * cfg.grasp.lift_height:.0f} cm), gripper joint1 at hold {hold_q if hold_q is not None else float('nan'):.3f} "
          f"(command {cfg.grasp.gripper_close}), fingertips {1000 * (d_open - d_hold) if d_hold else float('nan'):.1f} mm closer than at "
          f"the 87 mm opening -> pad gap ~{87 - 1000 * (d_open - d_hold) if d_hold else float('nan'):.0f} mm on the {'52 mm head' if target == 'head' else '~70 mm body + arms'}, "
          f"slid in the hand {slid:.1f} mm over lift + 2 s, "
          f"toy tilt while held {min(tilts) if tilts else float('nan'):.0f}..{max(tilts) if tilts else float('nan'):.0f} deg, "
          f"{t} ticks, final phase {PHASES[int(planner.phase[0])]}"
          + (f"; SQUASH at hold: head nodes {hw_rest:.1f} -> {squash[0]:.1f} mm across, largest node offset from the "
             f"rigid shape {squash[1]:.1f} mm" if a.deformable and squash else ""), flush=True)
    if writer is not None:
        writer.close()
    if strip:
        sw = Image.new("RGB", (sum(s.width for s in strip[:8]), strip[0].height))
        xo = 0
        for s in strip[:8]:
            sw.paste(s, (xo, 0)); xo += s.width
        sw.resize((sw.width // 2, sw.height // 2)).save(f"{a.out_dir}/softtoy_grasp_{target}{SUFFIX}_strip.png")
scene.reset(torch.tensor([[1.15, 0.90, 0.0]], device=dev))           # close on nothing: where the fingers end up
d_open = tips()
scene.set_gripper_targets("l", torch.tensor([cfg.grasp.gripper_close], device=dev))
for _ in range(cfg.scene.fps):
    scene.step()
print(f"[PROBE] empty close to {cfg.grasp.gripper_close}: joint1 {float(scene.gripper_joint1('l')[0]):.3f}, fingertips "
      f"{1000 * (d_open - tips()):.1f} mm closer than at the 87 mm opening", flush=True)
print(f"[PROBE] summary: {results}", flush=True)
print("[PROBE] done", flush=True)
os._exit(0)
