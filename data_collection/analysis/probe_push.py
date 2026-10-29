"""Push-cube probe: can the closed gripper push the lime block 10 cm sideways (-y) without tipping it, and what does the
wrist camera see while doing it?

Grid over parallel envs (one configuration each): friction (block AND table material, so the "max" combine mode gives
exactly that value) x contact height (lowest pad tip above the table) x hand mode:
  A: closing axis along world y -> a pad's broad face (2.6 cm wide along x) meets the block's +y face
  B: closing axis along world x -> a pad's narrow face (4.2 cm wide along x, both fingers side by side) meets it
plus two closed-loop envs (the TCP x target tracks the block centre during the push).
Per env: close the gripper, move to a pre-push pose 6 cm outside the block's +y face at the given height (approach
axis tilted --tilt deg from vertical toward -y), creep in until the block moves (contact offset), push 10 cm at
--speed, hold. Reports: IK convergence at the pre-push pose, contact offset, block displacement, yaw change, max tilt,
lost-contact / tipped flags, and saves wrist-camera strips for two envs.
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/analysis/probe_push.py probe_push'
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--push_dir", choices=("-y", "+x"), default="-y", help="-y: sideways toward the midline; +x: forward, away from the robot.")
p.add_argument("--tilt", type=float, default=20.0, help="Approach-axis tilt from vertical (deg), leaning the wrist back from the push direction (0 = straight down).")
p.add_argument("--speed", type=float, default=0.03, help="Push speed (m/s).")
p.add_argument("--distance", type=float, default=0.10, help="Push distance (m).")
p.add_argument("--standoff", type=float, default=0.06, help="Pre-push gap between the pads and the block face (m).")
p.add_argument("--frictions", type=float, nargs="+", default=[0.3, 0.6, 1.5])
p.add_argument("--heights", type=float, nargs="+", default=[0.005, 0.015, 0.025])
p.add_argument("--block", type=float, nargs=2, default=[0.50, 0.19])
p.add_argument("--grid", choices=("params", "jitter"), default="params",
               help="params: friction x height x mode (+2 closed-loop); jitter: mode B closed-loop at --mu over a 3x3 grid of "
                    "block positions (+-3 cm) with yaw -10/0/10 deg, for every --heights value.")
p.add_argument("--mu", type=float, default=0.6, help="Friction for the jitter grid.")
p.add_argument("--video", default="", help="Write episode_XXXX/cam_*.mp4 (head + both wrists) for the strip envs into this dir.")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
a.enable_cameras = True
app = AppLauncher(a).app

import imageio.v3 as iio
import numpy as np
import torch
import isaaclab.utils.math as mu

from arm_ik import ArmIK, PAD_REACH
from grasp_planner import quat_slerp
from collect_config import CollectConfig
from scene import PickCubeScene

FPS, GRIP_CLOSED, HALF_W = 15, 1.10, 0.025
dev = "cuda:0"

# ------------------------------------------------------------------ the grid
configs = []
if a.grid == "params":
    for mu_ in a.frictions:
        for h in a.heights:
            for mode in ("A", "B"):
                configs.append({"mu": mu_, "h": h, "mode": mode, "closed_loop": False, "dx": 0.0, "dy": 0.0, "yaw": 0.0})
    for mode in ("A", "B"):
        configs.append({"mu": 0.6, "h": 0.015, "mode": mode, "closed_loop": True, "dx": 0.0, "dy": 0.0, "yaw": 0.0})
else:
    for h in a.heights:
        for i, dx in enumerate((-0.03, 0.0, 0.03)):
            for j, dy in enumerate((-0.03, 0.0, 0.03)):
                configs.append({"mu": a.mu, "h": h, "mode": "B", "closed_loop": True, "dx": dx, "dy": dy,
                                "yaw": (-10.0, 0.0, 10.0)[(i + j) % 3]})
n = len(configs)
strip_envs = ([i for i, c in enumerate(configs) if c["mu"] == 0.6 and c["h"] == 0.015 and not c["closed_loop"]]
              if a.grid == "params" else ([0, 4, 8] if a.video else [0, n - 1]))
video = {i: {"cam_left_head": [], "cam_left_wrist": [], "cam_right_wrist": []} for i in strip_envs} if a.video else {}

cfg = CollectConfig(arm="l")
cfg.scene.head_camera = bool(a.video)
scene = PickCubeScene(n, dev, cfg.cube, cfg.scene)
ik = ArmIK(scene.robot, "l", dev, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
           damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)

# friction: block and table materials per env (combine mode "max" -> effective = the value set)
mus = torch.tensor([c["mu"] for c in configs])
ids_cpu = torch.arange(n)
for obj in (scene.cube, scene.unwrapped.scene["table"]):
    view = obj.root_physx_view
    mats = view.get_material_properties()
    mats[:, :, 0] = mus[:, None].expand(-1, mats.shape[1])
    mats[:, :, 1] = mus[:, None].expand(-1, mats.shape[1])
    view.set_material_properties(mats, ids_cpu)
tm = scene.unwrapped.scene["table"].root_physx_view.get_material_properties()
print(f"[PROBE] table material shapes {tm.shape[1]}, env0 friction now {tm[0, 0, :2].tolist()}; block friction env0 "
      f"{scene.cube.root_physx_view.get_material_properties()[0, 0, :2].tolist()}", flush=True)

xy_yaw = torch.tensor([[a.block[0] + c["dx"], a.block[1] + c["dy"], c["yaw"]] for c in configs], device=dev)
cube_pos0, cube_quat0 = scene.reset(xy_yaw)
for _ in range(2 * cfg.scene.settle_ticks):
    scene.step()
cube_pos0 = scene.cube.data.root_pos_w.clone()
table_w = scene.table_top_z + scene.origins[:, 2]
print(f"[PROBE] {n} envs, block at {a.block}, push {a.push_dir}, table top z {scene.table_top_z:.4f}, tilt {a.tilt} deg, speed {a.speed} m/s", flush=True)

# ------------------------------------------------------------------ hand orientation per mode
tilt = math.radians(a.tilt)
D = torch.tensor([0.0, -1.0, 0.0] if a.push_dir == "-y" else [1.0, 0.0, 0.0], device=dev)   # push direction
L = torch.tensor([1.0, 0.0, 0.0] if a.push_dir == "-y" else [0.0, 1.0, 0.0], device=dev)    # lateral axis
approach = math.sin(tilt) * D + torch.tensor([0.0, 0.0, -math.cos(tilt)], device=dev)        # down, leaning into the push
quats = []
for c in configs:
    cax = D.clone() if c["mode"] == "A" else L.clone()   # A: closing axis along the push; B: across it
    cax = cax - (cax @ approach) * approach
    cax = cax / cax.norm()
    b = torch.cross(approach, cax, dim=0)
    quats.append(mu.quat_from_matrix(torch.stack([cax, b, approach], dim=1)[None])[0])
goal_quat = torch.stack(quats)
h = torch.tensor([c["h"] for c in configs], device=dev)
closed_loop = torch.tensor([c["closed_loop"] for c in configs], device=dev)
tcp_z = table_w + h + PAD_REACH * math.cos(tilt)                     # lowest pad tip at h above the table
pre = cube_pos0.clone()
pre[:, :2] -= (HALF_W + a.standoff) * D[:2]
pre[:, 2] = tcp_z

# ------------------------------------------------------------------ state machine
CLOSE, REACH, DESCEND, APPROACH, PUSH, HOLD, DONE = range(7)
HOVER = 0.03 + 0.04  # m: pad tips this far above the block top while moving over the table (block 4 cm + clearance)
hover = pre.clone()
hover[:, 2] = table_w + 0.04 + HOVER + PAD_REACH * math.cos(tilt)
phase = torch.full((n,), CLOSE, dtype=torch.long, device=dev)
t = torch.zeros(n, dtype=torch.long, device=dev)
start_pos, start_quat = (x.clone() for x in ik.tcp_pose_w())
target = start_pos.clone()
contact_y = torch.zeros(n, device=dev)
contact_off = torch.full((n,), float("nan"), device=dev)
reach_err = torch.zeros(n, device=dev)
reach_ticks = torch.zeros(n, dtype=torch.long, device=dev)
push_err = torch.zeros(n, device=dev)
max_tilt = torch.zeros(n, device=dev)
max_gap = torch.zeros(n, device=dev)
frames = {i: [] for i in strip_envs}
snap_at = set()
reach_dur, close_dur, hold_dur, descend_dur = 5 * FPS, FPS, FPS, 2 * FPS
step_len = a.speed / FPS
up = torch.tensor([0.0, 0.0, 1.0], device=dev)


def smooth(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def block_tilt():
    z = mu.matrix_from_quat(scene.cube.data.root_quat_w)[:, :, 2]
    return torch.rad2deg(torch.acos((z @ up).clamp(-1, 1)))


def snap(tag):
    rgb = scene.wrist_images()["observation.images.rgb.cam_left_wrist"]
    for i in strip_envs:
        frames[i].append((tag, rgb[i].cpu().numpy()))


for tick in range(40 * FPS):
    pos, quat = ik.tcp_pose_w()
    cube = scene.cube.data.root_pos_w
    s = smooth(t.float() / torch.where(phase == DESCEND, descend_dur, reach_dur))
    # targets per phase: REACH = over the table to the hover point above the pre-push spot, DESCEND = straight down
    reach_target = start_pos + s[:, None] * (hover - start_pos)
    descend_target = start_pos + s[:, None] * (pre - start_pos)
    tgt = torch.where((phase == CLOSE)[:, None], start_pos, target)
    tgt = torch.where((phase == REACH)[:, None], reach_target, tgt)
    tgt = torch.where((phase == DESCEND)[:, None], descend_target, tgt)
    moving = (phase == APPROACH) | (phase == PUSH)
    adv_len = step_len * torch.where(phase == APPROACH, 2.0 / 3.0, 1.0)
    along = (target[:, :2] @ D[:2]) + adv_len                                 # progress along the push direction
    lat = torch.where(closed_loop, cube[:, :2] @ L[:2], target[:, :2] @ L[:2])   # lateral: track the block centre
    move_xy = along[:, None] * D[:2] + lat[:, None] * L[:2]
    tgt = torch.where(moving[:, None], torch.cat([move_xy, target[:, 2:3]], -1), tgt)
    target = tgt
    q_tgt = torch.where((phase == CLOSE)[:, None], start_quat, torch.where((phase == REACH)[:, None], quat_slerp(start_quat, goal_quat, s), goal_quat))
    scene.set_arm_targets("l", ik.step(target, q_tgt))
    scene.set_gripper_targets("l", torch.full((n,), GRIP_CLOSED, device=dev))
    if tick % 10 == 0 and strip_envs:
        for i in strip_envs:
            ph = int(phase[i])
            if (ph, i) not in snap_at and ph in (REACH, DESCEND, APPROACH, PUSH, HOLD) and (ph != REACH or t[i] > reach_dur - 2):
                snap_at.add((ph, i))
                snap(("reach", "descend", "approach", "push", "hold", "done")[ph - 1])
    if video:
        head = scene.head_image().cpu().numpy()
        wr = {k: v.cpu().numpy() for k, v in scene.wrist_images().items()}
        for i in strip_envs:
            video[i]["cam_left_head"].append(head[i])
            video[i]["cam_left_wrist"].append(wr["observation.images.rgb.cam_left_wrist"][i])
            video[i]["cam_right_wrist"].append(wr["observation.images.rgb.cam_right_wrist"][i])
    scene.step()
    t += 1
    pos, quat = ik.tcp_pose_w()
    cube = scene.cube.data.root_pos_w
    err = (pos - target).norm(dim=-1)
    # bookkeeping
    tl = block_tilt()
    pushing = phase == PUSH
    max_tilt = torch.where(pushing | (phase == HOLD), torch.maximum(max_tilt, tl), max_tilt)
    gap = ((cube[:, :2] - pos[:, :2]) @ D[:2]) - HALF_W                   # block rear face ahead of the TCP along the push
    max_gap = torch.where(pushing, torch.maximum(max_gap, gap - contact_off.nan_to_num(0.0)), max_gap)  # block ran ahead of the pads
    push_err = torch.where(pushing, torch.maximum(push_err, err), push_err)
    # transitions
    adv = torch.zeros(n, dtype=torch.bool, device=dev)
    adv |= (phase == CLOSE) & (t >= close_dur)
    conv = (err < cfg.grasp.pos_tol) & (mu.quat_error_magnitude(quat, goal_quat) < math.radians(cfg.grasp.ang_tol_deg))
    adv |= (phase == REACH) & (t >= reach_dur) & (conv | (t >= reach_dur + 3 * FPS))
    r_done = (phase == DESCEND) & (t >= descend_dur) & (conv | (t >= descend_dur + 3 * FPS))
    reach_err = torch.where(r_done, err, reach_err)   # error at the pre-push pose (end of the descent)
    reach_ticks = torch.where(r_done, t, reach_ticks)
    adv |= r_done
    moved = (cube[:, :2] - cube_pos0[:, :2]).norm(dim=-1) > 0.002
    c_now = (phase == APPROACH) & moved
    contact_off = torch.where(c_now, gap, contact_off)
    contact_y = torch.where(c_now, pos[:, :2] @ D[:2], contact_y)
    adv |= c_now | ((phase == APPROACH) & (t > 8 * FPS))
    adv |= (phase == PUSH) & ((pos[:, :2] @ D[:2]) >= contact_y + a.distance)
    adv |= (phase == PUSH) & (t > (a.distance / a.speed + 4) * FPS)
    adv |= (phase == HOLD) & (t >= hold_dur)
    if adv.any():
        phase = torch.where(adv, phase + 1, phase)
        t = torch.where(adv, torch.zeros_like(t), t)
        start_pos = torch.where(adv[:, None], pos, start_pos)
        start_quat = torch.where(adv[:, None], quat, start_quat)
        target = torch.where(adv[:, None], pos, target)
    if (phase >= DONE).all():
        break

# ------------------------------------------------------------------ report
cube = scene.cube.data.root_pos_w
disp = cube - cube_pos0
yaw0 = mu.euler_xyz_from_quat(cube_quat0)[2]
yaw1 = mu.euler_xyz_from_quat(scene.cube.data.root_quat_w)[2]
dyaw = torch.rad2deg(torch.atan2(torch.sin(yaw1 - yaw0), torch.cos(yaw1 - yaw0)))
tipped = max_tilt > 30
rows = []
print(f"[PROBE] {'mu':>4} {'h_cm':>4} mode loop   dx    dy  yaw | reach_err_mm ticks | contact_off_cm | push dy_cm dx_cm dz_cm dyaw_deg max_tilt_deg max_gap_cm trk_err_mm | result")
for i, c in enumerate(configs):
    travel = float(disp[i, :2] @ D[:2])
    res = "TIPPED" if tipped[i] else ("lost contact" if max_gap[i] > 0.01 else ("ok" if travel > 0.8 * a.distance else "short"))
    row = {**c, "reach_err_mm": round(1e3 * float(reach_err[i]), 1), "reach_ticks": int(reach_ticks[i]),
           "contact_off_cm": round(1e2 * float(contact_off[i]), 2), "dy_cm": round(1e2 * float(disp[i, 1]), 2),
           "dx_cm": round(1e2 * float(disp[i, 0]), 2), "dz_cm": round(1e2 * float(disp[i, 2]), 2), "dyaw_deg": round(float(dyaw[i]), 1),
           "max_tilt_deg": round(float(max_tilt[i]), 1), "max_gap_cm": round(1e2 * float(max_gap[i]), 2),
           "track_err_mm": round(1e3 * float(push_err[i]), 1), "result": res}
    rows.append(row)
    print(f"[PROBE] {c['mu']:4.1f} {100 * c['h']:4.1f}  {c['mode']}   {'CL' if c['closed_loop'] else 'OL'} {100 * c['dx']:4.0f} {100 * c['dy']:5.0f} {c['yaw']:4.0f} | {row['reach_err_mm']:8.1f} {row['reach_ticks']:5d} |"
          f" {row['contact_off_cm']:8.2f} | {row['dy_cm']:7.2f} {row['dx_cm']:6.2f} {row['dz_cm']:6.2f} {row['dyaw_deg']:8.1f} {row['max_tilt_deg']:10.1f}"
          f" {row['max_gap_cm']:9.2f} {row['track_err_mm']:9.1f} | {res}", flush=True)
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
with open(os.path.join(HERE, "logs", f"probe_push_{a.push_dir[1]}_{a.grid}.json"), "w") as f:
    json.dump({"args": vars(a), "rows": rows}, f, indent=1)
os.makedirs(os.path.join(HERE, "strips"), exist_ok=True)
for i in strip_envs:
    if frames[i]:
        strip = np.concatenate([fr for _, fr in frames[i]], axis=1)
        path = os.path.join(HERE, "strips", f"push_probe_{a.push_dir[1]}_{a.grid}_env{i}_mode{configs[i]['mode']}.png")
        iio.imwrite(path, strip)
        print(f"[PROBE] wrist strip env {i} ({configs[i]['mode']}): {[tag for tag, _ in frames[i]]} -> {path}", flush=True)
for k, i in enumerate(video):
    d = os.path.join(a.video, f"episode_{k:04d}")
    os.makedirs(d, exist_ok=True)
    for cam, fr in video[i].items():
        iio.imwrite(os.path.join(d, f"{cam}.mp4"), np.stack(fr), fps=FPS, codec="libx264", pixelformat="yuv420p", quality=9, macro_block_size=8)
    print(f"[PROBE] video env {i} {configs[i]} -> {d}", flush=True)
print("[PROBE] done", flush=True)
os._exit(0)
