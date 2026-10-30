"""Video: the LEFT hand carries the can to the furthest-right drop points found by probe_right_reach.py.

One row per --jsons file (default: row 1 = joint3 locked, row 2 = joint3 free; for the block-style grasp pass the
right_reach_block_az*.json runs); each row uses its own run's grasp settings. Columns: a front camera (the robot
faces it, so the robot's right is the image LEFT), the head camera, the left wrist camera. For each forward distance in
--xs the arm: pregrasp -> grasp the can at the old block spot -> lift -> carry to the furthest-right drop point reached
at that x (the probe's best tilt and hand direction) -> lower to the place height -> open (the can drops into the tray)
-> back up. The tray (28 x 28 cm, 5 cm walls) is drawn as far right as possible with the drop point inside it (can
centre 9 cm left of the tray centre). Can and tray are visual markers only (no physics); the can follows the real TCP,
so a hand that falls short visibly carries the can short.

Run (inside the container, from the repo root):
  data_collection/analysis/run_probe.sh 5 data_collection/can_tray/analysis/video_right_reach.py can_right_reach_video
-> data_collection/can_tray/analysis/right_reach_raw.mp4 (+ _plan.json); labels: make_right_reach_video.sh (host)
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--jsons", nargs=2, default=["data_collection/can_tray/analysis/right_reach_locked.json",
                                            "data_collection/can_tray/analysis/right_reach_free.json"])
p.add_argument("--xs", type=float, nargs="+", default=[0.30, 0.40, 0.50, 0.60])
p.add_argument("--out", default="data_collection/can_tray/analysis/right_reach_raw.mp4")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import imageio_ffmpeg, torch
import torch.nn.functional as F
import isaaclab.sim as sim_utils
import isaaclab.utils.math as mu
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sensors import CameraCfg
from arm_ik import ArmIK, PAD_SPAN
from collect_config import CollectConfig
from scene import PickCubeScene
from sim_cameras import WRIST_CAMERAS
dev = "cuda:0"
PAD_MID = 0.5 * (PAD_SPAN[0] + PAD_SPAN[1])
CAN_R, CAN_H, CAN_GRIP = 0.0288, 0.104, 0.58
TRAY, RIM, WALL, CAN_TRAVEL = 0.28, 0.05, 0.01, 0.09
PREGRASP, OBS_W, OBS_H = 0.08, 672, 376
runs = [json.load(open(f)) for f in a.jsons]
A = runs[0]["args"]                     # shared: can spot, heights (each row's grasp direction comes from its own run)
OPEN = 0.2577


def best_target(run, x):
    """(tilt, direction k, y) of the furthest-right drop reached at forward distance x (drop and place both reached)."""
    best = None
    for t, r in run["results"].items():
        for xx, y, k, g, d, pl in zip(r["x"], r["y"], r["dir"], r["grasp_ok"], r["drop_ok"], r["place_ok"]):
            if abs(xx - x) < 1e-3 and g and d and pl and (best is None or y < best[2]):
                best = (float(t), int(k), y)
    return best


plan = [[(x, best_target(run, x)) for x in a.xs if best_target(run, x) is not None] for run in runs]
for e, run in enumerate(runs):
    print(f"[PROBE] row {e} joint3 {run['joint3']}, grasp approach {run['args']['grasp_az']:.0f}: " + ", ".join(f"x {x:.2f} -> y {b[2]:+.3f} (tilt {b[0]:.0f}, dir {b[1]})" for x, b in plan[e]))


def add_observer(env_cfg):
    env_cfg.scene.observer_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/observer_cam", update_period=0.0, height=OBS_H, width=OBS_W, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.01, 100.0)))


cfg = CollectConfig(arm="l"); cfg.scene.head_camera = True
scene = PickCubeScene(2, dev, cfg.cube, cfg.scene, cfg_hook=add_observer)
scene.reset(torch.tensor([[1.15, 0.0, 0.0]] * 2, device=dev))
org, top = scene.origins, scene.table_top_z
cam = scene.unwrapped.scene["observer_cam"]
cam.set_world_poses_from_view(org + torch.tensor([1.45, -0.45, 1.40], device=dev), org + torch.tensor([0.40, -0.05, 0.85], device=dev))
wood = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.75, 0.58, 0.33))
tray_mk = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/tray", markers={
    "floor": sim_utils.CuboidCfg(size=(TRAY, TRAY, 0.004), visual_material=wood),
    "wall_x": sim_utils.CuboidCfg(size=(TRAY, WALL, RIM), visual_material=wood),
    "wall_y": sim_utils.CuboidCfg(size=(WALL, TRAY, RIM), visual_material=wood)}))
can_mk = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/can", markers={"can": sim_utils.CylinderCfg(
    radius=CAN_R, height=CAN_H, axis="Z", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.02, 0.10, 0.65)))}))
iks = [ArmIK(scene.robot, "l", dev, locked_joints=cfg.ik.locked_joints if run["joint3"] == "locked" else (),
             max_joint_step=cfg.ik.max_joint_step, damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain) for run in runs]
_, q0 = iks[0].tcp_pose_w()
cax0 = mu.quat_apply(q0[0:1], torch.tensor([[1.0, 0.0, 0.0]], device=dev))[0]


def hand(e, x, y, can_bottom, tilt, az, cax_ref):
    """TCP target (world, env e), quat and closing axis: pads centred on the can axis, can bottom at can_bottom."""
    t, az = math.radians(tilt), math.radians(az)
    ap = torch.tensor([math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t)], device=dev)
    cax = torch.tensor([-math.sin(az), math.cos(az), 0.0], device=dev)
    if float(cax @ cax_ref) < 0:
        cax = -cax
    quat = mu.quat_from_matrix(torch.stack([cax, torch.cross(ap, cax, dim=0), ap], 1)[None])[0]
    centre = torch.tensor([x, y, top + can_bottom + A["pad_h"]], device=dev) + org[e]
    return centre - PAD_MID * ap, quat, cax


# per env: segments (tcp pos, quat, gripper, can mode, tray centre, seconds); can mode: "start" on the table at the spot,
# "hand" follows the TCP, "tray" resting on the tray floor at the drop point
segs = []
for e, run in enumerate(runs):
    L = []; cx, cy = A["can_xy"]
    for x, (tilt, k, y) in plan[e]:
        ra = run["args"]
        gp, gq, gcax = hand(e, cx, cy, 0.0, tilt, ra["grasp_az"], cax0)
        ap = mu.quat_apply(gq[None], torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0]
        lift = (gp + torch.tensor([0, 0, A["drop_h"]], device=dev), gq)
        az = ra["grasp_az"] + k * 360.0 / ra["n_dirs"]
        dp, dq, _ = hand(e, x, y, A["drop_h"], tilt, az, gcax)
        pp, pq, _ = hand(e, x, y, A["place_h"], tilt, az, gcax)
        tray = (x, y - CAN_TRAVEL)
        up = (pp + torch.tensor([0, 0, 0.10], device=dev), pq)
        L += [((gp - PREGRASP * ap, gq), OPEN, "start", tray, 3.0), ((gp, gq), OPEN, "start", tray, 1.5),
              ((gp, gq), CAN_GRIP, "start", tray, 0.6), (lift, CAN_GRIP, "hand", tray, 1.0),
              ((dp, dq), CAN_GRIP, "hand", tray, 6.0), ((pp, pq), CAN_GRIP, "hand", tray, 1.5),
              ((pp, pq), OPEN, "tray", tray, 0.6), (up, OPEN, "tray", tray, 1.2)]
    segs.append(L)
n_ticks = max(sum(int(sg[4] * 15) for sg in L) for L in segs) + 30


def tray_markers(centres):
    """(10, 3) translations and indices for both envs' trays: floor + 4 walls each."""
    tr, idx = [], []
    for e, (x, y) in enumerate(centres):
        o = org[e]; h = top + 0.002
        tr += [o + torch.tensor(v, device=dev) for v in ((x, y, h), (x + TRAY / 2, y, top + RIM / 2), (x - TRAY / 2, y, top + RIM / 2),
                                                          (x, y + TRAY / 2, top + RIM / 2), (x, y - TRAY / 2, top + RIM / 2))]
        idx += [0, 2, 2, 1, 1]
    return torch.stack(tr), torch.tensor(idx, device=dev)


def composite():
    obs, head, wi = cam.data.output["rgb"][..., :3], scene.head_image(), scene.wrist_images()
    rows = []
    for e in range(2):
        w = wi["observation.images.rgb.cam_left_wrist"][e].permute(2, 0, 1)[None].float()
        w = F.interpolate(w, size=(OBS_H, round(w.shape[-1] * OBS_H / w.shape[-2]) // 2 * 2), mode="bilinear")[0]
        rows.append(torch.cat([obs[e], head[e], w.permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8)], 1))
    return torch.cat(rows, 0).cpu().numpy()


cursor = [[0, 0], [0, 0]]
grip = torch.full((2,), OPEN, device=dev)
can_pos = torch.zeros(2, 3, device=dev)
trays = [(0.0, 0.0), (0.0, 0.0)]
writer = None
for tick in range(n_ticks):
    for e in range(2):
        i, k = cursor[e]
        if i < len(segs[e]):
            (pos, quat), g, mode, trays[e], dur = segs[e][i]
            q_arm = iks[e].step(pos.expand(2, 3), quat.expand(2, 4))
            sel = torch.arange(2, device=dev)[:, None] == e
            scene.set_arm_targets("l", torch.where(sel, q_arm, scene.targets[:, scene.arm_ids["l"]]))
            grip[e] = g
            if mode == "start":
                can_pos[e] = torch.tensor([*A["can_xy"], top + CAN_H / 2], device=dev) + org[e]
            elif mode == "hand":
                tp, tq = iks[e].tcp_pose_w()
                ap = mu.quat_apply(tq[e:e + 1], torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0]
                can_pos[e] = tp[e] + PAD_MID * ap - torch.tensor([0, 0, A["pad_h"] - CAN_H / 2], device=dev)
            elif mode == "tray" and k == 0:
                can_pos[e, 2] = org[e, 2] + top + 0.004 + CAN_H / 2      # drops straight down onto the tray floor
            k += 1
            cursor[e] = [i + 1, 0] if k >= int(dur * 15) else [i, k]
    scene.set_gripper_targets("l", grip.clone())
    can_mk.visualize(translations=can_pos)
    t_tr, t_idx = tray_markers(trays)
    tray_mk.visualize(translations=t_tr, marker_indices=t_idx)
    scene.step()
    img = composite()
    if writer is None:
        writer = imageio_ffmpeg.write_frames(a.out, (img.shape[1], img.shape[0]), fps=15, codec="libx264",
                                             pix_fmt_out="yuv420p", quality=8, macro_block_size=2)
        writer.send(None)
    writer.send(img.tobytes())
    if tick % 150 == 0:
        print(f"[PROBE] tick {tick}/{n_ticks}", flush=True)
writer.close()
json.dump([{"joint3": run["joint3"], "grasp_az": run["args"]["grasp_az"], "targets": [dict(x=x, y=b[2], tilt=b[0], dir=b[1]) for x, b in plan[e]]}
           for e, run in enumerate(runs)], open(a.out.replace(".mp4", "_plan.json"), "w"))
print(f"[PROBE] wrote {a.out}")
print("[PROBE] done", flush=True); os._exit(0)
