"""How far toward the robot's RIGHT (-y) can the LEFT hand carry the can and still hold it above the tray?

Per env: the left arm starts at the yaml start, grasps the can at the old block spot (--can_xy, the 250-demo set's centre)
with the approach tilted --tilts deg from vertical, then carries it to a target point (x, y) and holds it upright:
  drop   can bottom --drop_h above the table (first, the carry goes here)
  place  can bottom --place_h above the table (then lowered; rim 5 cm + 1 cm)
The can is round, so while carrying the hand may turn freely about the can's vertical axis: each target is tried with
8 hand directions (the grasp direction + k * 45 deg, k = 0..7). Tilt stays as grasped (keeps the can upright).
Reached = TCP within --pos_tol and --ang_tol of the target after the phase, using the collector's IK (arm_ik.ArmIK:
joint3 locked as in the real demos, or free with --unlock_joint3; posture pull toward the yaml start). Also recorded:
where the hand actually ended (TCP y), and which arm joints sit at a limit. The right arm stays at the yaml start. No can is simulated (the
fingers close to the can width on nothing); self-collision of the left arm with the body/right arm is whatever PhysX does.

Run (inside the container, from the repo root):
  data_collection/analysis/run_probe.sh 5 data_collection/can_tray/analysis/probe_right_reach.py can_right_reach
-> data_collection/can_tray/analysis/right_reach.json (plot: plot_right_reach.py on the host)
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--tilts", type=float, nargs="+", default=[0.0, 15.0, 30.0, 45.0], help="deg from vertical")
p.add_argument("--xs", type=float, nargs=3, default=[0.25, 0.60, 0.05], help="x start, stop, step (m)")
p.add_argument("--ys", type=float, nargs=3, default=[0.10, -0.50, -0.025], help="y start, stop, step (m)")
p.add_argument("--can_xy", type=float, nargs=2, default=[0.48, 0.19], help="can start = the old block spot")
p.add_argument("--grasp_az", type=float, default=-40.0, help="deg; grasp approach direction (0 = +x), real block grasps -83..-8")
p.add_argument("--n_dirs", type=int, default=8)
p.add_argument("--pad_h", type=float, default=0.07, help="pad centre height on the can, above the can bottom (m); can 0.104")
p.add_argument("--drop_h", type=float, default=0.10, help="can bottom above the table at the drop pose (m)")
p.add_argument("--place_h", type=float, default=0.06, help="can bottom above the table at the place pose (m): rim 5 cm + 1 cm")
p.add_argument("--grasp_s", type=float, default=6.0)
p.add_argument("--carry_s", type=float, default=8.0)
p.add_argument("--lower_s", type=float, default=3.0)
p.add_argument("--batch", type=int, default=400, help="envs per batch")
p.add_argument("--pos_tol", type=float, default=0.01)
p.add_argument("--ang_tol", type=float, default=5.0)
p.add_argument("--unlock_joint3", action="store_true", help="let joint3 move (the collector and the real demos keep it fixed)")
p.add_argument("--out", default="data_collection/can_tray/analysis/right_reach.json")
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np, torch
import isaaclab.utils.math as mu
from arm_ik import ArmIK, PAD_SPAN
from collect_config import CollectConfig
from scene import PickCubeScene
from sim_cameras import WRIST_CAMERAS
dev = "cuda:0"
PAD_MID = 0.5 * (PAD_SPAN[0] + PAD_SPAN[1])  # m past the TCP along the approach axis: middle of the finger pads
CAN_GRIP = 0.58                               # gripper joint1 where the pads touch a 57.6 mm can


def no_cameras(env_cfg):
    for cam in WRIST_CAMERAS.values():
        setattr(env_cfg.scene, cam["name"], None)


xs = np.round(np.arange(a.xs[0], a.xs[1] + 1e-6, a.xs[2]), 3)
ys = np.round(np.arange(a.ys[0], a.ys[1] - 1e-6, a.ys[2]), 3)
jobs = [(float(x), float(y), k) for x in xs for y in ys for k in range(a.n_dirs)]
B = min(a.batch, len(jobs))
cfg = CollectConfig(arm="l"); cfg.scene.head_camera = False
scene = PickCubeScene(B, dev, cfg.cube, cfg.scene, cfg_hook=no_cameras)
park = torch.tensor([[1.15, 0.0, 0.0]] * B, device=dev)
scene.reset(park)
org, top = scene.origins, scene.table_top_z
print(f"[PROBE] {len(xs)} x {len(ys)} points x {a.n_dirs} hand directions = {len(jobs)} per tilt, batches of {B}; table {top:.4f}")


def hand(x, y, can_bottom, tilt_deg, az_deg, cax_ref):
    """(N,3) TCP target (world) and (N,4) quat: pads centred on the can axis at (x, y), can bottom at can_bottom above
    the table; approach tilted tilt_deg from vertical toward az_deg; closing axis horizontal, sign nearest cax_ref."""
    t, az = math.radians(tilt_deg), torch.deg2rad(az_deg)
    ap = torch.stack([math.sin(t) * torch.cos(az), math.sin(t) * torch.sin(az), torch.full_like(az, -math.cos(t))], -1)
    cax = torch.stack([-torch.sin(az), torch.cos(az), torch.zeros_like(az)], -1)
    cax = torch.where((cax * cax_ref).sum(-1, keepdim=True) < 0, -cax, cax)
    quat = mu.quat_from_matrix(torch.stack([cax, torch.cross(ap, cax, dim=-1), ap], -1))
    centre = torch.stack([x, y, torch.full_like(x, top + can_bottom + a.pad_h)], -1) + org
    return centre - PAD_MID * ap, quat, cax


def run(ik, target, quat, seconds, grip):
    for _ in range(int(seconds * 15)):
        scene.set_arm_targets("l", ik.step(target, quat))
        scene.set_gripper_targets("l", torch.full((B,), grip, device=dev)); scene.step()
    pos, q = ik.tcp_pose_w()
    err = 1e3 * (pos - target).norm(dim=-1); ang = torch.rad2deg(mu.quat_error_magnitude(q, quat))
    return err, ang, (err < 1e3 * a.pos_tol) & (ang < a.ang_tol), pos - org


def at_limit(ik, tol=0.02):
    """(B,) bitmask of arm joints within tol rad of a limit (bit i = joint i+1)."""
    q, lo, hi = ik.q(), ik.limits[..., 0], ik.limits[..., 1]
    hit = ((q - lo < tol) | (hi - q < tol)).int()
    return (hit * (2 ** torch.arange(7, device=dev))).sum(-1)


out = dict(args=vars(a), joint3="free" if a.unlock_joint3 else "locked", xs=xs.tolist(), ys=ys.tolist(), table_top_z=top,
           shoulder_l=scene.shoulder_pos_env("l")[0].tolist(), results={})
for tilt in a.tilts:
    res = {k: [] for k in ("x", "y", "dir", "grasp_ok", "drop_ok", "place_ok", "drop_err", "drop_ang", "place_err", "place_ang",
                              "drop_tcp", "place_tcp", "drop_limits", "drop_q")}
    for b0 in range(0, len(jobs), B):
        chunk = jobs[b0:b0 + B]; m = len(chunk)
        chunk = chunk + [chunk[-1]] * (B - m)            # pad the last batch
        jx = torch.tensor([c[0] for c in chunk], device=dev); jy = torch.tensor([c[1] for c in chunk], device=dev)
        jk = torch.tensor([c[2] for c in chunk], device=dev, dtype=torch.float32)
        scene.reset(park)
        ik = ArmIK(scene.robot, "l", dev, locked_joints=() if a.unlock_joint3 else cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
                   damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
        _, q0 = ik.tcp_pose_w()
        cax0 = mu.quat_apply(q0, torch.tensor([[1.0, 0.0, 0.0]], device=dev).expand(B, 3))
        # 1. grasp the can at the old block spot (can standing on the table)
        cx = torch.full((B,), a.can_xy[0], device=dev); cy = torch.full((B,), a.can_xy[1], device=dev)
        gpos, gquat, gcax = hand(cx, cy, 0.0, tilt, torch.full((B,), a.grasp_az, device=dev), cax0)
        _, _, g_ok, _ = run(ik, gpos, gquat, a.grasp_s, cfg.grasp.gripper_open)
        # 2. carry to the drop pose, hand turned by k * 360/n_dirs about the can axis
        az = a.grasp_az + jk * 360.0 / a.n_dirs
        dpos, dquat, _ = hand(jx, jy, a.drop_h, tilt, az, gcax)
        d_err, d_ang, d_ok, d_tcp = run(ik, dpos, dquat, a.carry_s, CAN_GRIP)
        d_lim, d_q = at_limit(ik), ik.q()
        # 3. lower to the place pose
        ppos, pquat, _ = hand(jx, jy, a.place_h, tilt, az, gcax)
        p_err, p_ang, p_ok, p_tcp = run(ik, ppos, pquat, a.lower_s, CAN_GRIP)
        for key, v in (("x", jx), ("y", jy), ("dir", jk), ("grasp_ok", g_ok), ("drop_ok", d_ok), ("place_ok", p_ok),
                       ("drop_err", d_err), ("drop_ang", d_ang), ("place_err", p_err), ("place_ang", p_ang),
                       ("drop_tcp", d_tcp), ("place_tcp", p_tcp), ("drop_limits", d_lim), ("drop_q", d_q)):
            res[key] += v[:m].tolist()
        print(f"[PROBE] tilt {tilt:4.0f} batch {b0 // B + 1}/{-(-len(jobs) // B)}: grasp ok {int(g_ok[:m].sum())}/{m}, "
              f"drop ok {int(d_ok[:m].sum())}, place ok {int(p_ok[:m].sum())}", flush=True)
    out["results"][str(int(tilt))] = res
    # furthest-right reachable y per x (any hand direction)
    R = {k: np.array(v) for k, v in res.items()}
    line = []
    for x in xs:
        sel = np.isclose(R["x"], x) & R["grasp_ok"].astype(bool)
        yd = R["y"][sel & R["drop_ok"].astype(bool)]; yp = R["y"][sel & R["place_ok"].astype(bool)]
        line.append(f"x {x:.2f}: drop {yd.min() if len(yd) else float('nan'):+.3f} place {yp.min() if len(yp) else float('nan'):+.3f}")
    print(f"[PROBE] tilt {tilt:.0f}, joint3 {'free' if a.unlock_joint3 else 'locked'}: furthest-right y reached (any hand direction): " + " | ".join(line), flush=True)

json.dump(out, open(a.out, "w"))
print(f"[PROBE] wrote {a.out}")
print("[PROBE] done", flush=True); os._exit(0)
