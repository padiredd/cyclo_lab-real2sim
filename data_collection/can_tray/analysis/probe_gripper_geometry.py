"""Left gripper geometry in the TCP frame (x = closing axis, z = approach axis, origin = fingertip-link midpoint) for a
range of gripper commands: the inner gap between the fingers along the approach axis (are the pads parallel or a V?)
and how deep an object can sit between the fingers before it meets the palm / proximal links.
Run: data_collection/analysis/run_probe.sh 5 data_collection/can_tray/analysis/probe_gripper_geometry.py gripper_geometry
"""
import os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=True).app
import numpy as np, torch
from pxr import Usd, UsdGeom
import isaaclab.utils.math as mu
from scene import PickCubeScene

scene = PickCubeScene(1, "cuda:0")
r, stage = scene.robot, scene.unwrapped.sim.stage
grip_ids = r.find_joints([f"gripper_l_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
links = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot")) if (p.GetName().startswith("gripper_l_")
         or p.GetName() == "arm_l_link7") and p.GetName() in r.body_names]
tip_l, tip_r, link7 = (r.find_bodies(n)[0][0] for n in ("gripper_l_rh_p12_rn_l2", "gripper_l_rh_p12_rn_r2", "arm_l_link7"))


def mesh_points(prim):
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pts = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):        # visuals may be instanced
        if p.IsA(UsdGeom.Mesh) and "collision" not in str(p.GetPath()).lower():
            rel = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * xf.GetInverse()
            pts += [list(rel.Transform(q)) for q in UsdGeom.Mesh(p).GetPointsAttr().Get()]
    return torch.tensor(pts, dtype=torch.float32, device="cuda:0")


local = {p.GetName(): mesh_points(p) for p in links}
print(f"[PROBE] mesh points per link: { {k: len(v) for k, v in local.items()} }")
print(f"[PROBE] gripper links: {list(local)}")
for g in (0.0, 0.157, 0.2577, 0.45, 0.6):
    q = r.data.default_joint_pos.clone(); q[:, grip_ids] = g
    r.write_joint_state_to_sim(q, torch.zeros_like(q)); scene.targets = q.clone()
    for _ in range(4):
        scene.step()
    d = r.data
    pl, pr, p7 = d.body_pos_w[0, tip_l], d.body_pos_w[0, tip_r], d.body_pos_w[0, link7]
    mid = 0.5 * (pl + pr); c = mu.normalize(pr - pl); a = mid - p7; a = mu.normalize(a - (a @ c) * c)
    rot = torch.stack([c, torch.cross(a, c, dim=0), a], 1)          # world <- TCP columns
    world = {}
    for name, pts in local.items():
        bid = r.body_names.index(name)
        world[name] = ((mu.quat_apply(d.body_quat_w[0, bid].expand(len(pts), 4), pts) + d.body_pos_w[0, bid]) - mid) @ rot
    L, R = world["gripper_l_rh_p12_rn_l2"], world["gripper_l_rh_p12_rn_r2"]
    gaps = []
    for z0 in np.arange(-0.015, 0.041, 0.005):
        sl, sr = L[(L[:, 2] - z0).abs() < 0.0025], R[(R[:, 2] - z0).abs() < 0.0025]
        gaps.append(f"{1000 * (sr[:, 0].min() - sl[:, 0].max()):5.1f}" if len(sl) and len(sr) else "  -  ")
    # deepest structure between the fingers (|x| < 30 mm, |y| < 15 mm) other than the two distal links
    others = torch.cat([v for k, v in world.items() if k not in ("gripper_l_rh_p12_rn_l2", "gripper_l_rh_p12_rn_r2", "arm_l_link7")])
    core = others[(others[:, 0].abs() < 0.03) & (others[:, 1].abs() < 0.015)]
    palm = float(core[:, 2].max()) if len(core) else float("nan")
    # the wrist link (palm, camera mount) inside a cup-sized cylinder (radius 45 mm) around the approach axis
    w7 = world["arm_l_link7"]; rad = w7[:, :2].norm(dim=-1)
    palm45 = float(w7[rad < 0.045][:, 2].max()) if (rad < 0.045).any() else float("nan")
    print(f"[PROBE] g {g:.3f}: inner gap (mm) at z -15..+40 mm (5 mm steps): {' '.join(gaps)} | proximal links reach z {1000 * palm:+.1f} mm,"
          f" wrist/palm within r 45 mm reaches z {1000 * palm45:+.1f} mm")
print("[PROBE] done", flush=True); os._exit(0)
