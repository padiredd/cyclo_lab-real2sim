"""Distance between the left wrist camera and the gripper's fingertips, from the robot model.

Expresses the meshes of every prim under the robot whose path contains "camera_l" (the wrist camera housing and its
mount) and the finger links in the TCP frame (z = approach axis, wrist -> fingertips; origin = fingertip-link midpoint)
and prints, for a few gripper openings: the camera housing's extent along z, the fingertips' end, the gap between them,
and the camera's optical centre. Also the same gap along world vertical at the yaml start pose.
Run: data_collection/analysis/run_probe.sh 4 data_collection/can_tray/analysis/probe_wrist_camera_gap.py wrist_camera_gap
"""
import os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, enable_cameras=True).app
import torch
from pxr import Usd, UsdGeom
import isaaclab.utils.math as mu
from scene import PickCubeScene

scene = PickCubeScene(1, "cuda:0")
r, stage, dev = scene.robot, scene.unwrapped.sim.stage, "cuda:0"
root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
grip_ids = r.find_joints([f"gripper_l_joint{i + 1}" for i in range(4)], preserve_order=True)[0]
tip_l, tip_r, link7 = (r.find_bodies(n)[0][0] for n in ("gripper_l_rh_p12_rn_l2", "gripper_l_rh_p12_rn_r2", "arm_l_link7"))


def local_points(prim, body_prim):
    """Mesh vertices under prim, in body_prim's frame (fixed: the meshes are rigidly attached to their link). USD world
    transforms of simulated links are stale, so the current world pose always comes from the physics data."""
    body_xf = UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    pts = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            xf = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * body_xf
            pts += [list(xf.Transform(q)) for q in UsdGeom.Mesh(p).GetPointsAttr().Get()]
    return torch.tensor(pts, dtype=torch.float32, device=dev)


def to_world(pts, body_id):
    d = r.data
    return mu.quat_apply(d.body_quat_w[0, body_id].expand(len(pts), 4), pts) + d.body_pos_w[0, body_id]


L7 = "/World/envs/env_0/Robot/ffw_bg2_follower/left_arm/arm_l_link7"
link7_meshes = [stage.GetPrimAtPath(f"{L7}/visuals/arm_l_link7"), stage.GetPrimAtPath(f"{L7}/visuals/base")]
cam_frame = stage.GetPrimAtPath(f"{L7}/camera_l_bottom_screw_frame/camera_l_link")
CAM_RADIUS = 0.035     # m; mesh points this close to the camera frame = the D405 housing (42 x 42 x 23 mm) and its mount
link7_prim = stage.GetPrimAtPath(L7)
l7_local = torch.cat([local_points(p, link7_prim) for p in link7_meshes])
cf = (UsdGeom.Xformable(cam_frame).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
      * UsdGeom.Xformable(link7_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()).ExtractTranslation()
cam_local_origin = torch.tensor(list(cf), dtype=torch.float32, device=dev)
cam_local = l7_local[(l7_local - cam_local_origin).norm(dim=-1) < CAM_RADIUS]
fingers = {}
for name, bid in (("gripper_l_rh_p12_rn_l2", tip_l), ("gripper_l_rh_p12_rn_r2", tip_r)):
    prim = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/ffw_bg2_follower/left_arm/{name}")
    fingers[bid] = local_points(prim.GetChild("visuals"), prim)
for g in (0.0, 0.157, 0.2577, 0.79):
    q = r.data.default_joint_pos.clone(); q[:, grip_ids] = g
    r.write_joint_state_to_sim(q, torch.zeros_like(q)); scene.targets = q.clone()
    for _ in range(6):
        scene.step()
    d = r.data
    pl, pr, p7 = d.body_pos_w[0, tip_l], d.body_pos_w[0, tip_r], d.body_pos_w[0, link7]
    mid = 0.5 * (pl + pr); c = mu.normalize(pr - pl); a = mid - p7; a = mu.normalize(a - (a @ c) * c)
    to_tcp = lambda w: (w - mid) @ torch.stack([c, torch.cross(a, c, dim=0), a], 1)
    cam = to_world(cam_local, link7); cam_origin = to_world(cam_local_origin[None], link7)[0]
    fing = torch.cat([to_world(v, bid) for bid, v in fingers.items()])
    ct, ft = to_tcp(cam), to_tcp(fing)
    cam_edge, tips = float(ct[:, 2].max()), float(ft[:, 2].max())
    # world vertical at this pose: lowest camera point vs lowest fingertip point
    cam_low, tip_low = float(cam[:, 2].min()), float(fing[:, 2].min())
    if g == 0.0:
        o = to_tcp(cam_origin[None])[0]
        print(f"[PROBE] camera_l_link frame in the TCP frame: ({1000 * o[0]:+.1f}, {1000 * o[1]:+.1f}, {1000 * o[2]:+.1f}) mm; "
              f"{len(cam)} housing points within {CAM_RADIUS * 1000:.0f} mm of it")
    print(f"[PROBE] gripper {g:.3f}: along the approach axis: camera edge z {1000 * cam_edge:+.1f} mm, fingertips end "
          f"z {1000 * tips:+.1f} mm -> gap {1000 * (tips - cam_edge):.1f} mm | camera housing z {1000 * float(ct[:, 2].min()):+.1f}"
          f"..{1000 * cam_edge:+.1f}, x {1000 * float(ct[:, 0].min()):+.1f}..{1000 * float(ct[:, 0].max()):+.1f}, y "
          f"{1000 * float(ct[:, 1].min()):+.1f}..{1000 * float(ct[:, 1].max()):+.1f} mm | world vertical at the yaml pose: "
          f"camera lowest {1000 * (cam_low - tip_low):.1f} mm above the lowest fingertip point")
print("[PROBE] done", flush=True); os._exit(0)
