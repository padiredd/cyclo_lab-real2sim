"""Where is the left wrist camera at the yaml start pose? Reads the USD world transforms of the wrist link (checked
against the physics pose) and of the camera prim, and prints the table point straight below the camera and where its
optical axis meets the table (env frame), to place the block "just below the wrist camera"."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np
import torch
from pxr import Usd, UsdGeom
from scene import PickCubeScene
from arm_ik import ArmIK
s = PickCubeScene(1, "cuda:0")
s.reset(torch.tensor([[0.5, 0.3, 0.0]], device="cuda:0"))
for _ in range(5):
    s.step()
ik = ArmIK(s.robot, "l", "cuda:0")
stage = s.unwrapped.sim.stage
root = "/World/envs/env_0/Robot/ffw_bg2_follower/left_arm/arm_l_link7"
def world(path):
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    m = np.array(m).T  # row-major 4x4 with the translation in the last column
    return m[:3, 3], m[:3, :3]
# The USD transforms are not synced from physics (the robot shows its zero-joint pose there), so take the camera's
# offset relative to link7 from USD (static) and apply it to link7's physics pose.
import isaaclab.utils.math as mu
p7u, r7u = world(root)
b7 = s.robot.body_names.index("arm_l_link7")
p7 = s.robot.data.body_pos_w[0, b7].cpu().numpy(); r7 = mu.matrix_from_quat(s.robot.data.body_quat_w[0:1, b7])[0].cpu().numpy()
print(f"[PROBE] link7 USD {p7u.round(4).tolist()} (zero pose) vs physics {p7.round(4).tolist()}")
for name in ("camera_l_bottom_screw_frame/camera_l_link", "camera_l_bottom_screw_frame/camera_l_link/left_wrist_cam"):
    pu, ru = world(f"{root}/{name}")
    rel_p = r7u.T @ (pu - p7u); rel_r = r7u.T @ ru          # camera in link7 frame
    pos = p7 + r7 @ rel_p; rot = r7 @ rel_r                # camera in world at the start pose
    fwd = -rot[:, 2]
    tz = s.table_top_z
    t = (tz - pos[2]) / fwd[2] if fwd[2] < 0 else float("nan")
    hit = pos + t * fwd
    print(f"[PROBE] {name.split('/')[-1]:16s} offset in link7 {rel_p.round(4).tolist()}  world pos {pos.round(4).tolist()}  -Z axis {fwd.round(3).tolist()}"
          f"  below: ({pos[0]:.3f}, {pos[1]:.3f})  axis hits table at ({hit[0]:.3f}, {hit[1]:.3f})")
tcp, _ = ik.tcp_pose_w()
print(f"[PROBE] TCP at start {[round(v, 4) for v in tcp[0].tolist()]}  table top z {s.table_top_z:.4f}  shoulder {[round(v, 3) for v in s.shoulder_pos_env('l')[0].tolist()]}")
print("[PROBE] done", flush=True); os._exit(0)
