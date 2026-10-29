"""Reach map for the push hand pose: where on the table can the IK put the closed gripper's pad tips at a given height
with a (near-)vertical approach, closing axis along world y (fingers side by side across a forward push)?
One env per grid point; the block is parked out of the way. Prints the final TCP position error (mm) per point after
--seconds of IK, for the given --tilt (deg from vertical, wrist leaning back toward -x) and joint3 locked/unlocked.
Run: docker exec cyclo_lab bash -c 'data_collection/analysis/run_probe.sh 4 data_collection/analysis/probe_reach_map.py reach_map --tilt 0'
"""
import argparse, math, os, sys
HERE = os.path.dirname(os.path.realpath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--tilt", type=float, default=0.0)
p.add_argument("--tip_height", type=float, default=0.025, help="Lowest pad tip above the table (m).")
p.add_argument("--xs", type=float, nargs=3, default=[0.28, 0.56, 0.04], help="x start, stop, step")
p.add_argument("--ys", type=float, nargs=3, default=[0.07, 0.31, 0.06])
p.add_argument("--unlock_joint3", action="store_true")
p.add_argument("--seconds", type=float, default=6.0)
AppLauncher.add_app_launcher_args(p); a = p.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np, torch
import isaaclab.utils.math as mu
from arm_ik import ArmIK, PAD_REACH
from collect_config import CollectConfig
from scene import PickCubeScene
dev = "cuda:0"
xs = np.arange(a.xs[0], a.xs[1] + 1e-6, a.xs[2]); ys = np.arange(a.ys[0], a.ys[1] + 1e-6, a.ys[2])
pts = [(x, y) for y in ys for x in xs]; n = len(pts)
cfg = CollectConfig(arm="l"); cfg.scene.head_camera = False
scene = PickCubeScene(n, dev, cfg.cube, cfg.scene)
ik = ArmIK(scene.robot, "l", dev, locked_joints=() if a.unlock_joint3 else cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
           damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
scene.reset(torch.tensor([[0.9, -0.6, 0.0]] * n, device=dev))
tilt = math.radians(a.tilt)
approach = torch.tensor([math.sin(tilt), 0.0, -math.cos(tilt)], device=dev)
cax = torch.tensor([0.0, 1.0, 0.0], device=dev); b = torch.cross(approach, cax, dim=0)
quat = mu.quat_from_matrix(torch.stack([cax, b, approach], dim=1)[None]).expand(n, 4)
z = scene.table_top_z + scene.origins[:, 2] + a.tip_height + PAD_REACH * math.cos(tilt)
target = torch.tensor(pts, device=dev, dtype=torch.float32)
target = torch.cat([target + scene.origins[:, :2], z[:, None]], -1)
for _ in range(int(a.seconds * 15)):
    scene.set_arm_targets("l", ik.step(target, quat)); scene.set_gripper_targets("l", torch.full((n,), 1.1, device=dev)); scene.step()
pos, q = ik.tcp_pose_w()
err = 1e3 * (pos - target).norm(dim=-1); ang = torch.rad2deg(mu.quat_error_magnitude(q, quat))
print(f"[PROBE] reach map: tilt {a.tilt} deg, pad tip {100 * a.tip_height:.1f} cm above table, joint3 {'UNLOCKED' if a.unlock_joint3 else 'locked'}; TCP position error mm (orientation error deg) after {a.seconds} s")
print("[PROBE]   y\\x " + " ".join(f"{x:7.2f}" for x in xs))
for j, y in enumerate(ys):
    row = " ".join(f"{err[j * len(xs) + i]:4.0f}({ang[j * len(xs) + i]:2.0f})" for i in range(len(xs)))
    print(f"[PROBE]  {y:.2f}  {row}")
print("[PROBE] done", flush=True); os._exit(0)
