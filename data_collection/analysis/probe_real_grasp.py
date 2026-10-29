"""Measure, in the simulator, how the real put-blocks-in-bowl demos grasp the block, and the sim gripper geometry.

Reads data_local/real_demos/put-blocks-in-bowl/put_blocks_in_bowl_15fps.npz (observation.state per episode at 15 fps,
exported from the Hugging Face dataset's cached 15 fps tables) and, for the left-arm pick of each requested episode,
writes the recorded joint positions into the sim robot and reads the fingertip frame by forward kinematics:
  - TCP = midpoint of the two fingertip links (gripper_l_rh_p12_rn_l2 / _r2), position in the env frame,
  - approach axis (wrist -> fingertips) and its tilt from vertical, closing axis (left tip -> right tip) yaw,
  - fingertip gap.
Also prints the finger gap and the finger-pad mesh extents for a range of gripper joint values, so the block size can
be inferred from where the real fingers stopped (gripper_l_joint1 ~ 0.75) and the planner can keep the pads off the table.

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh data_collection/analysis/probe_real_grasp.py --episodes 0 1 2 3 4 5
"""
import argparse
import os
import sys

REPO = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(REPO, "data_collection"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--npz", default="data_local/real_demos/put-blocks-in-bowl/put_blocks_in_bowl_15fps.npz")
parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
parser.add_argument("--trace_episode", type=int, default=0, help="Print the TCP every 10 frames for this episode.")
parser.add_argument("--close_thresh", type=float, default=0.4, help="gripper_l_joint1 command above this = closing.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math

import numpy as np
import torch
from pxr import Usd, UsdGeom

import isaaclab.utils.math as mu
from scene import PickCubeScene

ARM_L = [f"arm_l_joint{i + 1}" for i in range(7)]
ARM_R = [f"arm_r_joint{i + 1}" for i in range(7)]
GRIP_L = [f"gripper_l_joint{i + 1}" for i in range(4)]
GRIP_R = [f"gripper_r_joint{i + 1}" for i in range(4)]
HEAD_LIFT = ["head_joint1", "head_joint2", "lift_joint"]  # state[16:19]


def mesh_points_in_link(stage, link_path):
    """All mesh vertices under link_path, in the link frame (N, 3)."""
    link = stage.GetPrimAtPath(link_path)
    link_xf = UsdGeom.Xformable(link).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pts = []
    for prim in Usd.PrimRange(link):
        if prim.IsA(UsdGeom.Mesh):
            rel = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * link_xf.GetInverse()
            pts += [list(rel.Transform(p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
    return torch.tensor(pts, dtype=torch.float32)


class Probe:
    def __init__(self, penv):
        self.penv, self.robot = penv, penv.robot
        r = self.robot
        self.ids = {n: r.find_joints(n)[0][0] for n in ARM_L + ARM_R + GRIP_L + GRIP_R + HEAD_LIFT}
        self.link7 = r.find_bodies("arm_l_link7")[0][0]
        self.tip_l, self.tip_r = (r.find_bodies(n)[0][0] for n in ("gripper_l_rh_p12_rn_l2", "gripper_l_rh_p12_rn_r2"))
        stage = penv.unwrapped.sim.stage
        paths = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"))
                 if p.GetName() in ("gripper_l_rh_p12_rn_l2", "gripper_l_rh_p12_rn_r2")}
        self.pts = {n: mesh_points_in_link(stage, paths[n]).to(penv.device) for n in paths}
        self.org = penv.origins[0]
        self.use_head_lift = True

    def set_joints(self, state_row=None, grip=None, ticks=4):
        """Write a real state row (22) and/or a left gripper value into env 0, hold it for a few ticks."""
        q = self.robot.data.default_joint_pos.clone()
        if state_row is not None:
            for names, sl in ((ARM_L, slice(0, 7)), (ARM_R, slice(8, 15))):
                for n, v in zip(names, state_row[sl]):
                    q[:, self.ids[n]] = float(v)
            for n in GRIP_L:
                q[:, self.ids[n]] = float(state_row[7])
            for n in GRIP_R:
                q[:, self.ids[n]] = float(state_row[15])
            if self.use_head_lift:
                for n, v in zip(HEAD_LIFT, state_row[16:19]):
                    q[:, self.ids[n]] = float(v)
        if grip is not None:
            for n in GRIP_L:
                q[:, self.ids[n]] = grip
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.penv.targets = q.clone()
        for _ in range(ticks):
            self.penv.step()

    def tcp(self):
        """dict: TCP position (env frame), approach axis, closing axis (world), tilt from vertical, closing yaw, gap."""
        d = self.robot.data
        pl, pr = d.body_pos_w[0, self.tip_l], d.body_pos_w[0, self.tip_r]
        p7 = d.body_pos_w[0, self.link7]
        mid = 0.5 * (pl + pr)
        c = mu.normalize(pr - pl)
        a = mid - p7
        a = mu.normalize(a - (a @ c) * c)
        return dict(pos=(mid - self.org).tolist(), approach=a.tolist(), closing=c.tolist(),
                    tilt_deg=math.degrees(math.acos(float(-a[2]))), closing_yaw_deg=math.degrees(math.atan2(float(c[1]), float(c[0]))),
                    approach_az_deg=math.degrees(math.atan2(float(a[1]), float(a[0]))),
                    gap=float(torch.linalg.norm(pr - pl)), link7=(p7 - self.org).tolist())

    def pad_extents(self):
        """Finger pad mesh extents in the TCP frame (x = closing axis l->r, z = approach): inner gap and reach past the tip origins."""
        d = self.robot.data
        t = self.tcp()
        mid = torch.tensor(t["pos"], device=self.penv.device) + self.org
        c, a = torch.tensor(t["closing"], device=mid.device), torch.tensor(t["approach"], device=mid.device)
        b = torch.cross(a, c, dim=0)
        rot = torch.stack([c, b, a], dim=1)  # columns
        out = {}
        for name, bid in (("gripper_l_rh_p12_rn_l2", self.tip_l), ("gripper_l_rh_p12_rn_r2", self.tip_r)):
            w = mu.quat_apply(d.body_quat_w[0, bid].expand(len(self.pts[name]), 4), self.pts[name]) + d.body_pos_w[0, bid]
            loc = (w - mid) @ rot
            out[name] = (loc.min(0).values.tolist(), loc.max(0).values.tolist())
        inner = out["gripper_l_rh_p12_rn_r2"][0][0] - out["gripper_l_rh_p12_rn_l2"][1][0]
        reach = max(out["gripper_l_rh_p12_rn_l2"][1][2], out["gripper_l_rh_p12_rn_r2"][1][2])
        return inner, reach, out


def fmt(v, nd=3):
    return [round(x, nd) for x in v]


def main():
    data = np.load(os.path.join(REPO, args_cli.npz))
    penv = PickCubeScene(1, "cuda:0")
    pr = Probe(penv)
    print(f"[PROBE] fixed base {penv.robot.is_fixed_base}; env origin {pr.org.tolist()}; block start {penv.cube_pose_env()[0, :3].tolist()}")
    names = penv.robot.body_names
    for n in ("base_link", "lift_link", "arm_base_link", "arm_l_link1", "arm_l_link2", "arm_l_link3", "arm_l_link4", "arm_l_link5", "arm_l_link6", "arm_l_link7"):
        if n in names:
            print(f"[PROBE] sim body {n} at yaml start: {fmt(penv.robot.data.body_pos_w[0, names.index(n)].tolist(), 4)}")
    print("[PROBE] sim default head/lift:", [round(float(penv.robot.data.default_joint_pos[0, pr.ids[n]]), 4) for n in HEAD_LIFT],
          " real episode 0 head/lift:", fmt(data["state_000"][0, 16:19].tolist(), 4))

    # ---- gripper geometry vs joint value (yaml start arm pose)
    print("[PROBE] gripper joint -> fingertip gap (link origins), inner pad gap, pad reach past tip origins along approach")
    for g in (0.0, 0.13, 0.2577, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1):
        pr.set_joints(grip=g)
        t = pr.tcp(); inner, reach, _ = pr.pad_extents()
        print(f"[PROBE]   g {g:.3f}: tip gap {t['gap']:.4f}  inner pad gap {inner:.4f}  pad reach {reach:.4f}")
    pr.set_joints(grip=0.2577)
    _, _, ext = pr.pad_extents()
    print("[PROBE] pad mesh extents in TCP frame at 0.2577:", {k: (fmt(v[0]), fmt(v[1])) for k, v in ext.items()})
    t = pr.tcp()
    print(f"[PROBE] yaml start TCP: pos {fmt(t['pos'])} tilt {t['tilt_deg']:.1f} closing yaw {t['closing_yaw_deg']:.1f} link7 {fmt(t['link7'])}")

    # ---- trace of one real episode
    S = data[f"state_{args_cli.trace_episode:03d}"]; A = data[f"action_{args_cli.trace_episode:03d}"]
    print(f"[PROBE] episode {args_cli.trace_episode} trace (every 10 frames): frame, grip_l state/cmd, TCP pos, tilt, closing yaw, gap")
    ic = int(np.argmax(A[:, 7] > args_cli.close_thresh))
    for i in range(max(ic - 120, 0), min(ic + 40, len(S)), 10):
        pr.set_joints(state_row=S[i])
        t = pr.tcp()
        print(f"[PROBE]   {i:4d} {S[i, 7]:.3f}/{A[i, 7]:.3f}  pos {fmt(t['pos'])}  tilt {t['tilt_deg']:5.1f} az {t['approach_az_deg']:6.1f}  yaw {t['closing_yaw_deg']:6.1f}  gap {t['gap']:.3f}")

    # ---- grasp pose of several episodes: first frame of the left close command, and 1 s / 3 s before it
    print("[PROBE] per episode: close frame, TCP at close (pos, tilt, closing yaw), TCP 1 s before, 3 s before, start-of-reach frame")
    for e in args_cli.episodes:
        if f"state_{e:03d}" not in data:
            print(f"[PROBE]   ep {e:03d} not in the npz (missing on the hub)")
            continue
        S = data[f"state_{e:03d}"]; A = data[f"action_{e:03d}"]
        ic = int(np.argmax(A[:, 7] > args_cli.close_thresh))
        moving = np.abs(S[:, :7] - S[0, :7]).max(1) > 0.03
        i_start = int(np.argmax(moving))
        rows = []
        for i in (ic, max(ic - 15, 0), max(ic - 45, 0)):
            pr.set_joints(state_row=S[i]); t = pr.tcp()
            rows.append(f"pos {fmt(t['pos'])} tilt {t['tilt_deg']:5.1f} az {t['approach_az_deg']:6.1f} yaw {t['closing_yaw_deg']:6.1f}")
        pr.set_joints(state_row=S[i_start]); t0 = pr.tcp()
        print(f"[PROBE]   ep {e:03d} close@{ic} ({ic / 15:.1f} s): {rows[0]} | -1s: {rows[1]} | -3s: {rows[2]} | reach starts@{i_start} TCP {fmt(t0['pos'])}")
    print("[PROBE] done", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
