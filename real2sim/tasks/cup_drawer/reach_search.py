"""Reach search for the cup + middle-drawer task (README.md): which hand poses that hold the cup upright put part of the
left FOREARM/ELBOW on the middle drawer's shut front while the gripper and the cup stay clear of the unit?

Kinematic only: the robot alone (no unit, no cup), one candidate TCP pose per env, the IK runs from the start pose for
--ticks ticks, then every arm/gripper link position is recorded and scored against the unit geometry (unit at
--unit_xy, yaw -90: shut fronts at y = unit_y - 0.1715, drawers slide out along -y):
  pusher : an arm segment between link origins (link3..link7) passes, within ARM_R of its axis, the middle drawer's
           front panel at its SHUT position (y), inside its x span and z span: that segment can push the drawer shut
  clear  : the gripper links and the held cup (a vertical cylinder at the grasp) stay out of the unit's footprint
           (y < shut front - margin), so the cup and the gripper never touch the unit
Candidates: TCP grid x * y * z, hand orientations "side" (approach horizontal at yaw psi, closing axis horizontal: a side
grasp of the upright cup) and "top" (approach straight down); with arm joint 3 locked (ArmIK default) and free.
Prints the counts and the best candidates; writes <out>/reach_search.json.
Usage: real2sim/run.sh --gpu 1 --name cupdrawer_reach real2sim/tasks/cup_drawer/reach_search.py --real_setup \
           --out data_local/outputs/real2sim/tasks/cup_drawer/reach
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import itertools
import json
import math
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--unit_xy", type=float, nargs=2, default=(0.45, 0.65))
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--ticks", type=int, default=90)
p.add_argument("--xs", type=float, nargs="+", default=(0.25, 0.32, 0.39, 0.46))
p.add_argument("--ys", type=float, nargs="+", default=(0.30, 0.37, 0.44))
p.add_argument("--dzs", type=float, nargs="+", default=(0.08, 0.14, 0.20), help="TCP height above the table")
p.add_argument("--psis", type=float, nargs="+", default=(-45, -15, 15, 45, 75), help="side-grasp approach yaw (deg from +x)")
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
import isaaclab.utils.math as mu  # noqa: E402

from real2sim.common.arm_ik import ArmIK  # noqa: E402
from real2sim.common.collect_config import SCANNED_TABLE_TOP, BoardConfig, CollectConfig, table_raise_for_inches  # noqa: E402
from real2sim.common.scene import PickCubeScene  # noqa: E402

dev = "cuda:0"
cfg = CollectConfig(arm="l"); cfg.scene.head_camera = False
cfg.scene.robot = a.robot; cfg.scene.cad_gripper = a.cad_gripper
if a.wrist_calib: cfg.scene.wrist_calib = os.path.abspath(a.wrist_calib)
apply_real_sim_args(a, cfg.scene)
if a.table_in is not None: cfg.scene.table_raise = table_raise_for_inches(a.table_in)
if a.board: cfg.scene.board = BoardConfig()
TABLE = SCANNED_TABLE_TOP + cfg.scene.table_raise
UX, UY = a.unit_xy
SHUT_Y = UY - 0.1715                                  # shut front face (unit yaw -90)
UNIT_X = (UX - 0.1495, UX + 0.1495)                   # unit footprint across x (width 0.299)
MID_Z = (TABLE + 0.222, TABLE + 0.347)                # middle basket front panel (floor .. top edge)
MID_X = (UX - 0.12, UX + 0.12)                        # basket width 0.2385
ARM_R = 0.055                                         # arm link radius (m, approximate)
CUP_R, CUP_H = 0.0445, 0.1397
MARGIN = 0.01


def side_quat(psi_deg):
    psi = math.radians(psi_deg)
    z = np.array([math.cos(psi), math.sin(psi), 0.0])          # approach
    x = np.array([-math.sin(psi), math.cos(psi), 0.0])         # closing, horizontal
    y = np.cross(z, x)
    return mat_quat(np.stack([x, y, z], 1))


def top_quat():
    z = np.array([0.0, 0.0, -1.0]); x = np.array([0.0, 1.0, 0.0]); y = np.cross(z, x)
    return mat_quat(np.stack([x, y, z], 1))


def mat_quat(m):
    return mu.quat_from_matrix(torch.tensor(m, dtype=torch.float32)[None])[0].numpy()


cands = []
for lock in (True, False):
    for (x, y, dz) in itertools.product(a.xs, a.ys, a.dzs):
        for psi in a.psis:
            cands.append(dict(lock=lock, x=x, y=y, dz=dz, kind="side", psi=psi, q=side_quat(psi)))
        cands.append(dict(lock=lock, x=x, y=y, dz=dz, kind="top", psi=None, q=top_quat()))
print(f"[REACH] {len(cands)} candidates, table {TABLE:.4f}, shut front y {SHUT_Y:.3f}, middle panel z {MID_Z}", flush=True)

scene = PickCubeScene(a.num_envs, dev, cfg.cube, cfg.scene)
org, n = scene.origins, scene.num_envs
iks = {True: ArmIK(scene.robot, "l", dev), False: ArmIK(scene.robot, "l", dev, locked_joints=())}
arm_ids = scene.robot.find_bodies([f"arm_l_link{i}" for i in range(3, 8)], preserve_order=True)[0]
grip_ids, grip_names = scene.robot.find_bodies("gripper_l_.*")
print(f"[REACH] gripper links: {grip_names}", flush=True)


def seg_hits(pa, pb):
    """Does the capsule pa->pb touch the middle drawer's front panel at its shut y (from the robot side)?"""
    for s in np.linspace(0, 1, 25):
        c = pa + s * (pb - pa)
        if MID_X[0] <= c[0] <= MID_X[1] and MID_Z[0] - ARM_R <= c[2] <= MID_Z[1] + ARM_R \
                and SHUT_Y - ARM_R - 0.02 <= c[1] <= SHUT_Y - ARM_R + 0.03:
            return True
    return False


results = []
batches = [(lock, sub[b0:b0 + n]) for lock in (True, False) for sub in [[c for c in cands if c["lock"] == lock]]
           for b0 in range(0, len(sub), n)]
for bi, (lock, batch) in enumerate(batches):
    k = len(batch)
    scene.reset(torch.tensor([[0.30, -0.45, 0.0]] * n, device=dev))
    pos = torch.tensor([[c["x"], c["y"], TABLE + c["dz"]] for c in batch] + [[0.45, 0.2, TABLE + 0.2]] * (n - k),
                       dtype=torch.float32, device=dev) + org
    quat = torch.tensor(np.stack([c["q"] for c in batch] + [top_quat()] * (n - k)), dtype=torch.float32, device=dev)
    ik = iks[lock]
    for _ in range(a.ticks):
        scene.set_arm_targets("l", ik.step(pos, quat)); scene.step()
    tp, tq = ik.tcp_pose_w()
    err_p = torch.linalg.norm(tp - pos, dim=-1).cpu().numpy()
    err_a = (2 * torch.acos(torch.clamp((tq * quat).sum(-1).abs(), max=1.0))).cpu().numpy()
    links = (scene.robot.data.body_pos_w[:, arm_ids] - org[:, None]).cpu().numpy()
    grips = (scene.robot.data.body_pos_w[:, grip_ids] - org[:, None]).cpu().numpy()
    tcp = (tp - org).cpu().numpy()
    qj = ik.q().cpu().numpy()
    for i, c in enumerate(batch):
        reached = err_p[i] < 0.015 and err_a[i] < math.radians(8)
        pusher = [f"link{j + 3}-{j + 4}" for j in range(4) if seg_hits(links[i, j], links[i, j + 1])]
        # held cup: side grasp -> cup centre ~3 cm past the TCP along the approach, mid-height at the TCP;
        # top grasp -> cup hangs below the TCP (rim at the TCP)
        ap = np.array([math.cos(math.radians(c["psi"])), math.sin(math.radians(c["psi"])), 0.0]) if c["kind"] == "side" else np.zeros(3)
        cc = tcp[i] + 0.03 * ap
        cup_ymax = cc[1] + CUP_R
        cup_zr = (tcp[i, 2] - CUP_H / 2, tcp[i, 2] + CUP_H / 2) if c["kind"] == "side" else (tcp[i, 2] - CUP_H, tcp[i, 2])
        in_unit_x = lambda xx, r: xx + r > UNIT_X[0] and xx - r < UNIT_X[1]
        grip_clear = all(not (in_unit_x(g[0], 0.03) and g[1] + 0.03 > SHUT_Y - MARGIN) for g in grips[i])
        cup_clear = not (in_unit_x(cc[0], CUP_R) and cup_ymax > SHUT_Y - MARGIN)
        cup_above_table = cup_zr[0] > TABLE + 0.01
        results.append({**{k2: v for k2, v in c.items() if k2 != "q"}, "reached": bool(reached),
                        "err_mm": round(float(err_p[i]) * 1000, 1), "err_deg": round(math.degrees(err_a[i]), 1),
                        "pusher": pusher, "grip_clear": bool(grip_clear), "cup_clear": bool(cup_clear),
                        "cup_lifted": bool(cup_above_table), "tcp": tcp[i].round(3).tolist(),
                        "links": links[i].round(3).tolist(), "q": qj[i].round(3).tolist()})
    print(f"[REACH] batch {bi + 1}/{len(batches)}: {sum(r['reached'] for r in results)}/{len(results)} reached so far", flush=True)

good = [r for r in results if r["reached"] and r["pusher"] and r["grip_clear"] and r["cup_clear"] and r["cup_lifted"]]
for lock in (True, False):
    sub = [r for r in results if r["lock"] == lock]
    print(f"[REACH] joint3 {'LOCKED' if lock else 'FREE'}: reached {sum(r['reached'] for r in sub)}/{len(sub)}, "
          f"reached+pusher {sum(r['reached'] and bool(r['pusher']) for r in sub)}, "
          f"all conditions {sum(r in good for r in sub)}", flush=True)
for r in sorted(good, key=lambda r: (r["err_mm"]))[:12]:
    print(f"[REACH] GOOD lock={r['lock']} {r['kind']} psi={r['psi']} tcp={r['tcp']} err={r['err_mm']}mm/{r['err_deg']}deg "
          f"pusher={r['pusher']}", flush=True)
os.makedirs(a.out, exist_ok=True)
json.dump(results, open(os.path.join(a.out, "reach_search.json"), "w"), indent=0)
print(f"[REACH] summary: {len(good)} poses meet all conditions -> {a.out}/reach_search.json", flush=True)
os._exit(0)
