"""Summarize a collected set (no Isaac Sim needed): per-episode outcome; per phase, where the hand and the cube were
and how far the hand was from its target; the hand pose at the close command compared with the closest real grasp.
Writes <episode>/phase_ticks.json (first tick of each phase) for make_strips.sh (host ffmpeg).

Usage: /isaac-sim/python.sh real2sim/tools/inspect_episodes.py data_local/sim_demos/<name> [--detail N] [--no_real]
"""
import argparse
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
PHASES = ("reach", "approach", "close", "hold", "lift", "final", "done")
CLOSE = 2
REAL_POSES = os.path.join(HERE, "..", "tasks", "block_pick", "data", "real_grasp_poses.txt")
REAL_NPZ = os.path.join(HERE, "..", "..", "data_local", "real_demos", "put-blocks-in-bowl", "put_blocks_in_bowl_15fps.npz")

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--detail", type=int, default=3, help="Episodes to print phase by phase.")
ap.add_argument("--no_real", action="store_true", help="Skip the comparison with the real grasps.")
args = ap.parse_args()
np.set_printoptions(precision=3, suppress=True, linewidth=200)


def hand_angles(quat_wxyz):
    """Approach tilt from vertical, approach azimuth and closing-axis yaw (deg) of a TCP orientation."""
    w, x, y, z = quat_wxyz
    # columns of the rotation matrix: x = closing axis, z = approach axis
    cx = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    az_ = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -az_[2]))))
    return tilt, math.degrees(math.atan2(az_[1], az_[0])), math.degrees(math.atan2(cx[1], cx[0]))


def load_real():
    """Real grasps: list of (episode, close frame, pos, tilt, az, yaw) and the joint states npz."""
    if args.no_real or not (os.path.exists(REAL_POSES) and os.path.exists(REAL_NPZ)):
        return None, None
    rows = []
    for line in open(REAL_POSES):
        m = re.search(r"ep (\d+) close@(\d+) .*?pos \[([-\d.]+), ([-\d.]+), ([-\d.]+)\] tilt\s+([-\d.]+) az\s+([-\d.]+) yaw\s+([-\d.]+)", line)
        if m:
            v = [float(g) for g in m.groups()]
            rows.append((int(v[0]), int(v[1]), np.array(v[2:5]), v[5], v[6], v[7]))
    return rows, np.load(REAL_NPZ)


index = json.load(open(os.path.join(args.src, "index.json")))
eps = index["episodes"]
print(f"{len(eps)} episodes saved, {sum(e['success'] for e in eps)} successful")
for e in eps:
    print(f"  ep {e['episode']:04d} {'OK  ' if e['success'] else 'FAIL'} len {e['length']:3d}  cube at "
          f"({e['cube_settled_pos'][0]:.3f}, {e['cube_settled_pos'][1]:.3f}) yaw {e['cube_init_xy_yaw'][2]:6.1f}  "
          f"tilt {e['grasp_tilt_deg']:4.1f} az {e['grasp_azimuth_deg']:6.1f}  lift {e['cube_lift']:.3f}  "
          f"grip end {e['gripper_joint1_end']:.3f}  final {e['final_phase']}")
real, real_npz = load_real()
for e in eps[:args.detail]:
    ep_dir = os.path.join(args.src, f"episode_{e['episode']:04d}")
    d = np.load(os.path.join(ep_dir, "obs.npz"))
    ph, tcp, tgt, cube, st, act = d["phase"], d["tcp_pose"], d["tcp_target"], d["cube_pose"], d["state"], d["action"]
    print(f"\n== episode {e['episode']}: T={len(ph)}  cube start {cube[0, :3]}")
    starts = {}
    for p in range(int(ph.max()) + 1):
        ii = np.where(ph == p)[0]
        if len(ii) == 0:
            continue
        i0, i1 = int(ii[0]), int(ii[-1])
        starts[PHASES[p]] = i0
        err = np.linalg.norm(tcp[i1, :3] - tgt[i1, :3])
        print(f"  {PHASES[p]:8s} ticks {i0:3d}-{i1:3d}  tcp {tcp[i0, :3]} -> {tcp[i1, :3]}  target err {err:.3f}"
              f"  cube {cube[i1, :3]}  grip q {st[i1, 7]:.3f} cmd {act[i1, 7]:.3f}")
    with open(os.path.join(ep_dir, "phase_ticks.json"), "w") as f:
        json.dump({**starts, "end": int(len(ph) - 1)}, f)
    if "close" in starts:
        ic = starts["close"]
        tilt, az, yaw = hand_angles(tcp[ic, 3:])
        print(f"  hand at close: pos {tcp[ic, :3]} tilt {tilt:.1f} az {az:.1f} closing yaw {yaw:.1f}  joints {st[ic, :7]}")
        if real:
            # closest real grasp by hand position and approach angles
            best = min(real, key=lambda r: np.linalg.norm(r[2] - tcp[ic, :3]) * 10 + abs(r[3] - tilt) / 30 + abs(r[4] - az) / 60)
            rq = real_npz[f"state_{best[0]:03d}"][best[1], :7]
            print(f"  closest real ep {best[0]:03d}: pos {best[2]} tilt {best[3]:.1f} az {best[4]:.1f} yaw {best[5]:.1f}  joints {rq}")
            print(f"  joint difference sim - real: {st[ic, :7] - rq}")
    print(f"  arm joints at end {st[-1, :7]}")
