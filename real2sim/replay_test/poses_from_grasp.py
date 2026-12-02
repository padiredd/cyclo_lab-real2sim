"""Correct the image-fitted object poses with the real grasp: where the real gripper closed on the object pins it down
to a few mm, better than the camera fit (fit_objects.py, ~1-2 cm).

At the moment the real left gripper reaches its stop on the object, the pad point P (the fingertip-link midpoint from the
replay's pose pass, 3 cm further along the approach axis from the real robot's URDF) is on the object:
  block_pick  the block centre is under P (x, y = P) and a face normal is along the closing axis (yaw, mod 90 deg);
  cup_basket  P is on the rim wall: the cup centre moves along the fitted direction to the wall radius from P.
Episodes whose gripper never closes keep the image fit. The basket keeps its image fit.

Usage (host, replay-tools venv; needs a replay run with the pose pass for the fingertip path):
    python real2sim/replay_test/poses_from_grasp.py --task block_pick --episodes data_local/replay_test/block_pick \
        --fit data_local/replay_test/params/block_poses.json --pose_run data_local/replay_test/block_pick_runs/block_v1 \
        --urdf data_local/real_lime_block/raw/0/robot.urdf --out data_local/replay_test/params/block_poses_grasp.json
Prints the correction per episode and writes the corrected poses (SimParams.object_poses format).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "assets", "real_gripper"))
from urdf_fk import link_pose, load  # noqa: E402

PAD_OFFSET = 0.03                                  # m past the finger-link origins (probe_gripper_gap.py --pad_offset)
CUP_WALL_R = 0.0889 / 2 + 0.0013 - 0.0015          # m: the cup collider's rim radius (top + bead) minus half a 3 mm wall


def grasp_moment(e):
    """Index into js_* of the moment the real left gripper reaches its stop, or None if it never closes."""
    g, c = e["js_q"][:, 7], e["cmd_q"][:, 7]
    lo, hi = c.min(), c.max()
    if hi - lo < 0.25:
        return None
    win = e["cmd_t"][c >= lo + 0.8 * (hi - lo)]
    stop = np.median(np.interp(win, e["js_t"], g))
    return int(np.argmax((g > stop - 0.03) & (e["js_t"] > win[0] - 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("block_pick", "cup_basket"), required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--fit", required=True, help="Image-fitted object_poses.json.")
    ap.add_argument("--pose_run", required=True, help="Replay run with the pose pass (sim_pose.npz: real fingertip path).")
    ap.add_argument("--urdf", required=True, help="robot.urdf of a real episode (for the approach axis).")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    J = load(a.urdf)
    fit = json.load(open(a.fit))
    obj = "block" if a.task == "block_pick" else "cup"
    out = {}
    for ep in sorted(fit, key=int):
        e = np.load(os.path.join(a.episodes, f"ep{ep}", "episode.npz"))
        names = json.loads(str(e["meta"]))["state_joints"]
        out[ep] = dict(fit[ep])
        k = grasp_moment(e)
        if k is None:
            print(f"ep{ep:>3}: never closes, image fit kept")
            continue
        t = e["js_t"][k]
        q = {n: float(v) for n, v in zip(names, e["js_q"][k])}
        T7 = link_pose(J, "arm_l_link7", q)
        r2 = link_pose(J, "gripper_l_rh_p12_rn_r2", q)[:3, 3]
        l2 = link_pose(J, "gripper_l_rh_p12_rn_l2", q)[:3, 3]
        approach = (r2 + l2) / 2 - T7[:3, 3]
        approach /= np.linalg.norm(approach)
        pz = np.load(os.path.join(a.pose_run, f"ep{ep}", "sim_pose.npz"))
        tips = np.array([np.interp(t, pz["t"], pz["tips"][:, 0, j]) for j in range(3)])
        P = tips + PAD_OFFSET * approach
        f = fit[ep][obj]
        if obj == "block":
            close = r2 - l2
            yaw = (math.degrees(math.atan2(close[1], close[0])) + 45.0) % 90.0 - 45.0
            new = dict(f, x=round(float(P[0]), 4), y=round(float(P[1]), 4), yaw_deg=round(yaw, 2),
                       source="real grasp: pad midpoint, faces across the closing axis")
            dyaw = (yaw - f["yaw_deg"] + 45.0) % 90.0 - 45.0
            note = f", yaw {dyaw:+5.1f} deg"
        else:
            c0 = np.array([f["x"], f["y"]])
            d = c0 - P[:2]
            c1 = P[:2] + CUP_WALL_R * d / np.linalg.norm(d)
            new = dict(f, x=round(float(c1[0]), 4), y=round(float(c1[1]), 4),
                       source="image fit moved radially so the rim wall is under the real pinch")
            note = f" (pad point was {np.linalg.norm(d) * 100:.1f} cm from the fitted axis, wall at {CUP_WALL_R * 100:.1f})"
        shift = math.hypot(new["x"] - f["x"], new["y"] - f["y"])
        out[ep][obj] = new
        print(f"ep{ep:>3} grasp at {t:5.2f} s: moved {shift * 1000:5.1f} mm{note}")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
