"""Measure the real table top's outline from the head camera's clean background picture of a recording session.

The head camera never moves and its pose and lens are fitted (fit_mounts.py, look_post.REAL_CAMERAS), so every pixel
on the table top maps to one point of the table plane (z = TABLE_Z, the user's 29.25 in). Measured lines:
  - the far edge: where the board's crinkled bottom band meets the table (bottom of the bright band), per column;
  - the left and right side edges: the strongest table/floor transition along each image row near the sides.
Each line is back-projected onto the table plane and summarised (median x for the far edge, median y for the sides).

Usage (host, replay-tools venv):
    python real2sim/replay_test/look/measure_table.py --background data_local/replay_test/look/backgrounds/cup/cam_left_head_median_noarm.png \
        --out data_local/replay_test/look/table_cup
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from bake_room import TABLE_Z, qmat, remount  # noqa: E402
from real2sim.common.look_post import REAL_CAMERAS  # noqa: E402


def head_pose(poses, mounts_old, mounts):
    spec = json.load(open(poses))
    row = spec["rows"][0]["cams"]["cam_left_head"]
    old, new = json.load(open(mounts_old)), json.load(open(mounts))
    return remount(np.array(row[:3]), qmat(row[3:]), old["cam_left_head"], new["cam_left_head"])


def to_plane(u, v, pos, R, z=TABLE_Z):
    fx, fy, cx, cy = REAL_CAMERAS["cam_left_head"]["K"]
    d = np.stack([(np.asarray(u, float) - cx) / fx, (np.asarray(v, float) - cy) / fy, np.ones(np.shape(u))], -1) @ R.T
    s = (z - pos[2]) / d[..., 2]
    return pos + s[..., None] * d


def to_pixel(p, pos, R):
    fx, fy, cx, cy = REAL_CAMERAS["cam_left_head"]["K"]
    pc = (np.asarray(p, float) - pos) @ R
    return fx * pc[..., 0] / pc[..., 2] + cx, fy * pc[..., 1] / pc[..., 2] + cy


def far_edge(gray, pos, R, cols, rows=(130, 200)):
    """Per column: the row where the bright band at the board's foot ends and the table begins (largest drop in
    brightness going down, below the band's brightest row)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    out = []
    for u in cols:
        col = g[rows[0]:rows[1], u]
        top = int(np.argmax(col))                       # the band's brightest row
        d = col[top + 1:] - col[top:-1]                 # going down: negative = darker
        if len(d) < 3:
            continue
        k = top + int(np.argmin(d[:25])) + 0.5          # strongest drop within 25 px below the brightest row
        out.append((u, rows[0] + k))
    out = np.array(out)
    xyz = to_plane(out[:, 0], out[:, 1], pos, R)
    return out, xyz


def side_edges(gray, pos, R, rows):
    """Per image row: the left and right table edge = strongest horizontal brightness step (table bright, floor dark)
    in the outer 120 px of the image."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    w = g.shape[1]
    left, right = [], []
    for v in rows:
        r = g[v]
        dl = r[1:121] - r[:120]                         # left side: dark floor -> bright table = positive step
        left.append((int(np.argmax(dl)) + 0.5, v))
        dr = r[w - 120:] - r[w - 121:-1]                # right side: bright table -> dark floor = negative step
        right.append((w - 121 + int(np.argmin(dr)) + 0.5, v))
    left, right = np.array(left), np.array(right)
    return left, to_plane(left[:, 0], left[:, 1], pos, R), right, to_plane(right[:, 0], right[:, 1], pos, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--background", required=True)
    ap.add_argument("--poses", default="data_local/replay_test/look/jobs/b00_camposes/camera_poses.json")
    ap.add_argument("--mounts_old", default="data_local/replay_test/look/mount_base.json")
    ap.add_argument("--mounts", default="data_local/replay_test/look/mounts_m1.json")
    ap.add_argument("--side_rows", type=int, nargs=2, default=(185, 300))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pos, R = head_pose(a.poses, a.mounts_old, a.mounts)
    img = cv2.imread(a.background)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fpx, fxyz = far_edge(gray, pos, R, range(110, 560, 4))
    lpx, lxyz, rpx, rxyz = side_edges(gray, pos, R, range(a.side_rows[0], a.side_rows[1], 3))
    res = {
        "camera_pos": pos.round(4).tolist(),
        "far_edge_x": {"median": float(np.median(fxyz[:, 0])), "p10": float(np.percentile(fxyz[:, 0], 10)),
                       "p90": float(np.percentile(fxyz[:, 0], 90)),
                       "slope_dx_dy": float(np.polyfit(fxyz[:, 1], fxyz[:, 0], 1)[0])},
        "left_edge_y": {"median": float(np.median(lxyz[:, 1])), "x_range": [float(lxyz[:, 0].min()), float(lxyz[:, 0].max())],
                        "slope_dy_dx": float(np.polyfit(lxyz[:, 0], lxyz[:, 1], 1)[0])},
        "right_edge_y": {"median": float(np.median(rxyz[:, 1])), "x_range": [float(rxyz[:, 0].min()), float(rxyz[:, 0].max())],
                         "slope_dy_dx": float(np.polyfit(rxyz[:, 0], rxyz[:, 1], 1)[0])},
        # where the image's bottom row meets the table plane (nearest table point the head camera sees)
        "bottom_row_x": float(to_plane(np.array([336.0]), np.array([375.0]), pos, R)[0, 0]),
    }
    json.dump(res, open(os.path.join(a.out, "table.json"), "w"), indent=1)
    vis = img.copy()
    for (u, v) in fpx:
        cv2.circle(vis, (int(u), int(round(v))), 1, (0, 0, 255), -1)
    for arr in (lpx, rpx):
        for (u, v) in arr:
            cv2.circle(vis, (int(round(u)), int(v)), 1, (0, 255, 0), -1)
    cv2.imwrite(os.path.join(a.out, "edges.png"), cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
