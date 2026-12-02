"""Where are the real ceiling lights? Read them off the table: the glossy table top mirrors the ceiling.

Every table pixel of a real frame shows the table's own grey plus a (blurred) mirror image of whatever is above it in
the mirror direction. With the camera's pose known at that moment (look_server.py camera_poses job: the sim robot at
the real measured joints, calibrated mounts), each table pixel's viewing ray is reflected off the table plane and
followed up to a horizontal plane at height H; the pixel's brightness (relative to the frame's typical table
brightness, which removes the cameras' auto exposure) is added to that spot of the plane. Over thousands of frames from
the two moving wrist cameras and the head camera this paints a picture of the ceiling's lights as the table reflects
them. With the right H the pictures from different camera positions fall on top of each other; H is scanned and the
sharpest picture kept.

Usage (host, replay-tools venv):
    python real2sim/replay_test/look/ceiling_map.py <jobs>/b00_camposes/camera_poses.json --episodes_root data_local/replay_test \
        --out data_local/replay_test/look/ceiling [--heights 2.0 3.6 0.1] [--stride 3]
Writes <out>/ceiling_H<h>.png (all cameras), ceiling_<cam>.png at the best height, ceiling.npz (the maps) and scan.json.
"""
import argparse
import json
import os

import cv2
import numpy as np

TABLE_Z = 0.743                       # m, the real table top (29.25 in)
TABLE_X, TABLE_Y = (0.06, 1.18), (-0.95, 0.95)   # m, table area used (inside the edges, in front of the board)
GRID_X, GRID_Y, CELL = (-3.0, 5.0), (-4.0, 4.0), 0.04


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pixel_rays(cam, intr, rot90, down):
    """Unit-z camera-frame rays of the down-sampled real image's pixels, (h, w, 3). Wrist videos are the sensor's
    landscape image turned a quarter (np.rot90 k = rot90): video pixel (r, c) is sensor pixel (row c, col W - 1 - r)."""
    K = np.array(intr["K"]).reshape(3, 3)
    W, H = intr["width"], intr["height"]
    if cam == "cam_left_head" or rot90 % 4 == 0:
        h, w = H // down, W // down
        r, c = np.mgrid[0:h, 0:w]
        u, v = (c + 0.5) * down - 0.5, (r + 0.5) * down - 0.5
    else:
        assert rot90 % 4 == 1
        h, w = W // down, H // down                      # the video is W tall, H wide
        r, c = np.mgrid[0:h, 0:w]
        v = (c + 0.5) * down - 0.5                       # sensor row
        u = W - 1 - ((r + 0.5) * down - 0.5)             # sensor column
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)


def table_like(bgr):
    """Table pixels by colour: grey (no hue: not an object, not the lab's coloured clutter) and not dark (not the
    robot, not a deep shadow)."""
    f = bgr.astype(np.int16)
    return (f.max(-1) - f.min(-1) < 28) & (f.mean(-1) > 75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("poses")
    ap.add_argument("--episodes_root", default="data_local/replay_test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heights", type=float, nargs=3, default=(2.0, 3.6, 0.1))
    ap.add_argument("--stride", type=int, default=2, help="use every stride-th moment")
    ap.add_argument("--down", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = json.load(open(a.poses))
    cams = list(spec["intrinsics"])
    rays = {c: pixel_rays(c, spec["intrinsics"][c], spec["wrist_rot90"], a.down) for c in cams}
    heights = np.arange(a.heights[0], a.heights[1] + 1e-6, a.heights[2])
    nx, ny = round((GRID_X[1] - GRID_X[0]) / CELL), round((GRID_Y[1] - GRID_Y[0]) / CELL)
    acc = {c: np.zeros((len(heights), 3, nx, ny), np.float64) for c in cams}   # sum, sum of squares, count
    caps, metas = {}, {}
    rows = spec["rows"][::a.stride]
    for k, row in enumerate(rows):
        key = (row["task"], row["ep"])
        if key not in metas:
            d = np.load(os.path.join(a.episodes_root, row["task"], f"ep{row['ep']}", "episode.npz"))
            metas[key] = (json.loads(str(d["meta"])), {c: d[f"{c}_t"] for c in cams})
            caps = {c: cv2.VideoCapture(metas[key][0]["videos"][c]) for c in cams}
        meta, times = metas[key]
        for c in cams:
            cap = caps[c]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(times[c] - row["t"]))))
            ok, f = cap.read()
            if not ok:
                continue
            h, w = rays[c].shape[:2]
            small = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
            pose = np.array(row["cams"][c])
            d_w = rays[c] @ quat_to_mat(pose[3:]).T                      # world ray directions (h, w, 3)
            ok_ray = d_w[..., 2] < -0.05
            s = (TABLE_Z - pose[2]) / np.where(ok_ray, d_w[..., 2], -1.0)
            P = pose[:3] + s[..., None] * d_w
            m = (ok_ray & table_like(small) & (P[..., 0] > TABLE_X[0]) & (P[..., 0] < TABLE_X[1])
                 & (P[..., 1] > TABLE_Y[0]) & (P[..., 1] < TABLE_Y[1]))
            if m.sum() < 200:
                continue
            lum = small.astype(np.float32).mean(-1)
            rel = lum[m] / np.median(lum[m])                              # 1 = this frame's plain table
            P, d = P[m], d_w[m]
            slope = d[:, :2] / -d[:, 2:3]                                 # horizontal travel per metre of rise
            for hi, H in enumerate(heights):
                Q = P[:, :2] + (H - TABLE_Z) * slope
                ix = np.floor((Q[:, 0] - GRID_X[0]) / CELL).astype(int)
                iy = np.floor((Q[:, 1] - GRID_Y[0]) / CELL).astype(int)
                ok2 = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
                flat = ix[ok2] * ny + iy[ok2]
                for j, val in enumerate((rel[ok2], rel[ok2] ** 2, np.ones(ok2.sum()))):
                    acc[c][hi, j] += np.bincount(flat, weights=val, minlength=nx * ny).reshape(nx, ny)
        if k % 200 == 0:
            print(f"{k}/{len(rows)} moments", flush=True)
    total = sum(acc.values())
    scan = []
    for hi, H in enumerate(heights):
        s, s2, n = total[hi]
        seen = n >= 30
        mean = np.where(seen, s / np.maximum(n, 1), 0)
        var = np.where(seen, s2 / np.maximum(n, 1) - mean ** 2, 0)
        # sharp picture = bright spots stand out (spread of the cell means) while each cell's own readings agree
        scan.append({"H": round(float(H), 2), "cells": int(seen.sum()), "spread": float(mean[seen].std()),
                     "within": float(np.sqrt(var[seen].mean())), "peak": float(np.percentile(mean[seen], 99.5))})
        scan[-1]["score"] = scan[-1]["spread"] / scan[-1]["within"]
        print(scan[-1], flush=True)
    best = int(np.argmax([r["score"] for r in scan]))
    json.dump({"scan": scan, "best_H": scan[best]["H"], "grid_x": GRID_X, "grid_y": GRID_Y, "cell": CELL},
              open(os.path.join(a.out, "scan.json"), "w"), indent=1)

    def picture(arr):
        s, _, n = arr
        mean = np.where(n >= 30, s / np.maximum(n, 1), 0.9)
        img = np.clip((mean - 0.9) / 1.1, 0, 1)                        # 0.9 .. 2.0 x the plain table
        img = (255 * img).astype(np.uint8)
        img[n < 30] = 40
        # rows = x (far end up), columns = y (robot's left on the left): the ceiling seen from below, robot at the bottom
        return cv2.resize(img[::-1, ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)

    for hi, H in enumerate(heights):
        cv2.imwrite(os.path.join(a.out, f"ceiling_H{H:.1f}.png"), picture(total[hi]))
    for c in cams:
        cv2.imwrite(os.path.join(a.out, f"ceiling_{c}.png"), picture(acc[c][best]))
    np.savez_compressed(os.path.join(a.out, "ceiling.npz"), heights=heights, **{c: acc[c] for c in cams})
    print("best H", scan[best]["H"])


if __name__ == "__main__":
    main()
