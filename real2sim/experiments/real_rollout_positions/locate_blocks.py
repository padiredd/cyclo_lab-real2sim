"""Block start positions of the real block-pick rollouts, from the front phone videos (2026-11-18).

The phone stands above the far board looking at the robot. Its pose and focal length are solved from points with known
positions in the env frame: the real table top's two robot-side corners (x 0.131, y -0.741 / +0.821, z 0.743; replay_test/look
README "Table geometry"), both grippers' fingertip midpoints at the home pose (the left TCP from the sim at tick 0, the
right one mirrored), and the table's two side edges as lines. The lime block is found in each trial's first frame (HSV)
and its centroid ray is cut with the plane of the block's mid-height (table + 2 cm).

Usage (host, replay-tools venv): python locate_blocks.py <extracted dir> <out json>
"""
import json, os, subprocess, sys
import cv2
import numpy as np
from scipy.optimize import least_squares

TOP = 0.743
# full-res pixels in pick_block_DP_Visual/1.mp4, first frame (3840 x 2160)
PTS2D = np.array([[575, 1728], [3430, 1677], [2449, 1697], [1357, 1697]], float)
PTS3D = np.array([[0.131, -0.741, TOP], [0.131, 0.821, TOP], [0.5288, 0.2169, 0.9484], [0.5288, -0.2169, 0.9484]])
EDGES = [((0.131, -0.741), (575, 1728), (100, 2090)), ((0.131, 0.821), (3430, 1677), (3600, 1830))]   # side edges
W, H = 3840, 2160
SESSION_SHIFT = {"pick_block_DP_both": (-51.6, 20.0)}     # phone moved between sessions (phase correlation, px)


def rot(r):
    return cv2.Rodrigues(np.asarray(r, float))[0]


def project(p, x):
    r, t, f = x[:3], x[3:6], x[6]
    pc = (np.atleast_2d(p) - t) @ rot(r)          # world -> camera: R^T (p - t); camera z forward
    return np.stack([f * pc[:, 0] / pc[:, 2] + W / 2, f * pc[:, 1] / pc[:, 2] + H / 2], -1), pc[:, 2]


def line_dist(q, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    v = q - a
    return v[:, 0] * d[1] - v[:, 1] * d[0]


def residuals(x):
    uv, _ = project(PTS3D, x)
    res = list((uv - PTS2D).ravel())
    for (x0, y), a, b in EDGES:
        pts = np.array([[x0 + s, y, TOP] for s in (0.1, 0.2, 0.3)])
        q, _ = project(pts, x)
        res += list(line_dist(q, a, b))
    return np.array(res)


def solve():
    # camera above the board (x ~1.0), looking back at the robot (-x) and down
    look = np.array([-1.0, 0.0, -0.45]); look /= np.linalg.norm(look)
    z = look; xax = np.cross(z, [0, 0, 1.0]); xax /= np.linalg.norm(xax); yax = np.cross(z, xax)
    R0 = np.stack([xax, yax, z], 1)               # columns = camera axes in world (x right, y down, z forward)
    x0 = np.r_[cv2.Rodrigues(R0)[0].ravel(), [1.05, 0.04, 1.25], 2800.0]
    sol = least_squares(residuals, x0, x_scale=np.r_[[0.1] * 3, [0.1] * 3, 500])
    return sol.x, np.abs(sol.fun)


def first_frame(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0", "-i", path, "-frames:v", "1", "-f", "image2pipe",
                          "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)


def block_pixel(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 48) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 70)).astype(np.uint8)
    m[:1600] = 0                                   # the table is below row ~1670
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cent[k], int(stats[k, cv2.CC_STAT_AREA])


def to_table(uv, x, z=TOP + 0.02):
    r, t, f = x[:3], x[3:6], x[6]
    d = rot(r) @ np.array([(uv[0] - W / 2) / f, (uv[1] - H / 2) / f, 1.0])
    s = (z - t[2]) / d[2]
    return t + s * d


def main():
    root, out = sys.argv[1], sys.argv[2]
    x, res = solve()
    print("camera at", np.round(x[3:6], 3), "focal", round(x[6], 1), "| max residual (px)", round(float(res.max()), 1),
          "| point residuals", np.round(res[:8].reshape(4, 2), 1).tolist())
    result = {"camera": {"rvec": x[:3].tolist(), "t": x[3:6].tolist(), "f": x[6]}, "trials": {}}
    for sess in sorted(os.listdir(root)):
        d = os.path.join(root, sess)
        if not os.path.isdir(d):
            continue
        sx, sy = SESSION_SHIFT.get(sess, (0.0, 0.0))
        for f in sorted(os.listdir(d), key=lambda s: int("".join(c for c in s if c.isdigit()) or 0)):
            if not f.endswith(".mp4"):
                continue
            uv, area = block_pixel(first_frame(os.path.join(d, f)))
            if uv is None:
                print(sess, f, "no block found"); continue
            p = to_table((uv[0] - sx, uv[1] - sy), x)
            outcome = "fail" if "_f" in f else ("success" if "_s" in f else ("success" if sess != "pick_block_DP_Physical" else "fail"))
            result["trials"].setdefault(sess, []).append({"video": f, "pixel": [round(float(uv[0]), 1), round(float(uv[1]), 1)],
                                                          "area_px": area, "x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
                                                          "real": outcome})
            print(f"{sess:24s} {f:10s} block px ({uv[0]:6.0f},{uv[1]:6.0f}) area {area:6d} -> x {p[0]:.3f} y {p[1]:+.3f}  {outcome}")
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
