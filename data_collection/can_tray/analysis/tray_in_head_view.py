"""Where must the tray be so that all of it (rim and base, with the placement jitter and yaw) is inside the head camera
image? Projects the tray outline through the sim head camera (data_collection/surroundings/head_camera.json) and prints,
per tray y, the smallest tray-centre x that keeps every point >= --margin px inside the 672 x 376 image.
Host: /usr/bin/python3 data_collection/can_tray/analysis/tray_in_head_view.py"""
import argparse, json, math
p = argparse.ArgumentParser()
p.add_argument("--margin", type=float, default=12.0)
p.add_argument("--jitter", type=float, default=0.015)
p.add_argument("--yaw", type=float, default=5.0)
a = p.parse_args()
cam = json.load(open("data_collection/surroundings/head_camera.json"))
R, t, K = cam["R_ros"], cam["pos_env"], cam["K"]
W, H, TABLE = 672, 376, 0.7256


def project(pt):
    d = [pt[i] - t[i] for i in range(3)]
    c = [sum(R[r][k] * d[r] for r in range(3)) for k in range(3)]        # R^T d (columns of R = camera axes)
    return K[0][0] * c[0] / c[2] + K[0][2], K[1][1] * c[1] / c[2] + K[1][2]


def outline(size, radius, z, n=48):
    h = size / 2 - radius; pts = []
    for cx, cy, a0 in ((h, h, 0), (-h, h, 90), (-h, -h, 180), (h, -h, 270)):
        for k in range(n // 4 + 1):
            ang = math.radians(a0 + 90 * k / (n // 4)); pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang), z))
    return pts


TRAY = outline(0.280, 0.045, TABLE + 0.05) + outline(0.245, 0.030, TABLE)


def inside(cx, cy):
    worst = 1e9
    for dx in (-a.jitter, a.jitter):
        for dy in (-a.jitter, a.jitter):
            for yaw in (-a.yaw, 0.0, a.yaw):
                c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                for x, y, z in TRAY:
                    u, v = project((cx + dx + c * x - s * y, cy + dy + s * x + c * y, z))
                    worst = min(worst, u, W - u, v, H - v)
    return worst


print(f"tray centre x needed for the whole tray (+-{a.jitter * 100:.1f} cm, +-{a.yaw:.0f} deg) >= {a.margin:.0f} px inside the head image")
for cy in (-0.12, -0.09, -0.06, -0.03, 0.0, 0.03):
    ok = [x / 100 for x in range(30, 80) if inside(x / 100, cy) >= a.margin]
    print(f"  tray y {cy:+.2f}: x {ok[0]:.2f} .. {ok[-1]:.2f}" if ok else f"  tray y {cy:+.2f}: never")
for cx, cy in ((0.44, -0.06), (0.50, -0.06), (0.52, -0.06)):
    print(f"  ({cx:.2f}, {cy:+.2f}): worst point {inside(cx, cy):+.0f} px from the image edge")
