"""Top-down map of block positions (env frame, as seen from the robot: forward = up, robot's left = left):
the 250-demo board set, the real put-blocks-in-bowl left grasps (hand position at the close command,
analysis/real_grasp_poses.txt), a proposed sampling area and the reach limit (block centre <= max_shoulder_dist
from the shoulder). Host: /usr/bin/python3 real2sim/tools/plot_block_positions.py --area X0 X1 Y0 Y1
"""
import argparse, json, re
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SHOULDER, REACH_3D, BLOCK_Z = (0.006, 0.228, 1.346), 0.80, 0.745

p = argparse.ArgumentParser()
p.add_argument("--set", default="data_local/sim_demos/pick_cube_lime_250_board")
p.add_argument("--area", type=float, nargs=4, default=[0.36, 0.56, 0.06, 0.42])
p.add_argument("--out", default="data_local/outputs/real2sim/tasks/block_pick/block_positions.png")
a = p.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
sim = np.array([e["cube_init_xy_yaw"][:2] for e in json.load(open(f"{a.set}/index.json"))["episodes"]])
real = np.array([[float(v) for v in m.groups()] for m in
                 re.finditer(r"pos \[([\d.-]+), ([\d.-]+),", open("real2sim/tasks/block_pick/data/real_grasp_poses.txt").read())])
r_xy = np.sqrt(REACH_3D ** 2 - (SHOULDER[2] - BLOCK_Z) ** 2)

W, H, M = 760, 760, 70
X_LO, X_HI, Y_LO, Y_HI = 0.25, 0.65, -0.05, 0.65      # plotted range: x up, y to the left
def px(x, y):
    return M + (Y_HI - y) / (Y_HI - Y_LO) * (W - 2 * M), H - M - (x - X_LO) / (X_HI - X_LO) * (H - 2 * M)

img = Image.new("RGB", (W, H), SURFACE)
d = ImageDraw.Draw(img, "RGBA")
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 14); small = ImageFont.truetype("DejaVuSans.ttf", 12)
except OSError:
    font = small = ImageFont.load_default()
for v in np.arange(0.3, 0.65, 0.05):
    d.line([px(v, Y_LO), px(v, Y_HI)], fill=GRID, width=1); d.text((M - 42, px(v, Y_LO)[1] - 7), f"{v:.2f}", fill=MUTED, font=small)
for v in np.arange(0.0, 0.65, 0.1):
    d.line([px(X_LO, v), px(X_HI, v)], fill=GRID, width=1); d.text((px(X_LO, v)[0] - 12, H - M + 6), f"{v:.1f}", fill=MUTED, font=small)
d.text((W / 2 - 120, H - 30), "y (m, robot's left is left)", fill=MUTED, font=font)
d.text((8, M - 40), "x (m, forward is up)", fill=MUTED, font=font)
# accepted part of the proposed area, filled; then its outline
x0, x1, y0, y1 = a.area
gx, gy = np.meshgrid(np.linspace(x0, x1, 120), np.linspace(y0, y1, 120))
ok = np.hypot(gx - SHOULDER[0], gy - SHOULDER[1]) <= r_xy
for xx, yy in zip(gx[ok], gy[ok]):
    u, v = px(xx, yy); d.rectangle([u - 2, v - 2, u + 2, v + 2], fill=(27, 175, 122, 40))
d.rectangle([*px(x1, y1), *px(x0, y0)], outline=AQUA, width=2)   # far-left corner, near-right corner
# reach limit arc
ang = np.linspace(-np.pi / 2, np.pi / 2, 200)
arc = [px(SHOULDER[0] + r_xy * np.cos(t), SHOULDER[1] + r_xy * np.sin(t)) for t in ang]
arc = [q for q in arc if M <= q[0] <= W - M and M <= q[1] <= H - M]
for i in range(0, len(arc) - 1, 2):
    d.line([arc[i], arc[i + 1]], fill=MUTED, width=2)
for pts, col in ((real, ORANGE), (sim, BLUE)):
    for x, y in pts:
        u, v = px(x, y); d.ellipse([u - 5, v - 5, u + 5, v + 5], fill=col, outline=SURFACE, width=2)
# legend, one row above the plot
items = [(BLUE, f"250-demo set ({len(sim)})"), (ORANGE, f"real left grasps, hand ({len(real)})"),
         (AQUA, f"proposed area x {x0}-{x1}, y {y0}-{y1}"), (MUTED, "reach limit")]
lx = M
for col, text in items:
    d.ellipse([lx, 18, lx + 10, 28], fill=col); d.text((lx + 15, 15), text, fill=INK, font=small)
    lx += 22 + d.textlength(text, font=small)
img.save(a.out)
inside = (np.hypot(gx - SHOULDER[0], gy - SHOULDER[1]) <= r_xy).mean()
print(f"reach radius at block height {r_xy:.3f} m; {100 * inside:.0f}% of the proposed area is reachable; "
      f"area kept {(x1 - x0) * (y1 - y0) * inside * 1e4:.0f} cm2 vs 250-set box {0.1 * 0.1 * 1e4:.0f} cm2")
print(f"real grasps inside the proposed area: {((real[:, 0] >= x0) & (real[:, 0] <= x1) & (real[:, 1] >= y0) & (real[:, 1] <= y1)).sum()}/{len(real)}")
