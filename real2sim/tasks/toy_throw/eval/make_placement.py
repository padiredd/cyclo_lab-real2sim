"""Placement images of the toy-throw eval layouts, for setting the panda and the basket on the real table.

Input: collect_throw.py --real_sim --ikea --eval_placement --out_dir DIR  (head_<id>.png + placement_meta.json: the head
camera's start image of every layout in eval/points_throw25.json, both arms at home, and the camera).
Output: OUT/layout_<id>.png = the head-camera view with the panda and the basket rim marked (top) + a top view of the
table with the distances from the table's near and left edges in cm (bottom); OUT/layouts.json (the numbers).
    /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python real2sim/tasks/toy_throw/eval/make_placement.py
"""
import argparse, json, math, os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data_local/outputs/real2sim/tasks/toy_throw/eval/placement25")
ap.add_argument("--out", default="data_local/outputs/real2sim/tasks/toy_throw/eval/placement25/images")
ap.add_argument("--look", default="real2sim/assets/real_look/look.json")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
meta = json.load(open(os.path.join(a.src, "placement_meta.json")))
table = json.load(open(a.look))["table"]
(X0, X1), (Y0, Y1), BOARD_X = table["x"], table["y"], table["board"]["foot_x"]
HALF = meta["basket"]["top"] / 2            # the sim basket's outer half-width at the rim
RIM_Z = meta["basket"]["height"]
F = lambda n, bold=False: ImageFont.truetype(
    f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", n)
INK, PANDA, BASKET, DIM = (25, 28, 32), (20, 110, 200), (190, 110, 10), (90, 96, 104)


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def project(hc, pts):
    """Env-frame points -> head image pixels (pinhole; ROS camera frame: x right, y down, z forward)."""
    K, t, R = np.array(hc["K"]), np.array(hc["pos_env"]), quat_mat(hc["quat_w_ros"])
    uv = (K @ ((np.asarray(pts, float) - t) @ R).T).T
    return uv[:, :2] / uv[:, 2:3]


def label(d, xy, txt, col, font, anchor="la"):
    box = d.textbbox(xy, txt, font=font, anchor=anchor)
    d.rectangle([box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4], fill=(255, 255, 255), outline=col, width=2)
    d.text(xy, txt, fill=col, font=font, anchor=anchor)


def head_view(L, up=2):
    hc, T = L["head_cam"], L["table_top_z"]
    im = Image.open(os.path.join(a.src, f"head_{L['id']:02d}.png")).convert("RGB")
    im = im.resize((im.width * up, im.height * up), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    (tx, ty), (bx, by) = L["toy_xy"], L["basket_xy"]
    c = project(hc, [(tx, ty, T + 0.054)])[0] * up
    r = abs(project(hc, [(tx, ty + 0.07, T + 0.054)])[0][0] * up - c[0])
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=PANDA, width=4)
    label(d, (min(c[0] + r + 14, im.width - 330), c[1] - 46), "panda, face to the robot", PANDA, F(22, True))
    bc = project(hc, [(bx, by, T + RIM_Z)])[0] * up
    label(d, (bc[0], bc[1]), "basket", BASKET, F(22, True), anchor="mm")
    d.rectangle([0, 0, im.width, 40], fill=(0, 0, 0))
    d.text((12, 8), f"Layout {L['id']:02d}   head camera at the start, both arms at home (sim with the real look)",
           fill=(255, 255, 255), font=F(22, True))
    return im


def top_view(L, W):
    S, mx, my = 780, 62, 96                       # px per m; x (forward) is up, y (left) is left, as the robot sees it
    px = lambda x, y: (mx + (Y1 - y) * S, my + (X1 - x) * S)
    H = int(my + (X1 - X0) * S + 196)
    im = Image.new("RGB", (W, H), (250, 250, 248))
    d = ImageDraw.Draw(im)
    (tx, ty), (bx, by) = L["toy_xy"], L["basket_xy"]
    d.rectangle([px(X1, Y1), px(X0, Y0)], fill=(228, 230, 233), outline=(110, 114, 120), width=2)
    d.line([px(BOARD_X, table["board"]["y"][1]), px(BOARD_X, table["board"]["y"][0])], fill=(70, 74, 80), width=7)
    d.text((px(X1, Y1)[0] + 8, px(BOARD_X, 0)[1] + 10), "foam board (far side)", fill=DIM, font=F(18))
    ex, ey = px(X0, 0.0)
    d.text((ex, ey + 34), "ROBOT (centre line)", fill=INK, font=F(20, True), anchor="ma")
    d.line([ex, ey, ex, ey + 30], fill=INK, width=3)
    d.text((px(X0, Y1)[0], ey + 10), "table near edge (robot side)", fill=DIM, font=F(18))
    d.text((px(X0, Y0)[0], ey + 10), "robot's right", fill=DIM, font=F(18), anchor="ra")
    d.text((px(X0, Y1)[0], ey + 34), "robot's left", fill=DIM, font=F(18))
    out = {}
    for name, col, (x, y), row in (("basket", BASKET, (bx, by), 0), ("panda", PANDA, (tx, ty), 1)):
        cx, cy = px(x, y)
        near, left = 100 * (x - X0), 100 * (Y1 - y)
        out[name] = dict(from_near_edge_cm=round(near, 1), from_left_edge_cm=round(left, 1))
        if name == "basket":
            d.rectangle([px(x + HALF, y + HALF), px(x - HALF, y - HALF)], outline=col, width=4)
            d.line([cx - 9, cy, cx + 9, cy], fill=col, width=3)
            d.line([cx, cy - 9, cx, cy + 9], fill=col, width=3)
        else:
            d.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=col, outline=(255, 255, 255), width=3)
        d.line([cx, cy, cx, px(X0, y)[1]], fill=col, width=2)                 # to the near edge
        d.line([px(x, Y1)[0], cy, cx, cy], fill=col, width=2)                 # to the left edge
        if name == "basket":                         # numbers on the lines, clear of the other object's lines
            label(d, (cx + 10, (cy + px(X0, y)[1]) / 2 + 40), f"{near:.1f} cm", col, F(20, True))
            label(d, (cx - 10 - HALF * S, cy - 34), f"{left:.1f} cm", col, F(20, True), anchor="ra")
        else:
            label(d, (cx + 10, (cy + px(X0, y)[1]) / 2), f"{near:.1f} cm", col, F(20, True))
            label(d, ((px(x, Y1)[0] + cx) / 2, cy - 34), f"{left:.1f} cm", col, F(20, True), anchor="ma")
    gap = 100 * math.hypot(tx - bx, ty - by)
    out["centre_to_centre_cm"] = round(gap, 1)
    d.text((mx, 14), f"Layout {L['id']:02d}   top view from the robot's side. Distances to each object's CENTRE, in cm.",
           fill=INK, font=F(22, True))
    d.text((mx, 48), f"Table {100 * (Y1 - Y0):.0f} x {100 * (X1 - X0):.0f} cm (near edge to board). Basket drawn at the sim "
           f"size ({200 * HALF:.0f} cm square at the rim), sides parallel to the table edges.", fill=DIM, font=F(18))
    y0 = H - 104
    d.text((mx, y0), f"PANDA   {out['panda']['from_near_edge_cm']:.1f} cm from the near edge, "
           f"{out['panda']['from_left_edge_cm']:.1f} cm from the left edge, face to the robot   "
           f"(x {tx:.3f}, y {ty:+.3f} m)", fill=PANDA, font=F(19, True))
    d.text((mx, y0 + 30), f"BASKET  {out['basket']['from_near_edge_cm']:.1f} cm from the near edge, "
           f"{out['basket']['from_left_edge_cm']:.1f} cm from the left edge   (x {bx:.3f}, y {by:+.3f} m)",
           fill=BASKET, font=F(19, True))
    d.text((mx, y0 + 60), f"Panda centre to basket centre: {gap:.1f} cm.   (x, y) = robot base frame, x forward, y to "
           "the robot's left.", fill=INK, font=F(19))
    return im, out


rows = []
for L in sorted(meta["layouts"], key=lambda q: q["id"]):
    hv = head_view(L)
    tv, nums = top_view(L, hv.width)
    im = Image.new("RGB", (hv.width, hv.height + tv.height), (255, 255, 255))
    im.paste(hv, (0, 0))
    im.paste(tv, (0, hv.height))
    im.save(os.path.join(a.out, f"layout_{L['id']:02d}.png"), optimize=True)
    rows.append(dict(id=L["id"], toy_xy=L["toy_xy"], basket_xy=L["basket_xy"], **nums))
json.dump(dict(table=dict(x=[X0, X1], y=[Y0, Y1], top_z=table["top_z"], board_x=BOARD_X), frame="robot base: x forward, "
               "y left, m", basket_top_m=2 * HALF, layouts=rows), open(os.path.join(a.out, "layouts.json"), "w"), indent=1)
print(f"{len(rows)} placement images -> {a.out}")
