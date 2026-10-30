"""Top-down plots of how far toward the robot's right the LEFT hand can hold the can over the tray
(probe_right_reach.py results; forward = up, robot's left = left of the image). Two figures:

  right_reach.png        one panel per joint3 setting; one line per approach tilt (any of the 8 hand directions)
  right_reach_block.png  block-style grasps (the pick-cube planner's tilt 12-31 deg, approach -70..-10 deg, hand
                         orientation kept while carrying): one line per approach direction (best of its tilts), with
                         the joint3-locked wrist-turning limit (best tilt) dashed for reference

Each line runs through the furthest-right point reached at each forward distance x (DROP height unless --height place).
The dashed square is the furthest-right 28 cm tray at x --tray_x whose inside still contains a reachable drop point (can
centre <= 9 cm from the tray centre). Prints the same numbers as tables.
Host: /usr/bin/python3 data_collection/can_tray/analysis/plot_right_reach.py
"""
import argparse, glob, json
from PIL import Image, ImageDraw, ImageFont

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1-4
CAN_R, TRAY_HALF, CAN_TRAVEL = 0.0288, 0.14, 0.09
HERE = "data_collection/can_tray/analysis"

p = argparse.ArgumentParser()
p.add_argument("--height", default="drop", choices=["drop", "place"])
p.add_argument("--tray_x", type=float, default=0.40)
a = p.parse_args()

X_LO, X_HI, Y_LO, Y_HI = 0.15, 0.68, -0.60, 0.35
S, M, TOP, GAP = 560, 64, 76, 40
PW, PH = round((Y_HI - Y_LO) * S), round((X_HI - X_LO) * S)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 12); bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
except OSError:
    font = bold = ImageFont.load_default()


def limits(run, key, height):
    """{x: furthest-right y with grasp + <height> reached (any direction in the run)} for results[key]; None = nothing."""
    r = run["results"][key]; out = {}
    for x in run["xs"]:
        ys = [y for xx, y, g, ok in zip(r["x"], r["y"], r["grasp_ok"], r[f"{height}_ok"]) if abs(xx - x) < 1e-3 and g and ok]
        out[x] = min(ys) if ys else None
    return out


def best_of(lims):
    """Pointwise furthest-right of several {x: y} limits."""
    return {x: min([l[x] for l in lims if l[x] is not None], default=None) for x in lims[0]}


def dashed(dr, pts, fill, width=2, on=8, off=6):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = max(1.0, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5); t = 0.0
        while t < L:
            t1 = min(t + on, L)
            dr.line([x0 + (x1 - x0) * t / L, y0 + (y1 - y0) * t / L, x0 + (x1 - x0) * t1 / L, y0 + (y1 - y0) * t1 / L], fill=fill, width=width)
            t += on + off


def panel(img, dr, ox, oy, title, series, run):
    """series: [(label, colour, {x: y}, is_dashed)]; draws axes, robot marks, lines, the furthest-right tray."""
    P = lambda x, y: (ox + (Y_HI - y) * S, oy + (X_HI - x) * S)
    dr.rectangle([ox, oy, ox + PW, oy + PH], outline=GRID)
    for k in range(-6, 4):
        y = k / 10
        dr.line([P(X_LO, y), P(X_HI, y)], fill=GRID); dr.text((P(X_LO, y)[0] - 12, oy + PH + 4), f"{y:+.1f}", fill=MUTED, font=font)
    for k in range(2, 7):
        x = k / 10
        dr.line([P(x, Y_LO), P(x, Y_HI)], fill=GRID); dr.text((ox - 28, P(x, Y_HI)[1] - 7), f"{x:.1f}", fill=MUTED, font=font)
    dashed(dr, [P(X_LO, 0), P(X_HI, 0)], MUTED, width=1, on=5, off=5)
    dr.text((P(0, 0)[0] + 4, oy + PH - 18), "midline", fill=MUTED, font=font)
    sx = P(0, run["shoulder_l"][1])[0]
    dr.polygon([(sx, oy + PH + 20), (sx - 6, oy + PH + 30), (sx + 6, oy + PH + 30)], fill=INK)
    dr.text((sx + 9, oy + PH + 18), "left shoulder", fill=MUTED, font=font)
    q = P(*run["args"]["can_xy"]); r = CAN_R * S
    dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], outline=INK, width=2)
    dr.text((q[0] - 28, q[1] - r - 16), "can start", fill=INK, font=font)
    best = None
    for label, col, lim, is_dashed in series:
        pts = [P(x, y) for x, y in sorted(lim.items()) if y is not None]
        if is_dashed:
            dashed(dr, pts, col)
        else:
            if len(pts) > 1:
                dr.line(pts, fill=col, width=2)
            for u in pts:
                dr.ellipse([u[0] - 4, u[1] - 4, u[0] + 4, u[1] + 4], fill=col, outline=SURFACE, width=2)
            y_at = lim.get(min(lim, key=lambda x: abs(x - a.tray_x)))
            if y_at is not None and (best is None or y_at < best[1]):
                best = (label, y_at)
    if best is not None:                                        # furthest-right tray: drop point at its left side
        label, yd = best; tc = yd - CAN_TRAVEL
        x0, y0 = P(a.tray_x + TRAY_HALF, tc + TRAY_HALF); x1, y1 = P(a.tray_x - TRAY_HALF, tc - TRAY_HALF)
        dashed(dr, [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], INK, width=1, on=6, off=6)
        d = P(a.tray_x, yd)
        dr.line([d[0] - 6, d[1] - 6, d[0] + 6, d[1] + 6], fill=INK, width=2); dr.line([d[0] - 6, d[1] + 6, d[0] + 6, d[1] - 6], fill=INK, width=2)
        dr.text((x0 + 4, y1 + 4), f"tray centre y {tc:+.2f}", fill=INK, font=font)
        dr.text((x0 + 4, y1 + 20), f"x = drop point ({label}, y {yd:+.3f})", fill=INK, font=font)
    dr.text((ox, oy - 20), title, fill=INK, font=bold)
    lx, ly = ox, oy + PH + 50
    for label, col, _, is_dashed in series:                     # legend
        if is_dashed:
            dashed(dr, [(lx, ly + 7), (lx + 22, ly + 7)], col)
        else:
            dr.line([lx, ly + 7, lx + 22, ly + 7], fill=col, width=2)
        dr.text((lx + 26, ly), label, fill=MUTED, font=font)
        lx += 34 + 7 * len(label)
        if lx > ox + PW - 120:
            lx, ly = ox, ly + 18


def table(title, series, xs):
    print(title)
    print("   x    " + "  ".join(f"{s[0]:>18}" for s in series))
    for x in xs:
        print(f"  {x:.2f} " + "  ".join(f"{s[2][x]:+18.3f}" if s[2][x] is not None else f"{'-':>18}" for s in series))


def figure(path, title, subtitle, panels):
    W, H = M + len(panels) * (PW + GAP), TOP + PH + 130
    img = Image.new("RGB", (W, H), SURFACE); dr = ImageDraw.Draw(img)
    dr.text((M, 14), title, fill=INK, font=bold); dr.text((M, 34), subtitle, fill=MUTED, font=font)
    for c, (ptitle, series, run) in enumerate(panels):
        panel(img, dr, M + c * (PW + GAP), TOP, ptitle, series, run)
    img.save(path); print("wrote", path)


# ---- figure 1: wrist may turn (8 directions), joint3 locked / free
runs = [json.load(open(f"{HERE}/right_reach_{c}.json")) for c in ("locked", "free")]
panels = []
for run in runs:
    series = [(f"tilt {t} deg", SERIES[i], limits(run, t, a.height), False) for i, t in enumerate(run["results"])]
    table(f"joint3 {run['joint3']}, wrist may turn: furthest-right y at {a.height} height", series, run["xs"])
    panels.append((f"joint3 {run['joint3']}, wrist may turn while carrying", series, run))
figure(f"{HERE}/right_reach.png", f"Left hand holding the can over the tray: furthest reach toward the robot's right ({a.height} height)",
       "x = forward (up), y = robot's left (left). Lines: furthest-right point reached per tilt (any of 8 hand directions). "
       "Dashed square: furthest-right 28 cm tray at x %.2f." % a.tray_x, panels)

# ---- figure 2: block-style grasps (joint3 locked, orientation kept)
block = sorted(glob.glob(f"{HERE}/right_reach_block_az*.json"), key=lambda f: -json.load(open(f))["args"]["grasp_az"])
if block:
    bruns = [json.load(open(f)) for f in block]
    series = []
    for i, run in enumerate(bruns):
        lim = best_of([limits(run, t, a.height) for t in run["results"]])
        series.append((f"approach {run['args']['grasp_az']:.0f} deg", SERIES[i], lim, False))
    ref = best_of([limits(runs[0], t, a.height) for t in runs[0]["results"]])
    series.append(("locked, wrist turns (best tilt)", MUTED, ref, True))
    table(f"block-style grasp (tilt 12/20/31, best), joint3 locked, orientation kept: furthest-right y at {a.height} height",
          series, bruns[0]["xs"])
    for run in bruns:                                            # per tilt, for the README
        table(f"  approach {run['args']['grasp_az']:.0f} deg per tilt",
              [(f"tilt {t}", None, limits(run, t, a.height), False) for t in run["results"]], run["xs"])
    figure(f"{HERE}/right_reach_block.png",
           f"Block-style grasp, joint3 locked: reach toward the robot's right ({a.height})",
           "Tilt 12-31 deg, approach -70..-10 deg (pick-cube planner); hand orientation kept.\n"
           "Line = best of tilts 12/20/31 per approach direction (-40 and -70 nearly overlap).", [("", series, bruns[0])])
