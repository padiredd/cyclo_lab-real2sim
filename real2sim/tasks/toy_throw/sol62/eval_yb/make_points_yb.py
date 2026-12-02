"""25 fixed eval layouts for the yellow-block -> blue-bowl policies, drawn like the collection (collect_throw_yb.py
--collect with the 715-demo settings) but from their own seed:
  - bowl: the 20 basket-grid targets (x 0.50-0.74, y -0.30..+0.02) once each, then 5 more drawn at random, each
    +- 4 cm (--basket_jitter 0.04); yaw uniform 0-360 deg;
  - block: x 0.30-0.46, y 0.26-0.58, within 0.45 m of the left shoulder (0.006, 0.228), at least 0.14 + 0.12 m left
    of the bowl's centre (--basket_gap 0.12); yaw uniform +- 30 deg.
Positions in the env frame (m). Output keys follow points_throw25.json (toy_xy = the block, basket_xy = the bowl).

    python3 make_points_yb.py <out.json> [--seed 2027]
"""
import argparse
import json
import math
import random

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=2027)
a = ap.parse_args()
rng = random.Random(a.seed)
GRID = [(x, y) for x in (0.50, 0.58, 0.66, 0.74) for y in (0.02, -0.06, -0.14, -0.22, -0.30)]
targets = GRID + [rng.choice(GRID) for _ in range(5)]
SHOULDER, JIT, GAP = (0.006, 0.228), 0.04, 0.12
pts = []
for i, (gx, gy) in enumerate(targets):
    bx, by = gx + rng.uniform(-JIT, JIT), gy + rng.uniform(-JIT, JIT)
    for _ in range(10000):
        x, y = rng.uniform(0.30, 0.46), rng.uniform(0.26, 0.58)
        if math.hypot(x - SHOULDER[0], y - SHOULDER[1]) <= 0.45 and y >= by + 0.14 + GAP:
            break
    else:
        raise SystemExit(f"layout {i}: no block spot")
    pts.append(dict(id=i, toy_xy=[round(x, 4), round(y, 4)], basket_xy=[round(bx, 4), round(by, 4)],
                    block_yaw_deg=round(rng.uniform(-30, 30), 2), bowl_yaw_deg=round(rng.uniform(0, 360), 2),
                    grid_target=[gx, gy]))
json.dump(dict(note="yellow block -> blue bowl eval layouts (make_points_yb.py); toy_xy = block, basket_xy = bowl centre, "
                    "env frame (m); yaws in deg", seed=a.seed, points=pts), open(a.out, "w"), indent=1)
print(f"{len(pts)} layouts -> {a.out}")
for p in pts[:3]:
    print(p)
