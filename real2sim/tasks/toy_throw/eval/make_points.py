"""The toy-throw evaluation layouts (the block eval's 25 standard positions, for the throw): N panda spots + basket
positions drawn with the collection's own rules (collect_throw.py --collect defaults): basket = one of the 20 grid
targets + uniform +-3 cm jitter; panda uniform in x 0.30-0.46, y 0.26-0.58, <= 0.45 m from the left shoulder
(0.006, 0.228) and >= 0.26 m (0.14 basket half-width + 0.12 gap) left of the basket centre. Fixed seed.
    python3 real2sim/tasks/toy_throw/eval/make_points.py [--n 25 --seed 2026]
"""
import argparse, glob, json, math, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--grid", default="data_local/outputs/real2sim/tasks/toy_throw/grid")
ap.add_argument("--out", default="real2sim/tasks/toy_throw/eval/points_throw25.json")
a = ap.parse_args()
targets = sorted(json.load(open(p))["target"] for p in glob.glob(os.path.join(a.grid, "*", "plan_target_*.json")))
assert len(targets) == 20, len(targets)
rng = random.Random(a.seed)
pts = []
for k in range(a.n):
    gx, gy = rng.choice(targets)
    bx, by = gx + rng.uniform(-0.03, 0.03), gy + rng.uniform(-0.03, 0.03)
    while True:
        x, y = rng.uniform(0.30, 0.46), rng.uniform(0.26, 0.58)
        if math.hypot(x - 0.006, y - 0.228) <= 0.45 and y >= by + 0.14 + 0.12:
            break
    pts.append(dict(id=k, toy_xy=[round(x, 4), round(y, 4)], basket_xy=[round(bx, 4), round(by, 4)], grid_target=[gx, gy]))
json.dump(dict(seed=a.seed, rules="collect_throw.py --collect defaults", points=pts), open(a.out, "w"), indent=1)
print(f"{len(pts)} layouts -> {a.out}; baskets x {min(p['basket_xy'][0] for p in pts):.2f}-{max(p['basket_xy'][0] for p in pts):.2f}, "
      f"y {min(p['basket_xy'][1] for p in pts):.2f}-{max(p['basket_xy'][1] for p in pts):.2f}; "
      f"grid targets used {len({tuple(p['grid_target']) for p in pts})}")
