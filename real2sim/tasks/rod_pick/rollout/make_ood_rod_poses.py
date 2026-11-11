"""Sample out-of-distribution rod poses around a dataset's fitted demo poses.

    python3 real2sim/tasks/rod_pick/rollout/make_ood_rod_poses.py <demo rod_alignment.json> <out dir> [--n 50] [--seed 2026]

The demo box is the min/max of the demo poses' x and y. Each OOD pose lies outside that box in x (a band of
--x_near / --x_far metres beyond the near / far edge), in y (--y_margin beyond either side), or both (a third
each, in that order), with yaw uniform in +---yaw_max degrees and z on the table. Writes <out dir>/rod_alignment.json
in the format run_rollout_seeds.sh reads (keys "0".."n-1", extra key ood_mode) and a top-view png of both sets.
"""
import argparse, json, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("demo_json"); p.add_argument("out_dir")
p.add_argument("--n", type=int, default=50); p.add_argument("--seed", type=int, default=2026)
p.add_argument("--x_near", type=float, default=0.06); p.add_argument("--x_far", type=float, default=0.064)
p.add_argument("--y_margin", type=float, default=0.10); p.add_argument("--yaw_max", type=float, default=20.0)
p.add_argument("--z", type=float, default=0.77)
a = p.parse_args()
rng = np.random.default_rng(a.seed)
demo = json.load(open(a.demo_json))
xs = np.array([v["x"] for v in demo.values()]); ys = np.array([v["y"] for v in demo.values()])
box = dict(x=(float(xs.min()), float(xs.max())), y=(float(ys.min()), float(ys.max())))
XO = [(box["x"][0] - a.x_near, box["x"][0]), (box["x"][1], box["x"][1] + a.x_far)]
YO = [(box["y"][0] - a.y_margin, box["y"][0]), (box["y"][1], box["y"][1] + a.y_margin)]
u = lambda lo, hi: float(rng.uniform(lo, hi))
out = {}
for i in range(a.n):
    mode = i % 3
    x = u(*XO[rng.integers(2)]) if mode in (0, 2) else u(*box["x"])
    y = u(*YO[rng.integers(2)]) if mode in (1, 2) else u(*box["y"])
    out[str(i)] = dict(x=round(x, 4), y=round(y, 4), z=a.z, yaw_deg=round(u(-a.yaw_max, a.yaw_max), 2), ood_mode=["x", "y", "xy"][mode])
os.makedirs(a.out_dir, exist_ok=True)
json.dump(out, open(os.path.join(a.out_dir, "rod_alignment.json"), "w"), indent=1)
print("demo box", box, "->", a.n, "OOD poses in", a.out_dir)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 7))
ax.add_patch(plt.Rectangle((0.03, -1.15), 1.31, 2.29, fc="0.9", ec="k"))
ax.add_patch(plt.Rectangle((box["x"][0], box["y"][0]), box["x"][1] - box["x"][0], box["y"][1] - box["y"][0], fill=False, ec="g", lw=2))
for x, y, yaw, c in [(v["x"], v["y"], v["yaw_deg"], "g") for v in demo.values()] + [(v["x"], v["y"], v["yaw_deg"], "r") for v in out.values()]:
    d = 0.475 * np.array([-np.sin(np.radians(yaw)), np.cos(np.radians(yaw))])
    ax.plot([x - d[0], x + d[0]], [y - d[1], y + d[1]], c, alpha=0.25, lw=1); ax.plot(x, y, c + "o", ms=3)
ax.plot([], [], "go", label=f"{len(demo)} real demo poses (ID eval)"); ax.plot([], [], "ro", label=f"{a.n} OOD poses"); ax.plot([], [], "g-", lw=2, label="demo box")
ax.plot(0, 0, "ks", ms=8, label="robot base"); ax.set_xlim(-0.1, 1.0); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_xlabel("x (m, forward)"); ax.set_ylabel("y (m, left)"); ax.legend(loc="upper right", fontsize=8); ax.set_title("Rod placements, top view (grey = table)")
fig.savefig(os.path.join(a.out_dir, "rod_placements_topview.png"), dpi=120, bbox_inches="tight")
