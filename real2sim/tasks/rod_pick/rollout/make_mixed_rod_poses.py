"""Sample a MIXED set of rod poses: each pose is, at random, in-distribution (uniform inside the demo box, yaw within
the demos' yaw range) or out-of-distribution (outside the box in x, y or both, as make_ood_rod_poses.py).

    python3 real2sim/tasks/rod_pick/rollout/make_mixed_rod_poses.py <demo rod_alignment.json> <out dir> [--n 50] [--p_id 0.5] [--seed 2026]

Writes <out dir>/rod_alignment.json in the format run_rollout_seeds.sh reads (keys "0".."n-1"), with the extra keys
dist ("id" | "ood") and ood_mode ("x" | "y" | "xy" | None), plus a top-view png. Summarize by dist afterwards.
"""
import argparse, json, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("demo_json"); p.add_argument("out_dir")
p.add_argument("--n", type=int, default=50); p.add_argument("--p_id", type=float, default=0.5)
p.add_argument("--seed", type=int, default=2026)
p.add_argument("--x_near", type=float, default=0.06); p.add_argument("--x_far", type=float, default=0.064)
p.add_argument("--y_margin", type=float, default=0.10); p.add_argument("--yaw_max", type=float, default=20.0)
p.add_argument("--z", type=float, default=0.77)
a = p.parse_args()
rng = np.random.default_rng(a.seed)
demo = json.load(open(a.demo_json))
xs = np.array([v["x"] for v in demo.values()]); ys = np.array([v["y"] for v in demo.values()])
yaws = np.array([v["yaw_deg"] for v in demo.values()])
box = dict(x=(float(xs.min()), float(xs.max())), y=(float(ys.min()), float(ys.max())), yaw=(float(yaws.min()), float(yaws.max())))
XO = [(box["x"][0] - a.x_near, box["x"][0]), (box["x"][1], box["x"][1] + a.x_far)]
YO = [(box["y"][0] - a.y_margin, box["y"][0]), (box["y"][1], box["y"][1] + a.y_margin)]
u = lambda lo, hi: float(rng.uniform(lo, hi))
out = {}
for i in range(a.n):
    if rng.random() < a.p_id:
        out[str(i)] = dict(x=round(u(*box["x"]), 4), y=round(u(*box["y"]), 4), z=a.z,
                           yaw_deg=round(u(*box["yaw"]), 2), dist="id", ood_mode=None)
    else:
        mode = int(rng.integers(3))
        x = u(*XO[rng.integers(2)]) if mode in (0, 2) else u(*box["x"])
        y = u(*YO[rng.integers(2)]) if mode in (1, 2) else u(*box["y"])
        out[str(i)] = dict(x=round(x, 4), y=round(y, 4), z=a.z, yaw_deg=round(u(-a.yaw_max, a.yaw_max), 2),
                           dist="ood", ood_mode=["x", "y", "xy"][mode])
os.makedirs(a.out_dir, exist_ok=True)
json.dump(out, open(os.path.join(a.out_dir, "rod_alignment.json"), "w"), indent=1)
n_id = sum(v["dist"] == "id" for v in out.values())
print("demo box", box, "->", a.n, "mixed poses:", n_id, "in-distribution,", a.n - n_id, "OOD, in", a.out_dir)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 7))
ax.add_patch(plt.Rectangle((0.03, -1.15), 1.31, 2.29, fc="0.9", ec="k"))
ax.add_patch(plt.Rectangle((box["x"][0], box["y"][0]), box["x"][1] - box["x"][0], box["y"][1] - box["y"][0], fill=False, ec="g", lw=2))
sets = [(v["x"], v["y"], v["yaw_deg"], "g") for v in demo.values()] + \
       [(v["x"], v["y"], v["yaw_deg"], "b" if v["dist"] == "id" else "r") for v in out.values()]
for x, y, yaw, c in sets:
    d = 0.475 * np.array([-np.sin(np.radians(yaw)), np.cos(np.radians(yaw))])
    ax.plot([x - d[0], x + d[0]], [y - d[1], y + d[1]], c, alpha=0.25, lw=1); ax.plot(x, y, c + "o", ms=3)
ax.plot([], [], "go", label=f"{len(demo)} real demo poses"); ax.plot([], [], "bo", label=f"{n_id} sampled in-distribution")
ax.plot([], [], "ro", label=f"{a.n - n_id} sampled OOD"); ax.plot([], [], "g-", lw=2, label="demo box")
ax.plot(0, 0, "ks", ms=8, label="robot base"); ax.set_xlim(-0.1, 1.0); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal"); ax.grid(alpha=.3)
ax.set_xlabel("x (m, forward)"); ax.set_ylabel("y (m, left)"); ax.legend(loc="upper right", fontsize=8); ax.set_title("Mixed rod placements, top view (grey = table)")
fig.savefig(os.path.join(a.out_dir, "rod_placements_topview.png"), dpi=120, bbox_inches="tight")
