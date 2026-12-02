"""Summarise collect_throw.py --grid_check: per grid plan and gripper offset, how many throws landed in the basket and
where the flying panda came down through the rim plane (or, for old checks without 'rim', down to its resting height
+ 1 cm) relative to the basket centre (cm, +x = long, -y = to the robot's right).

python grid_check_report.py data_local/outputs/real2sim/tasks/toy_throw/grid_check/grid_check.json [--png out.png]
"""
import argparse, collections, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("check")
ap.add_argument("--png", default=None)
ap.add_argument("--offsets_json", default=None, help="write the per-plan mean offset (m) at each gripper offset")
ap.add_argument("--fit_json", default=None,
                help="write a smooth offset per basket (least squares, offset = a + b x + c y, from every throw at each\n"
                     "gripper offset) in the --offsets_json format, for plan_grid.py --aim_json")
a = ap.parse_args()

rows = json.load(open(a.check))
KEY = "rim" if all("rim" in r for r in rows) else "cross"
for r in rows:
    r["cross"] = r[KEY]
print(f"landing point = {'the rim plane' if KEY == 'rim' else 'resting height + 1 cm'}")
opens = sorted({r["open"] for r in rows})
by = collections.defaultdict(list)
for r in rows:
    by[(tuple(r["target"]), r["open"])].append(r)

print(f"{len(rows)} throws, gripper offsets {opens} ticks")
for o in opens:
    rr = [r for r in rows if r["open"] == o]
    c = np.array([[r["cross"][0] - r["target"][0], r["cross"][1] - r["target"][1]] for r in rr if r["cross"][0] == r["cross"][0]])
    print(f"open {o:+d}: in + safe {sum(r['ok'] for r in rr)}/{len(rr)}, safe {sum(r['safe'] for r in rr)}, "
          f"cross offset mean ({100 * c[:, 0].mean():+.1f}, {100 * c[:, 1].mean():+.1f}) cm, "
          f"sd ({100 * c[:, 0].std():.1f}, {100 * c[:, 1].std():.1f}), release "
          f"{np.mean([r['release_v'] for r in rr]):.2f} m/s")
    bad = [r for r in rr if not r["ok"]]
    for r in bad:
        print(f"   miss {r['target']} toy {r['toy_xy']} cross ({r['cross'][0]:.3f}, {r['cross'][1]:.3f}) "
              f"rest ({r['rest'][0]:.3f}, {r['rest'][1]:.3f}, {r['rest'][2]:.3f}) why {r['why']}")

print("\nper plan: in/n and mean cross offset (cm) per gripper offset")
targets = sorted({k[0] for k in by})
off = {}
for t in targets:
    s = f"({t[0]:.2f},{t[1]:+.2f})"
    for o in opens:
        rr = by.get((t, o), [])
        c = np.array([[r["cross"][0] - t[0], r["cross"][1] - t[1]] for r in rr if r["cross"][0] == r["cross"][0]])
        m = c.mean(0) if len(c) else np.array([np.nan, np.nan])
        off.setdefault(f"{t[0]:.2f}_{t[1]:+.2f}", {})[str(o)] = [float(m[0]), float(m[1])]
        s += f" | {o:+d}: {sum(r['ok'] for r in rr)}/{len(rr)} ({100 * m[0]:+5.1f},{100 * m[1]:+5.1f})"
    print(s)
if a.offsets_json:
    json.dump(off, open(a.offsets_json, "w"), indent=1)
if a.fit_json:
    fit = {}
    for o in opens:
        rr = [r for r in rows if r["open"] == o and r["cross"][0] == r["cross"][0]]
        A = np.array([[1.0, r["target"][0], r["target"][1]] for r in rr])
        D = np.array([[r["cross"][0] - r["target"][0], r["cross"][1] - r["target"][1]] for r in rr])
        coef, *_ = np.linalg.lstsq(A, D, rcond=None)
        res = D - A @ coef
        print(f"fit open {o:+d}: dx = {100 * coef[0, 0]:+.1f} {100 * coef[1, 0]:+.1f} x {100 * coef[2, 0]:+.1f} y cm, "
              f"dy = {100 * coef[0, 1]:+.1f} {100 * coef[1, 1]:+.1f} x {100 * coef[2, 1]:+.1f} y cm (x, y in m); "
              f"residual sd ({100 * res[:, 0].std():.1f}, {100 * res[:, 1].std():.1f}) cm")
        for t in targets:
            f_ = np.array([1.0, t[0], t[1]]) @ coef
            fit.setdefault(f"{t[0]:.2f}_{t[1]:+.2f}", {})[str(o)] = [round(float(f_[0]), 4), round(float(f_[1]), 4)]
    json.dump(fit, open(a.fit_json, "w"), indent=1)
    print("wrote", a.fit_json)

if a.png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(1, len(opens), figsize=(max(6.6, 4.2 * len(opens)), 4.8), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, o in zip(axs, opens):
        rr = [r for r in rows if r["open"] == o and r["cross"][0] == r["cross"][0]]
        for half, ls, lab in ((14.0, "-", "rim (28 cm)"), (12.25, "--", "floor (24.5 cm)")):
            ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fill=False, ls=ls, lw=1.2, ec="#96661f", label=lab))
        # plot as the head camera sees it: +x (long) up, robot's left (+y) on the left
        dx = np.array([100 * (r["cross"][0] - r["target"][0]) for r in rr])
        dy = np.array([100 * (r["cross"][1] - r["target"][1]) for r in rr])
        ok = np.array([r["ok"] for r in rr])
        ax.scatter(-dy[ok], dx[ok], s=16, c="#26704a", label="in")
        ax.scatter(-dy[~ok], dx[~ok], s=26, c="#c0392b", marker="x", label="out")
        ax.scatter([-dy.mean()], [dx.mean()], s=90, c="k", marker="+", label="mean")
        ax.axhline(0, c="#bbb", lw=0.6); ax.axvline(0, c="#bbb", lw=0.6)
        ax.set_title(f"gripper {1000 * o / 15:+.0f} ms: {int(ok.sum())}/{len(ok)} in")
        ax.set_aspect("equal"); ax.set_xlim(-25, 25); ax.set_ylim(-20, 30)
        ax.set_xlabel("cm to the robot's right  →")
    axs[0].set_ylabel("cm long (away from the robot)")
    axs[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle(("Where the panda comes down through the rim plane" if KEY == "rim" else
                  "Where the panda comes down to the basket floor") + ",\nrelative to the basket centre (all 20 grid swings)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(a.png, dpi=130)
    print("wrote", a.png)
