"""Plan one underhand swing per basket-grid point (right arm parked side_near), for the varied data collection.

Each grid point starts from the nearest already-solved plan (so neighbouring baskets get similar swings), runs
throw_opt.py with the replay set's rules, and writes data_local/outputs/real2sim/tasks/toy_throw/grid/<name>/plan_*.json.
Run in the container: /isaac-sim/python.sh real2sim/tasks/toy_throw/varied/plan_grid.py [--parallel 4 --workers 12]
"""
import argparse, glob, json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "data_local", "outputs", "real2sim", "tasks", "toy_throw")
PARK = [-1.385, -1.112, 2.714, -1.317, -2.513, 1.073, 0.263]          # collect_throw.py RIGHT_PARK["side_near"]
ap = argparse.ArgumentParser()
ap.add_argument("--xs", type=float, nargs="+", default=[0.50, 0.58, 0.66, 0.74])
ap.add_argument("--ys", type=float, nargs="+", default=[-0.30, -0.22, -0.14, -0.06, 0.02])
ap.add_argument("--parallel", type=int, default=4)
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--min_speed", type=float, default=1.45)
ap.add_argument("--aim_json", default=None,
                help="re-aim: grid_check_report.py --offsets_json (per basket, the sim's mean rim-plane crossing minus\n"
                     "the basket centre, m); each swing then aims at basket - offset and its plan stores 'basket'")
ap.add_argument("--aim_open", default="0", help="--aim_json: which gripper offset's measurement to use")
ap.add_argument("--aim_gain", type=float, default=1.0, help="--aim_json: fraction of the offset to correct")
ap.add_argument("--out_name", default="grid", help="output folder under .../toy_throw/")
ap.add_argument("--init_grid", default=None, help="init each point from this grid folder's plan for the same basket")
a = ap.parse_args()
AIM = json.load(open(a.aim_json)) if a.aim_json else None


def solved():
    out = []
    for p in glob.glob(os.path.join(OUT, "varied_V*", "plan_target_*.json")) + glob.glob(os.path.join(OUT, "grid", "*", "plan_target_*.json")):
        t = json.load(open(p)).get("target")
        if t:
            out.append((t, p))
    return out


def run(xy):
    x, y = xy
    name = f"b_{x:.2f}_{y:+.2f}"
    dst = os.path.join(OUT, a.out_name, name)
    if glob.glob(os.path.join(dst, "plan_target_*.json")):
        return name, "exists"
    init = min(solved(), key=lambda s: (s[0][0] - x) ** 2 + (s[0][1] - y) ** 2)[1]
    if a.init_grid:
        init = (glob.glob(os.path.join(OUT, a.init_grid, name, "plan_target_*.json")) or [init])[0]
    ax_, ay_ = x, y
    if AIM is not None:
        dx, dy = AIM[f"{x:.2f}_{y:+.2f}"][a.aim_open]
        ax_, ay_ = round(x - a.aim_gain * dx, 3), round(y - a.aim_gain * dy, 3)
    cmd = ["nice", "-n", "10", "/isaac-sim/python.sh", os.path.join(HERE, "..", "throw_opt.py"), "--natural", "--plane",
           "--branch", "1.8", "--swing", "quad", "--w", "0.04", "--line", "1.5", "--min_speed", str(a.min_speed),
           "--low_high", "0.12", "--min_elev", "20", "--toy_clear", "0.20", "--toy_bottom", "0.08", "--toy_centre", "0.10",
           "--target", str(ax_), str(ay_), "--target_tol", "0.11", "--right_park", *map(str, PARK), "--init", init,
           "--starts", "32", "--workers", str(a.workers), "--out", dst]
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(dst, "opt.log"), "w") as f:
        f.write(f"init {init}\n"); f.flush()
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    got = glob.glob(os.path.join(dst, "plan_target_*.json"))
    ok = bool(got)
    for g in got:                                      # the basket this swing is for (the aim point is its 'target')
        p = json.load(open(g))
        p["basket"] = [x, y]
        p["aim_offset"] = [round(x - ax_, 4), round(y - ay_, 4)]
        json.dump(p, open(g, "w"), indent=1)
    print(f"[GRID] {name}: {'feasible' if ok else 'INFEASIBLE'} ({time.time() - t0:.0f} s, init {os.path.relpath(init, OUT)})", flush=True)
    return name, ok


pts = [(x, y) for y in a.ys for x in a.xs]
# solve from the solved plans outward: points nearest to an existing plan first
pts.sort(key=lambda p: min((s[0][0] - p[0]) ** 2 + (s[0][1] - p[1]) ** 2 for s in solved()))
with ThreadPoolExecutor(a.parallel) as ex:
    res = list(ex.map(run, pts))
print(f"[GRID] done: {sum(1 for _, ok in res if ok is True or ok == 'exists')} of {len(res)} feasible", flush=True)
