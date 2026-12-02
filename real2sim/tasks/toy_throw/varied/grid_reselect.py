"""Basket-grid plans: where the optimizer's best start sits at the joint-margin floor (0.05 rad), take the best feasible
start with >= --min_margin rad instead (throw_opt.py --from_all), as for the replay setup 1 (varied/README.md).
Run in the container: /isaac-sim/python.sh real2sim/tasks/toy_throw/varied/grid_reselect.py
"""
import argparse, glob, json, os, shutil, subprocess

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "data_local", "outputs", "real2sim", "tasks", "toy_throw")
PARK = [-1.385, -1.112, 2.714, -1.317, -2.513, 1.073, 0.263]
ap = argparse.ArgumentParser()
ap.add_argument("--min_margin", type=float, default=0.20)
ap.add_argument("--min_speed", type=float, default=1.45)
ap.add_argument("--grid", default="grid", help="grid folder under .../toy_throw/")
a = ap.parse_args()
GRID = os.path.join(OUT, a.grid)
for d in sorted(glob.glob(os.path.join(GRID, "b_*"))):
    plans = glob.glob(os.path.join(d, "plan_target_*.json"))
    if not plans or not os.path.exists(os.path.join(d, "all_results.json")):
        print(f"{os.path.basename(d)}: no plan"); continue
    pl = json.load(open(plans[0]))
    jm = pl["margins"]["pos"] + 0.05
    if jm >= a.min_margin:
        print(f"{os.path.basename(d)}: keep (joint margin {jm:.2f})"); continue
    R = [r for r in json.load(open(os.path.join(d, "all_results.json"))) if r["feasible"] and r["g"]["pos"] + 0.05 >= a.min_margin]
    if not R:
        print(f"{os.path.basename(d)}: no feasible start with joint margin >= {a.min_margin} (best plan {jm:.2f}) -> unused"); continue
    b = min(R, key=lambda r: r["obj"])
    x, y = pl["target"]
    cmd = ["/isaac-sim/python.sh", os.path.join(HERE, "..", "throw_opt.py"), "--natural", "--plane", "--branch", "1.8",
           "--swing", "quad", "--w", "0.04", "--line", "1.5", "--min_speed", str(a.min_speed), "--low_high", "0.12",
           "--min_elev", "20", "--toy_clear", "0.20", "--toy_bottom", "0.08", "--toy_centre", "0.10", "--target", str(x),
           str(y), "--target_tol", "0.11", "--right_park", *map(str, PARK), "--from_all", os.path.join(d, "all_results.json"),
           "--seed", str(b["seed"]), "--out", d]
    subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    shutil.move(plans[0], plans[0].replace(".json", ".lowmargin.json.bak"))
    shutil.move(os.path.join(d, f"plan_seed{b['seed']}.json"), plans[0])
    new = json.load(open(plans[0]))
    if "basket" in pl:                       # re-aimed grid (plan_grid.py --aim_json): keep the basket it is for
        new["basket"], new["aim_offset"] = pl["basket"], pl.get("aim_offset")
        json.dump(new, open(plans[0], "w"), indent=1)
    print(f"{os.path.basename(d)}: start {b['seed']} instead (joint margin {jm:.2f} -> {new['margins']['pos'] + 0.05:.2f}, "
          f"objective {b['obj']:.4f}, torque {100 * new['peak_torque_frac']:.0f} %)")
