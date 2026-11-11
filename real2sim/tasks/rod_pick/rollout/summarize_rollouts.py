"""Tabulate the seed rollouts in rollouts/<checkpoint>/seed_NN/rollout_summary.json.

Writes rollouts/summary.csv (one row per seed) and prints per-checkpoint success rates. Plain python (no numpy).

Usage: python real2sim/tasks/rod_pick/rollout/summarize_rollouts.py [rollouts dir]
"""
import csv
import glob
import json
import os
import sys

FIELDS = ["run", "checkpoint", "seed", "real_episode", "rod_x", "rod_y", "rod_yaw_deg", "picked", "handed_over",
          "rod_max_lift_cm", "longest_lift_s", "lifted_at_end", "left_holds_at_end", "right_holds_at_end"]


def main(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "seed_*", "rollout_summary.json"))):
        with open(path) as f:
            s = json.load(f)
        rows.append({
            "checkpoint": s["checkpoint"], "run": os.path.basename(os.path.dirname(os.path.dirname(path))), "seed": s["seed"], "real_episode": s["real_episode"],
            "rod_x": round(s["rod_start"][0], 3), "rod_y": round(s["rod_start"][1], 3), "rod_yaw_deg": s["rod_yaw_deg"],
            "picked": s["picked"], "handed_over": s["handed_over"],
            "rod_max_lift_cm": round(s["rod_max_lift_m"] * 100, 1), "longest_lift_s": round(s["longest_lift_steps"] / 15, 1),
            "lifted_at_end": s["lifted_at_end"], "left_holds_at_end": s["left_holds_at_end"],
            "right_holds_at_end": s["right_holds_at_end"],
        })
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for ckpt in sorted({r["run"] for r in rows}):  # one rollouts/<run> dir per checkpoint and start pose
        rs = [r for r in rows if r["run"] == ckpt]
        n = len(rs)
        print(f"{ckpt}: {n} seeds, picked {sum(r['picked'] for r in rs)}/{n}, "
              f"handed over {sum(r['handed_over'] for r in rs)}/{n}, "
              f"lifted >= 5 cm at the end {sum(r['lifted_at_end'] for r in rs)}/{n}, "
              f"never lifted 5 cm {sum(r['rod_max_lift_cm'] < 5 for r in rs)}/{n}")
        # per real demo whose rod pose was used
        by_ep = {}
        for r in rs:
            by_ep.setdefault(r["real_episode"], []).append(r["picked"])
        print("  picked per demo rod pose: " + ", ".join(
            f"{ep.split('/')[-1]}: {sum(v)}/{len(v)}" for ep, v in sorted(by_ep.items(), key=lambda e: int(e[0].split('/')[-1]))))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", "..", "rollouts"))
