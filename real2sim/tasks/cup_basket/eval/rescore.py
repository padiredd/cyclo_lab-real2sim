"""Re-score a finished rollout_cup.py run from its per-episode trace.npz files (no simulation) -> <run>/rescore.json.

Why (2026-11-04, cap1k_100k_ddpm batch 1): the end-of-episode rule (collector SuccessConfig at tick 900) fails episodes where
the cup was placed and is still upright on the basket at the end but the policy re-closed a gripper on air afterwards (the
demos end at ~533 ticks with both grippers open; the policy never saw what comes after). And tilt > 45 deg is NOT a failure
sign: the training demos tilt the cup 50-75 deg in the left rim pinch (cup2k_v3_p001: first > 45 deg at ticks 130-168).

Metrics per episode:
  strict     the collector rule at the last tick (rollout_cup.py "success")
  placed     on the basket + both grippers open + at rest for 15 consecutive ticks at some point
  task       placed AND still upright on the basket at the last tick (grippers at the end ignored)
  HEADLINE = placed (user 2026-11-04: "only goal is it places on the basket or not")
  lifted / handed_over (first tick, from rollout_cup.py meta), fallen = cup lying on its side on the table (tilt > 60 deg,
  bottom < 5 cm above the table) for 15 ticks, off_table = cup bottom > 20 cm below the table top.
Status (furthest stage): OK_STRICT, PLACED_GRIPPER_RECLOSED, PLACED_THEN_KNOCKED_OFF, HANDED_OVER_DROPPED, LIFTED_NO_HANDOVER,
NEVER_LIFTED (+ "/off_table" when the cup left the table).

Usage: python real2sim/tasks/cup_basket/eval/rescore.py rollouts/cup_basket/<name> [more runs...]
"""
import glob
import json
import os
import sys

import numpy as np

PLACED_TICKS, FALLEN_TILT, FALLEN_BOTTOM = 15, 60.0, 0.05
GRIP_OPEN = 0.30
SPEED = 0.02


def runs_of(mask, k):
    """True where mask has been true for >= k consecutive ticks."""
    run = np.zeros(len(mask), dtype=int)
    c = 0
    for i, m in enumerate(mask):
        c = c + 1 if m else 0
        run[i] = c
    return run >= k


def score(ep_dir):
    m = json.load(open(os.path.join(ep_dir, "meta.json")))
    z = np.load(os.path.join(ep_dir, "trace.npz"))
    t = dict(zip([str(c) for c in z["columns"]], z["trace"].T))
    on = t["on_basket"] > 0.5
    released = (t["grip_joint_l"] < GRIP_OPEN) & (t["grip_joint_r"] < GRIP_OPEN)
    placed_mask = runs_of(on & released & (t["cup_speed"] < SPEED), PLACED_TICKS)
    placed = bool(placed_mask.any())
    on_end = bool(on[-1])
    fallen = runs_of((t["cup_tilt_deg"] > FALLEN_TILT) & (t["cup_bottom_z"] < FALLEN_BOTTOM) & (t["cup_bottom_z"] > -0.05), PLACED_TICKS)
    off_table = bool((t["cup_bottom_z"] < -0.20).any())
    lifted, handed = m["first_tick"]["lifted"] >= 0, m["first_tick"]["handed_over"] >= 0
    task = placed and on_end
    if m["success"]:
        st = "OK_STRICT"
    elif task:
        st = "PLACED_GRIPPER_RECLOSED"
    elif placed:
        st = "PLACED_THEN_KNOCKED_OFF"
    elif handed:
        st = "HANDED_OVER_DROPPED"
    elif lifted:
        st = "LIFTED_NO_HANDOVER"
    else:
        st = "NEVER_LIFTED"
    if off_table:
        st += "/off_table"
    return {"episode": m["episode"], "strict": bool(m["success"]), "task": task, "placed": placed, "lifted": lifted,
            "handed_over": handed, "fallen": bool(fallen.any()), "off_table": off_table, "status": st,
            "first_placed_tick": int(np.argmax(placed_mask)) - PLACED_TICKS + 1 if placed else -1,
            "cup_init_xy_yaw": m["cup_init_xy_yaw"], "tray_init_xy_yaw": m["tray_init_xy_yaw"]}


def main(run):
    eps = [score(os.path.dirname(f)) for f in sorted(glob.glob(os.path.join(run, "episode_*", "meta.json")))]
    n = len(eps)
    tot = {k: sum(e[k] for e in eps) for k in ("task", "strict", "placed", "lifted", "handed_over", "fallen", "off_table")}
    counts = {}
    for e in eps:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    out = {"run": run, "episodes": n, **{k: f"{v}/{n}" for k, v in tot.items()}, "status_counts": dict(sorted(counts.items())),
           "per_episode": eps}
    with open(os.path.join(run, "rescore.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{os.path.basename(run.rstrip('/'))}: {n} eps | PLACED ON BASKET {tot['placed']}/{n} ({100 * tot['placed'] / max(n, 1):.0f}%)"
          f" | still there at the end {tot['task']} | strict {tot['strict']} | lifted {tot['lifted']} | handed over {tot['handed_over']} | fallen {tot['fallen']}"
          f" | off table {tot['off_table']}\n  {out['status_counts']}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        main(r)
