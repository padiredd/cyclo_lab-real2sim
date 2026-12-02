"""Fit each camera's mount (and focal length) so the sim robot covers the same pixels as the real robot.

The real lens' optical centre (camera_info cx, cy) is set first (the sim cameras had it at the image centre; the head
camera's is 8 px left and 6 px above it). Then, per camera, a small rotation + shift of the mount and a focal-length
scale are searched (CMA-ES, one search per camera, all three evaluated on the same renders): the look server puts the
robot at the real measured joints of every view and renders which pixels are robot; the score is the overlap (IoU)
with the real robot pixels = dark pixels of the real frame, counted only where the gripper / arms can be (head: on the
table and board; wrists: the lower part of the picture, where the camera's own gripper is).

Usage (host, replay-tools venv):
    python real2sim/replay_test/look/fit_cameras.py --jobs data_local/replay_test/look/jobs --tag cam1 [--evals 250]
Writes <jobs>/<tag>_best.look {"cameras": {...}} and prints the IoU before / after per camera.
"""
import argparse
import json
import os
import sys
import time

import cma
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look_post import CAMS, CLASSES  # noqa: E402

PRIM = {"cam_left_head": "head_cam", "cam_left_wrist": "left_wrist_cam", "cam_right_wrist": "right_wrist_cam"}
# camera_info of the real recordings (identical in the three datasets; head: the block / cup sessions' values)
INTR = {"cam_left_head": {"cx": 328.082, "cy": 182.043, "size": [672, 376]},
        "cam_left_wrist": {"cx": 212.307, "cy": 117.275, "size": [424, 240]},
        "cam_right_wrist": {"cx": 214.965, "cy": 120.762, "size": [424, 240]}}
BOUNDS = np.array([3.0, 3.0, 3.0, 20.0, 20.0, 20.0, 0.04])   # +- deg x3, mm x3, focal scale - 1
ROBOT = CLASSES.index("robot")


def real_dark(bgr):
    """Robot pixels of a real frame: dark and not blue (the rod and the cup are dark blue)."""
    f = bgr.astype(np.int16)
    return (f.max(-1) < 62) & (f[..., 0] - f[..., 2] < 28)


def params_of(x):
    v = np.clip(np.asarray(x), -1, 1) * BOUNDS
    return {"rotvec_deg": v[:3].round(4).tolist(), "trans_mm": v[3:6].round(3).tolist(), "focal_scale": round(1 + v[6], 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--evals", type=int, default=250)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--base", default=None, help="a job dir rendered without any camera change (for the search areas)")
    a = ap.parse_args()
    ids = [v["id"] for v in json.load(open(os.path.join(a.jobs, "_real", "views.json")))]
    real = {(i, c): real_dark(cv2.imread(os.path.join(a.jobs, "_real", f"{i}_{c}.png"))) for i in ids for c in CAMS}
    counter = [0]

    def render(cams):
        name = f"{a.tag}_{counter[0]:04d}"
        counter[0] += 1
        look = {"warm": 0, "cameras": {PRIM[c]: {**cams[c], **INTR[c]} for c in CAMS}}
        tmp = os.path.join(a.jobs, name + ".tmp")
        json.dump(look, open(tmp, "w"))
        os.rename(tmp, os.path.join(a.jobs, name + ".json"))
        t0 = time.time()
        while not os.path.exists(os.path.join(a.jobs, name, "metrics.json")):
            assert not os.path.exists(os.path.join(a.jobs, name, "error.txt")) and time.time() - t0 < 600, name
            time.sleep(0.2)
        return name

    roi = {}

    def ious(name):
        out = {}
        for c in CAMS:
            vals = []
            for i in ids:
                seg = cv2.imread(os.path.join(a.jobs, name, f"{i}_{c}_seg.png"), cv2.IMREAD_GRAYSCALE)
                if (i, c) not in roi:           # where robot pixels count: fixed from the first render
                    if c == "cam_left_head":
                        m = cv2.dilate(np.isin(seg, [1, 2, 3]).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                        m &= cv2.erode((seg != 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0   # not the lab
                    else:
                        m = np.zeros(seg.shape, bool)
                        m[int(0.52 * seg.shape[0]):] = True
                    roi[(i, c)] = m
                m = roi[(i, c)]
                s, r = (seg == ROBOT) & m, real[(i, c)] & m
                union = (s | r).sum()
                if union > 200:
                    vals.append((s & r).sum() / union)
            out[c] = float(np.mean(vals))
        return out

    zero = {c: params_of(np.zeros(7)) for c in CAMS}
    name0 = render(zero)
    iou0 = ious(name0)
    print("IoU with the lens centres set, mounts as before:", {c: round(v, 4) for c, v in iou0.items()}, flush=True)
    opts = {"bounds": [-1, 1], "popsize": a.popsize, "verbose": -9, "seed": 2}
    es = {c: cma.CMAEvolutionStrategy(np.zeros(7), a.sigma, opts) for c in CAMS}
    best = {c: (1 - iou0[c], np.zeros(7)) for c in CAMS}
    while counter[0] < a.evals:
        xs = {c: es[c].ask() for c in CAMS}
        losses = {c: [] for c in CAMS}
        for k in range(a.popsize):
            name = render({c: params_of(xs[c][k]) for c in CAMS})
            iou = ious(name)
            for c in CAMS:
                losses[c].append(1 - iou[c])
                if losses[c][-1] < best[c][0]:
                    best[c] = (losses[c][-1], np.array(xs[c][k]))
        for c in CAMS:
            es[c].tell(xs[c], losses[c])
        json.dump({"cameras": {PRIM[c]: {**params_of(best[c][1]), **INTR[c], "iou": round(1 - best[c][0], 4),
                                         "iou_before": round(iou0[c], 4)} for c in CAMS}},
                  open(os.path.join(a.jobs, f"{a.tag}_best.look"), "w"), indent=1)
        print(f"evals {counter[0]:4d}  IoU " + "  ".join(f"{c.replace('cam_', '')} {1 - best[c][0]:.4f}" for c in CAMS),
              flush=True)
    print("best", json.dumps({c: params_of(best[c][1]) for c in CAMS}), flush=True)


if __name__ == "__main__":
    main()
