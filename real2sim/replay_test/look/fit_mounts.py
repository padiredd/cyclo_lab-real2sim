"""Fit where each camera sits on the robot from the robot's own silhouette in the real frames (all three cameras).

The lens is taken as known (the recordings' camera_info: focal lengths, off-centre optical axis, wrist lens distortion;
look_post.REAL_CAMERAS). What is fitted per camera is a 6-dof correction of its mount (3 mm-scale shifts, 3 small
turns) on top of the current one: the sim robot at the real measured joints is rendered (look_server.py), the lens
distortion applied to its robot mask, and compared with the real frame's dark robot pixels (the arms and grippers are
black; the dark-blue rod and cup are told apart by their blue). Score = 1 - mean IoU over the views. The three cameras
do not influence each other, so each has its own CMA-ES search and one render job serves one candidate of each.

Usage (host, replay-tools venv; a look server must be running on --jobs):
    python real2sim/replay_test/look/fit_mounts.py --jobs data_local/replay_test/look/jobs --tag m1 [--gens 25]
Writes <jobs>/<tag>_mounts.txt (json: per camera the USD translate / orient and the IoU before / after) and overlays
<jobs>/_sheets/<tag>_<cam>.jpg (real frames with the sim robot outline: red before, green after).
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))  # repo root
from real2sim.common.look_post import CAMS, CLASSES, distort, lens_attrs  # noqa: E402

ROBOT = CLASSES.index("robot")
PRIMS = {"cam_left_head": "{env}/Robot/ffw_sg2_follower/head_link2/head_cam",
         "cam_left_wrist": "{env}/Robot/ffw_sg2_follower/arm_l_link7/camera_l_bottom_screw_frame/camera_l_link/left_wrist_cam",
         "cam_right_wrist": "{env}/Robot/ffw_sg2_follower/arm_r_link7/camera_r_bottom_screw_frame/camera_r_link/right_wrist_cam"}
SPAN = np.array([0.02, 0.02, 0.02, 3.0, 3.0, 3.0])      # +- m and deg searched around the start


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotvec_quat(r_deg):
    r = np.radians(r_deg)
    th = np.linalg.norm(r)
    return np.array([1.0, 0, 0, 0]) if th < 1e-12 else np.concatenate([[np.cos(th / 2)], np.sin(th / 2) * r / th])


def mount(base, x):
    """base {translate, orient (wxyz)}, x = unit-cube point (0.5 = no change) -> (translate, orient)."""
    d = (np.asarray(x) - 0.5) * 2 * SPAN
    q = qmul(np.asarray(base["orient"]), rotvec_quat(d[3:]))    # the turn is made in the camera's own frame
    return (np.asarray(base["translate"]) + d[:3]).tolist(), (q / np.linalg.norm(q)).tolist()


def real_dark(bgr):
    """The black robot in a real frame: dark, and not blue (the rod and the cup are dark blue)."""
    f = bgr.astype(np.int16)
    return (f.max(-1) < 62) & (f[..., 0] - f[..., 2] < 28)


def view_iou(real, seg, cam, baseline_seg):
    """IoU of the sim robot mask and the real dark mask. Wrist: the lower part of the frame (the own gripper against
    the table). Head: only where the baseline render shows table, board or robot (the lab behind is dark too)."""
    sim = distort(seg, cam, nearest=True) == ROBOT
    dark = real_dark(real)
    if cam == "cam_left_head":
        roi = cv2.dilate((baseline_seg > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        roi[:40] = False                                         # the board's top edge / lab above it
    else:
        roi = np.zeros(seg.shape, bool)
        roi[200:] = True
    inter, union = (sim & dark & roi).sum(), ((sim | dark) & roi).sum()
    return inter / max(union, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gens", type=int, default=25)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--base", default=None, help="json {cam: {translate, orient}} (default: the mounts in <jobs>/*/dump.txt)")
    ap.add_argument("--views", nargs="*", default=None, help="view id prefixes (default: all)")
    ap.add_argument("--cams", nargs="*", default=list(CAMS))
    a = ap.parse_args()
    ids = [v["id"] for v in json.load(open(os.path.join(a.jobs, "_real", "views.json")))]
    ids = [i for i in ids if not a.views or any(i.startswith(v) for v in a.views)]
    real = {(i, c): cv2.imread(os.path.join(a.jobs, "_real", f"{i}_{c}.png")) for i in ids for c in CAMS}
    base = json.load(open(a.base))
    lens = {c: lens_attrs(c) for c in CAMS}
    counter = [0]

    def run_job(mounts):
        name = f"{a.tag}_{counter[0]:04d}"
        counter[0] += 1
        attrs = []
        for c in CAMS:
            t, q = mounts[c]
            attrs += [{"prim": PRIMS[c], "attr": "xformOp:translate", "value": t},
                      {"prim": PRIMS[c], "attr": "xformOp:orient", "value": q}]
            attrs += [{"prim": PRIMS[c], "attr": k, "value": float(v)} for k, v in lens[c].items()]
        tmp = os.path.join(a.jobs, name + ".tmp")
        json.dump({"views": ids, "warm": 1, "attrs": attrs}, open(tmp, "w"))
        os.rename(tmp, os.path.join(a.jobs, name + ".json"))
        t0 = time.time()
        while not os.path.exists(os.path.join(a.jobs, name, "metrics.json")):
            assert not os.path.exists(os.path.join(a.jobs, name, "error.txt")) and time.time() - t0 < 600, name
            time.sleep(0.2)
        return name

    def segs(name):
        return {(i, c): cv2.imread(os.path.join(a.jobs, name, f"{i}_{c}_seg.png"), cv2.IMREAD_GRAYSCALE)
                for i in ids for c in CAMS}

    start_name = run_job({c: mount(base[c], np.full(6, 0.5)) for c in CAMS})
    seg0 = segs(start_name)

    def scores(name):
        s = segs(name)
        return {c: 1.0 - float(np.mean([view_iou(real[(i, c)], s[(i, c)], c, seg0[(i, c)]) for i in ids])) for c in CAMS}

    s0 = scores(start_name)
    print("start IoU", {c: round(1 - v, 4) for c, v in s0.items()}, flush=True)
    es = {c: cma.CMAEvolutionStrategy([0.5] * 6, a.sigma, {"bounds": [0, 1], "popsize": a.popsize, "verbose": -9,
                                                           "seed": 3 + k}) for k, c in enumerate(a.cams)}
    best = {c: (s0[c], np.full(6, 0.5), start_name) for c in CAMS}
    for gen in range(a.gens):
        xs = {c: es[c].ask() for c in a.cams}
        vals = {c: [] for c in a.cams}
        for k in range(a.popsize):
            name = run_job({c: mount(base[c], xs[c][k] if c in xs else best[c][1]) for c in CAMS})
            sc = scores(name)
            for c in a.cams:
                vals[c].append(sc[c])
                if sc[c] < best[c][0]:
                    best[c] = (sc[c], np.array(xs[c][k]), name)
        for c in a.cams:
            es[c].tell(xs[c], vals[c])
        print(f"gen {gen:2d} IoU " + "  ".join(f"{c.replace('cam_', '')} {1 - best[c][0]:.4f}" for c in a.cams), flush=True)
        out = {}
        for c in CAMS:
            t, q = mount(base[c], best[c][1])
            d = (best[c][1] - 0.5) * 2 * SPAN
            out[c] = {"translate": t, "orient": q, "iou_before": round(1 - s0[c], 4), "iou_after": round(1 - best[c][0], 4),
                      "shift_mm": (1000 * d[:3]).round(2).tolist(), "turn_deg": d[3:].round(3).tolist(), "lens": lens[c]}
        json.dump(out, open(os.path.join(a.jobs, f"{a.tag}_mounts.txt"), "w"), indent=1)
    # overlays: the final best of every camera in one job
    final = run_job({c: mount(base[c], best[c][1]) for c in CAMS})
    s1 = segs(final)
    os.makedirs(os.path.join(a.jobs, "_sheets"), exist_ok=True)
    for c in CAMS:
        tiles = []
        for i in ids[::3]:
            img = cv2.resize(real[(i, c)], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for seg, col in ((seg0[(i, c)], (0, 0, 255)), (s1[(i, c)], (0, 255, 0))):
                m = cv2.resize((distort(seg, c, nearest=True) == ROBOT).astype(np.uint8), None, fx=2, fy=2,
                               interpolation=cv2.INTER_NEAREST)
                img[(m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0] = col
            tiles.append(img)
        n = 3 if c == "cam_left_head" else 6
        rows = [np.hstack(tiles[k:k + n]) for k in range(0, len(tiles) - len(tiles) % n or len(tiles), n)]
        cv2.imwrite(os.path.join(a.jobs, "_sheets", f"{a.tag}_{c}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("final IoU", {c: round(1 - v, 4) for c, v in scores(final).items()}, flush=True)


if __name__ == "__main__":
    main()
