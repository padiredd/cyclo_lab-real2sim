"""Search for the look parameters that make the renders match the real frames (host side; look_server.py renders).

A problem file (problems/<name>.py) gives
    PARAMS  [(name, start, low, high, "lin" | "log"), ...]
    make_look(p)   {name: value} -> look dict (look_apply.py)
    VIEWS   view id prefixes to use, REGIONS {region: weight} (which pixel classes count, look_post.CLASSES)
    COLOR_REGIONS (optional) regions used to fit the per-camera colour response (default: REGIONS)

For every candidate the look is written as a job, the server renders the views, and the score is computed here:
per camera, a colour response (each channel a quadratic of itself; pulled toward "no change" by --ridge so exposure
cannot stand in for a wrong scene) is fitted on all views of that camera together, and the score is the weighted mean
|real - response(sim)| over the regions, on 4x shrunk images, region interiors only. CMA-ES minimises the score.

Usage (host, replay-tools venv):
    python real2sim/replay_test/look/look_fit.py problems/lights_table.py --jobs data_local/replay_test/look/jobs_fit \
        --tag lt1 [--evals 400] [--popsize 10] [--sigma 0.2]
Writes <jobs>/<tag>_best.look (the best look as json, with its per-camera "post") and <tag>_fitlog.txt (every evaluation).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import cma
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))  # repo root
from real2sim.common.look_post import CAMS, CLASSES, distort, linear_to_srgb, merge_looks, srgb_to_linear  # noqa: E402

DOWN = 4


def load_problem(path):
    spec = importlib.util.spec_from_file_location("problem", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shrink(img, seg):
    """4x area-shrunk image (float 0-1) and per-cell class id (-1 where the cell or a neighbour is mixed: edges)."""
    h, w = seg.shape
    basket = CLASSES.index("basket")       # the sim basket's weave has real holes: count them as basket
    closed = cv2.morphologyEx((seg == basket).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    seg = np.where(closed & (seg == CLASSES.index("table")), basket, seg).astype(np.uint8)
    size = (w // DOWN, h // DOWN)
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    g = cv2.resize(seg, size, interpolation=cv2.INTER_NEAREST).astype(np.int16)
    lo = cv2.erode(seg, np.ones((2 * DOWN + 1, 2 * DOWN + 1), np.uint8))
    hi = cv2.dilate(seg, np.ones((2 * DOWN + 1, 2 * DOWN + 1), np.uint8))
    pure = cv2.resize((lo == hi).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    g[~pure] = -1
    return small, g


class Scorer:
    def __init__(self, jobs, views, regions, color_regions=None, ridge=0.05, lens=False, response="curve", mix=0.05):
        """lens: the looks set the real lens (look_post.lens_attrs), so the real lens distortion is applied to the
        renders before comparing. response: "curve" = each channel a quadratic of itself (enough for grey surfaces);
        "matrix" = a 3x4 colour matrix in linear light, then the per-channel quadratic (cameras that see colours
        differently, e.g. the blue rod: violet in the head camera, cyan in the wrist cameras)."""
        self.jobs, self.regions, self.ridge, self.lens, self.response = jobs, regions, ridge, lens, response
        self.mix = mix
        self.color_regions = color_regions or regions
        ids = [v["id"] for v in json.load(open(os.path.join(jobs, "_real", "views.json")))]
        self.ids = [i for i in ids if any(i.startswith(v) for v in views)]
        self.real = {(i, c): cv2.imread(os.path.join(jobs, "_real", f"{i}_{c}.png")) for i in self.ids for c in CAMS}

    def pairs(self, name, cam):
        """All views of one camera: sim (n, 3), real (n, 3) in 0-1 BGR, class (n,)."""
        S, R, G = [], [], []
        for i in self.ids:
            sim = cv2.imread(os.path.join(self.jobs, name, f"{i}_{cam}.png"))
            seg = cv2.imread(os.path.join(self.jobs, name, f"{i}_{cam}_seg.png"), cv2.IMREAD_GRAYSCALE)
            if self.lens:
                sim, seg = distort(sim, cam), distort(seg, cam, nearest=True)
            s, g = shrink(sim, seg)
            r, _ = shrink(self.real[(i, cam)], seg)
            S.append(s.reshape(-1, 3)), R.append(r.reshape(-1, 3)), G.append(g.reshape(-1))
        return np.concatenate(S), np.concatenate(R), np.concatenate(G)

    def fit_response(self, S, R, G, regions=None):
        """Per channel: real ~ a0 + a1 s + a2 s^2 (least squares, each region weighted equally, ridge toward a = 0, 1, 0).
        regions: the regions used (default: self.color_regions)."""
        w = np.zeros(len(G), np.float32)
        for name in regions or self.color_regions:
            m = G == CLASSES.index(name)
            if m.sum() >= 20:
                w[m] = 1.0 / m.sum()
        w /= max(w.sum(), 1e-9)
        coef = []
        for ch in range(3):
            s, r = S[:, ch], R[:, ch]
            A = np.stack([np.ones_like(s), s, s * s], 1)
            AtA = A.T @ (A * w[:, None]) + self.ridge * np.eye(3)
            Atb = A.T @ (w * r) + self.ridge * np.array([0.0, 1.0, 0.0])
            coef.append(np.linalg.solve(AtA, Atb))
        return np.array(coef)                                             # (3, 3), lowest power first

    NEUTRAL = ("table", "board", "robot")

    def fit_matrix(self, S, R, G, coef):
        """The camera's colour mixing, given its per-channel curve `coef` (fitted on the grey surfaces first):
        linear light, real ~ curve(M sim) with every row of M summing to 1, so grey stays exactly grey (no colour cast
        on the table, board or robot) and only colours move. Mixing is penalised (self.mix): without that, wrong
        object colours in the scene and a strange camera matrix can cancel each other."""
        w = np.zeros(len(G), np.float64)
        for name in self.color_regions:
            m = G == CLASSES.index(name)
            if m.sum() >= 20:
                w[m] = 1.0 / m.sum()
        w /= max(w.sum(), 1e-9)
        grid = np.linspace(0.0, 1.0, 1024)
        A = srgb_to_linear(S).astype(np.float64)
        M = np.zeros((3, 4))
        for i in range(3):
            curve = np.maximum.accumulate(np.clip(sum(coef[i, k] * grid ** k for k in range(3)), 0, 1))
            target = srgb_to_linear(np.interp(R[:, i], curve, grid))     # the real pixel before the camera's curve
            others = [j for j in range(3) if j != i]
            X = np.stack([A[:, j] - A[:, i] for j in others], 1)         # row i = e_i + sum_j m_ij (e_j - e_i)
            y = target - A[:, i]
            m = np.linalg.solve(X.T @ (X * w[:, None]) + self.mix * np.eye(2), X.T @ (w * y))
            M[i, i] = 1.0 - m.sum()
            for j, v in zip(others, m):
                M[i, j] = v
        return M

    def score(self, name):
        total, detail, post = 0.0, {}, {}
        for cam in CAMS:
            S, R, G = self.pairs(name, cam)
            color = {}
            neutral = [r for r in self.color_regions if r in self.NEUTRAL] or list(self.color_regions)
            coef = self.fit_response(S, R, G, neutral if self.response == "matrix" else None)
            if self.response == "matrix":
                M = self.fit_matrix(S, R, G, coef)
                S = linear_to_srgb(np.clip(srgb_to_linear(S) @ M[:, :3].T, 0.0, None)).astype(np.float32)
                color["matrix"] = M.round(5).tolist()
            P = np.clip(sum(coef[None, :, k] * np.clip(S, 0, 1) ** k for k in range(3)), 0, 1)
            err = np.abs(P - R).mean(1) * 255.0
            d, wsum, cam_score = {}, 0.0, 0.0
            for region, weight in self.regions.items():
                m = G == CLASSES.index(region)
                if m.sum() < 20:
                    continue
                d[region] = round(float(err[m].mean()), 2)
                cam_score += weight * d[region]
                wsum += weight
            d["score"] = round(cam_score / max(wsum, 1e-9), 3)
            d["clipped"] = round(float((S.max(1) > 0.985).mean()), 3)      # share of saturated sim pixels
            detail[cam] = d
            post[cam] = {"distort": bool(self.lens), "color": {**color, "degree": 2, "coef": coef.round(5).tolist()}}
            total += d["score"]
        return total / len(CAMS), detail, post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--evals", type=int, default=300)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--start", default=None, help="json {name: value} overriding the problem's start values")
    ap.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args()
    prob = load_problem(a.problem)
    names = [p[0] for p in prob.PARAMS]
    start = {p[0]: p[1] for p in prob.PARAMS}
    if a.start:
        start.update({k: v for k, v in json.load(open(a.start)).items() if k in start})

    def to_unit(name, v):
        _, _, lo, hi, kind = next(p for p in prob.PARAMS if p[0] == name)
        return (np.log(v / lo) / np.log(hi / lo)) if kind == "log" else (v - lo) / (hi - lo)

    def from_unit(x):
        out = {}
        for (name, _, lo, hi, kind), u in zip(prob.PARAMS, np.clip(x, 0, 1)):
            out[name] = float(lo * (hi / lo) ** u) if kind == "log" else float(lo + u * (hi - lo))
        return out

    base = json.load(open(prob.BASE)) if getattr(prob, "BASE", None) else {}
    scorer = Scorer(a.jobs, prob.VIEWS, prob.REGIONS, getattr(prob, "COLOR_REGIONS", None), a.ridge,
                    lens=getattr(prob, "LENS", False), response=getattr(prob, "RESPONSE", "curve"),
                    mix=getattr(prob, "MIX", 0.05))
    log, best = [], (1e9, None)
    counter = [0]

    def evaluate(x):
        nonlocal best
        p = from_unit(x)
        name = f"{a.tag}_{counter[0]:04d}"
        counter[0] += 1
        look = merge_looks(base, prob.make_look(p))
        look.pop("post", None)
        look["views"] = prob.VIEWS
        tmp = os.path.join(a.jobs, name + ".tmp")
        json.dump(look, open(tmp, "w"))
        os.rename(tmp, os.path.join(a.jobs, name + ".json"))
        t0 = time.time()
        while not os.path.exists(os.path.join(a.jobs, name, "metrics.json")):
            if os.path.exists(os.path.join(a.jobs, name, "error.txt")) or time.time() - t0 > a.timeout:
                print("job failed", name, flush=True)
                return 1e3
            time.sleep(0.2)
        s, detail, post = scorer.score(name)
        log.append({"name": name, "score": s, "params": p, "detail": detail})
        if s < best[0]:
            best = (s, name)
            json.dump({**look, "post": post, "_params": p, "_score": s, "_detail": detail},
                      open(os.path.join(a.jobs, f"{a.tag}_best.look"), "w"), indent=1)
        return s

    x0 = [float(np.clip(to_unit(n, start[n]), 0.02, 0.98)) for n in names]
    es = cma.CMAEvolutionStrategy(x0, a.sigma, {"bounds": [0, 1], "popsize": a.popsize, "maxfevals": a.evals,
                                                "verbose": -9, "seed": 1})
    s0 = evaluate(np.array(x0))
    print(f"start score {s0:.3f}", flush=True)
    while not es.stop():
        xs = es.ask()
        es.tell(xs, [evaluate(x) for x in xs])
        json.dump(log, open(os.path.join(a.jobs, f"{a.tag}_fitlog.txt"), "w"))
        print(f"evals {counter[0]:4d}  best {best[0]:.3f} ({best[1]})  gen mean {np.mean([l['score'] for l in log[-a.popsize:]]):.3f}",
              flush=True)
    print("best", best, json.dumps(next(l for l in log if l["name"] == best[1]), indent=1), flush=True)


if __name__ == "__main__":
    main()
