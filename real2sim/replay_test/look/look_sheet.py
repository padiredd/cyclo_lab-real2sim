"""Contact sheet and numbers of a look job (look_server.py): per view real | sim (after the per-camera pipeline) | |diff|.

Usage (host, replay-tools venv):
    python real2sim/replay_test/look/look_sheet.py <jobs>/<name> [--views rod00a cup05b ...] [--cams cam_left_head ...]
        [--post look.json] [--out sheet_dir] [--compare <jobs>/<other>]
Writes <out>/<name>_<cam>.jpg (default out: <jobs>/_sheets) and prints the per-camera, per-region table.
--compare adds the other job's render as a column (real | other | this | diff of this).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))  # repo root
from real2sim.common.look_post import CAMS, apply_post, distort, pool, region_stats  # noqa: E402


def load(job, view, cam, post):
    sim = cv2.imread(os.path.join(job, f"{view}_{cam}.png"))
    return apply_post(sim, post.get(cam), cam=cam) if sim is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--views", nargs="*", default=None)
    ap.add_argument("--cams", nargs="*", default=list(CAMS))
    ap.add_argument("--post", default=None, help="json with a 'post' block (default: the job's own look file)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--no_sheet", action="store_true")
    a = ap.parse_args()
    job = a.job.rstrip("/")
    jobs, name = os.path.dirname(job), os.path.basename(job)
    look = json.load(open(a.post if a.post else job + ".json"))
    post = look.get("post") or {}
    real_dir = os.path.join(jobs, "_real")
    ids = [v["id"] for v in json.load(open(os.path.join(real_dir, "views.json")))]
    ids = [i for i in ids if os.path.exists(os.path.join(job, f"{i}_{CAMS[0]}.png"))]
    show = [i for i in ids if not a.views or any(i.startswith(w) for w in a.views)]
    out = a.out or os.path.join(jobs, "_sheets")
    os.makedirs(out, exist_ok=True)
    table = {}
    for cam in a.cams:
        rows, stats = [], []
        for i in ids:
            real = cv2.imread(os.path.join(real_dir, f"{i}_{cam}.png"))
            sim = load(job, i, cam, post)
            seg = cv2.imread(os.path.join(job, f"{i}_{cam}_seg.png"), cv2.IMREAD_GRAYSCALE)
            if (post.get(cam) or {}).get("distort"):
                seg = distort(seg, cam, nearest=True)
            stats.append(region_stats(real, sim, seg))
            if i in show and not a.no_sheet:
                cols = [real]
                if a.compare:
                    cols.append(cv2.imread(os.path.join(a.compare, f"{i}_{cam}.png")))
                cols += [sim, cv2.absdiff(real, sim)]
                row = np.hstack(cols)
                cv2.putText(row, i, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                rows.append(row)
        table[cam] = pool(stats)
        if rows:
            per_line = 1 if cam == "cam_left_head" else 3
            lines = [np.hstack(rows[k:k + per_line]) for k in range(0, len(rows), per_line)]
            w = max(l.shape[1] for l in lines)
            lines = [np.pad(l, ((0, 0), (0, w - l.shape[1]), (0, 0))) for l in lines]
            cv2.imwrite(os.path.join(out, f"{name}_{cam}.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for cam, t in table.items():
        print(cam)
        for region, v in t.items():
            r, s = v["real"][::-1], v["sim"][::-1]   # BGR -> RGB
            print(f"  {region:10s} n {v['n']:7d}  |diff| {v['diff']:5.1f}   real RGB {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f}"
                  f"   sim RGB {s[0]:5.1f} {s[1]:5.1f} {s[2]:5.1f}")
    json.dump(table, open(os.path.join(out, f"{name}_table.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
