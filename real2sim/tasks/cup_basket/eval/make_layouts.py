"""Write a fixed set of cup + tray layouts for the closed-loop cup evals (layouts100.json), so every checkpoint is scored
on the same scenes. Drawn with the collector's own sampler (preview_scene_layout.sample_layout, LayoutConfig ranges)
from a CPU generator seeded with --seed; the training data used CUDA generators seeded 60000 + part, so these
layouts are fresh draws from the training distribution, not training scenes.

Usage (any Python with torch, from the repo root):
    python real2sim/tasks/cup_basket/eval/make_layouts.py --n 100 --seed 2026 --out real2sim/tasks/cup_basket/eval/layouts100.json
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.realpath(__file__))
from real2sim.tasks.cup_basket.preview_scene_layout import sample_layout   # noqa: E402
from real2sim.tasks.cup_basket.cup_basket_config import CupBasketConfig    # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default=os.path.join(HERE, "layouts100.json"))
args = ap.parse_args()

gen = torch.Generator().manual_seed(args.seed)
cup, tray = sample_layout(args.n, CupBasketConfig(), gen, "cpu")
rows = [{"cup_xy_yaw": [round(float(v), 4) for v in c], "tray_xy_yaw": [round(float(v), 4) for v in t]} for c, t in zip(cup, tray)]
with open(args.out, "w") as f:
    json.dump({"seed": args.seed, "sampler": "preview_scene_layout.sample_layout (LayoutConfig)", "layouts": rows}, f, indent=1)
print(f"{len(rows)} layouts -> {args.out}; cup x {cup[:, 0].min():.3f}-{cup[:, 0].max():.3f} y {cup[:, 1].min():.3f}-{cup[:, 1].max():.3f},"
      f" tray x {tray[:, 0].min():.3f}-{tray[:, 0].max():.3f} y {tray[:, 1].min():.3f}-{tray[:, 1].max():.3f}")
