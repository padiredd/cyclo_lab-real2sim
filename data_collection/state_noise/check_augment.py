"""Sanity check of the fork's _augment_state() on the real dataset states, using a train config's settings.

Normalises every frame's observation.state exactly like the MIN_MAX preprocessor, runs the patched
DiffusionPolicy._augment_state on it, un-normalises and reports, per dim, the added noise in degrees and the
fraction of samples dropped.

    /mount/scratch4/prabhath/envs/lerobot-cyclo/bin/python data_collection/state_noise/check_augment.py B
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.utils.constants import OBS_STATE

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / f"train_config_{sys.argv[1] if len(sys.argv) > 1 else 'B'}.json").read_text())
root = Path(cfg["dataset"]["root"])
stats = json.loads((root / "meta/stats.json").read_text())["observation.state"]
lo, hi = torch.tensor(stats["min"]), torch.tensor(stats["max"])

frames = pd.concat(pd.read_parquet(p, columns=["observation.state"]) for p in sorted(root.glob("data/**/*.parquet")))
raw = torch.tensor(frames["observation.state"].tolist(), dtype=torch.float32)
norm = 2 * (raw - lo) / (hi - lo + 1e-8) - 1  # LeRobot MIN_MAX, eps 1e-8
state = norm.unsqueeze(1)  # (B, n_obs_steps=1, D) as in training

pol = SimpleNamespace(config=SimpleNamespace(**{k: cfg["policy"][k] for k in
                                               ("state_noise_std", "state_dropout_prob", "state_dropout_dims")}))
torch.manual_seed(0)
out = DiffusionPolicy._augment_state(pol, {OBS_STATE: state})[OBS_STATE].squeeze(1)

dropped = (out[:, 0] == 0) & (norm[:, 0] != 0)
kept = ~dropped
delta = ((out - norm) * (hi - lo) / 2)[kept]  # back to radians, non-dropped samples only
print(f"{len(raw)} frames, dropped fraction (dim 0) {dropped.float().mean():.3f}")
print("dim  noise std (deg)  max |noise| (deg)")
for i in range(10):
    print(f"{i:>3}  {math.degrees(delta[:, i].std()):>14.3f}  {math.degrees(delta[:, i].abs().max()):>16.3f}")
print("dims 8-21 unchanged:", bool(torch.equal(out[:, 8:], norm[:, 8:])))
if dropped.any():
    print("dropped rows: dims 0-6 all zero:", bool((out[dropped, :7] == 0).all()),
          "| dim 7+ untouched:", bool(torch.equal(out[dropped, 7:], norm[dropped, 7:])))
