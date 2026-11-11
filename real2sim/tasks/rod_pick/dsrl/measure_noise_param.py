"""Which low-dimensional noise parametrization should the DSRL actor output? DDIM-10, real demo observations.

The steered x_T is (horizon 64, 16 action dims) = 1024 numbers. DSRL for pi0 steers one row tiled over the horizon.
Compared here: x_T built from K independent rows, each repeated over 64/K consecutive steps (K = 64 is the full
iid noise), scaled to unit variance. Per parametrization: err / best / spread as in measure_noise_control.py.

Usage (inside the container, from the repo root):
    /isaac-sim/python.sh real2sim/tasks/rod_pick/dsrl/measure_noise_param.py --checkpoint checkpoints/pick-blue-cylinder-left-arm-aug-dp-wrist-diffusion \
        --dataset data_local/pick-blue-cylinder-left-arm
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works
import argparse
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", ".."))  # repo root
import json
import os

import numpy as np
import torch

from real2sim.common.policy.sampler import DDIMSampler, expand_noise, load_demo_observations

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--episodes", type=int, default=26)
parser.add_argument("--times", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
parser.add_argument("--num_xt", type=int, default=64)
parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 64])
parser.add_argument("--out", default=os.path.join(ROOT, "rollouts/dsrl/noise_param.json"))
parser.add_argument("--device", default="cuda")
args = parser.parse_args()


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    sampler = DDIMSampler(args.checkpoint, num_steps=10, device=args.device)
    obs = load_demo_observations(sampler, args.dataset, args.episodes, args.times, args.device)
    res = {k: {"err": [], "best": [], "spread": []} for k in args.rows}
    for name, batch, truth in obs:
        cond = sampler.encode(batch)
        full = sampler.sample(cond.expand(args.num_xt, -1), torch.randn(args.num_xt, *sampler.noise_shape, device=args.device))
        ref = full.var(0).mean().sqrt()
        for k in args.rows:
            x_t = expand_noise(torch.randn(args.num_xt, k * sampler.action_dim, device=args.device), k, sampler.horizon)
            a = sampler.sample(cond.expand(args.num_xt, -1), x_t)
            e = sampler.left_err(a, truth)
            res[k]["err"].append(e.mean().item())
            res[k]["best"].append(e.min().item())
            res[k]["spread"].append((a.var(0).mean().sqrt() / ref).item())
        print(name, "  ".join(f"K={k} {res[k]['err'][-1]:.3f}/{res[k]['best'][-1]:.3f}" for k in args.rows), flush=True)
    summary = {k: {m: float(np.mean(v)) for m, v in r.items()} for k, r in res.items()}
    print(f"\n{len(obs)} observations, {args.num_xt} x_T each (DDIM-10)\n{'rows K':>7} {'dims':>5} {'err':>7} {'best':>7} {'spread':>7}")
    for k, m in summary.items():
        print(f"{k:7d} {k * sampler.action_dim:5d} {m['err']:7.4f} {m['best']:7.4f} {m['spread']:7.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "per_observation": res, "args": vars(args)}, f, indent=2)


main()
