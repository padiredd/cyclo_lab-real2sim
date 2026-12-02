"""Fit the rod's size and its pose on the table to the real camera frames of each episode.

The old fit (align_rod_to_real.py) used only the first wrist frames, seen from far away, where a thick rod further off
and a thin rod closer look the same, so size and distance were not separable. Here every episode contributes --frames
moments between the start and the first gripper close (the rod is untouched until then), from all three cameras, with
the sim robot at the real MEASURED joints of that moment: the close-up frames just before the grasp pin the size.

Score = mean IoU between the sim rod silhouette (semantic segmentation) and the blue rod pixels of the real frame,
over frames and cameras. For each candidate radius, x, y, yaw and a height offset dz (in case the real table is not
at the sim table's height) are found per episode by cross-entropy search, starting from the old fit. Each radius
is its own kinematic rod asset, so all candidates of one radius render in parallel (one per env).

Usage (container, repo root):
    real2sim/run.sh --gpu 5 --name fit_rod real2sim/replay_test/fit_rod.py --episodes data_local/replay_test/rod_pick \
        --radii 0.030 0.033 0.036 0.039 0.042 0.045 --ep 0 1 2 4 5 8 --out data_local/replay_test/rod_fit/size_scan
Writes <out>/fit.json ({radius: {episode: {x, y, z, dz, yaw_deg, iou, iou_per_cam}}}), for the best radius
<out>/rod_alignment.json in the format replay.py reads (SimParams.rod_poses), and <out>/ep<i>_r<radius cm>.jpg (rows =
frames; head | left wrist | right wrist; real frame with the real rod outline in yellow and the sim rod's in magenta).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Fit rod size + pose to real frames (see module docstring).")
parser.add_argument("--episodes", required=True)
parser.add_argument("--ep", type=int, nargs="*", default=None)
parser.add_argument("--radii", type=float, nargs="+", required=True, help="Candidate rod radii (m).")
parser.add_argument("--lengths", type=float, nargs="*", default=None,
                    help="Candidate rod lengths (m): every radius is tried with every length (default: SimParams').")
parser.add_argument("--out", required=True)
parser.add_argument("--params", default=None, help="SimParams overrides (scene).")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--frames", type=int, default=4, help="Frames per episode between the start and the close.")
parser.add_argument("--iters", type=int, default=8, help="Cross-entropy iterations per episode and radius.")
parser.add_argument("--no_dz", action="store_true", help="Keep the rod resting on the sim table (dz = 0).")
parser.add_argument("--head_grid_dz", type=float, default=None,
                    help="Start each fit from a head-camera grid search at this dz (m) instead of the old fit.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch

from fit_common import CAMS, PoseRig, episode_views, outline
from sim_scene import REPO, load_params, rod_rest_z


def score(rig, k, cands, views, cam_weights=(1.0, 1.0, 1.0)):
    """Weighted mean IoU over views and cameras per candidate (n,), and per camera (n, 3)."""
    per_cam = torch.zeros(rig.n, len(CAMS), device=rig.device)
    for q19, real in views:
        rig.set_robot(q19)
        rig.place(k, cands)
        sim = rig.render()
        for c, name in enumerate(CAMS):
            m = sim[name][0]
            inter = (m & real[name]).flatten(1).sum(-1).float()
            union = (m | real[name]).flatten(1).sum(-1).float()
            per_cam[:, c] += torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
    per_cam /= len(views)
    w = torch.tensor(cam_weights, device=rig.device)
    return (per_cam * w).sum(1) / w.sum(), per_cam


def head_grid(rig, k, views, dz):
    """Coarse placement from the head camera alone (it is the only one that sees the rod's ends, i.e. where the rod
    is along its own axis): grid over x, y, yaw on the first frame, at a fixed height offset dz."""
    gx, gy, ga = np.meshgrid(np.arange(0.40, 0.601, 0.02), np.arange(-0.20, 0.201, 0.02), np.arange(-8.0, 8.01, 4.0))
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel(), ga.ravel(), np.full(gx.size, dz)], 1), dtype=torch.float32)
    best, best_s = None, -1.0
    for i in range(0, len(grid), rig.n):
        chunk = grid[i:i + rig.n]
        padded = torch.cat([chunk, chunk[-1:].expand(rig.n - len(chunk), -1)]) if len(chunk) < rig.n else chunk
        s, _ = score(rig, k, padded.to(rig.device), views[:1], cam_weights=(1.0, 0.0, 0.0))
        s = s[:len(chunk)].cpu()
        if s.max().item() > best_s:
            best_s, best = s.max().item(), chunk[s.argmax()].clone()
    return best


def fit(rig, k, views, init, gen):
    """Cross-entropy search over x, y, yaw, dz for rod k, starting at init (4,) (from head_grid or the old fit)."""
    dz_on = 0.0 if args_cli.no_dz else 1.0
    best = torch.as_tensor(init, dtype=torch.float32)
    mean, std = best.clone(), torch.tensor([0.02, 0.03, 3.0, 0.012 * dz_on])
    best_score = -1.0
    for _ in range(args_cli.iters):
        samples = mean + std * torch.randn(rig.n - 1, 4, generator=gen)
        cands = torch.cat([best[None], samples]).to(rig.device)
        s, _ = score(rig, k, cands, views)
        if s.max().item() >= best_score:
            best_score, best = s.max().item(), cands[s.argmax()].cpu()
        elite = cands[s.topk(6).indices].cpu()
        mean = elite.mean(0)
        std = (elite.std(0) + torch.tensor([0.002, 0.002, 0.3, 0.001 * dz_on])).minimum(std)
    _, per_cam = score(rig, k, best[None].expand(rig.n, -1).to(rig.device), views)
    return best, best_score, per_cam[0].tolist()


def save_overlay(path, rig, k, best, views, images):
    rows = []
    for (q19, real), imgs in zip(views, images):
        rig.set_robot(q19)
        rig.place(k, best[None].expand(rig.n, -1).to(rig.device))
        sim = rig.render()
        cells = []
        for cam in CAMS:
            im = imgs[cam].copy()
            im[outline(real[cam][0].cpu().numpy())] = (0, 255, 255)
            im[outline(sim[cam][0][0].cpu().numpy())] = (255, 0, 255)
            cells.append(cv2.resize(im, (758, 424)) if cam == "cam_left_head" else im)
        rows.append(np.concatenate(cells, axis=1))
    cv2.imwrite(path, np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    p = load_params(args_cli.params)
    os.makedirs(args_cli.out, exist_ok=True)
    old = json.load(open(REPO / p.rod_poses))
    eps = args_cli.ep or sorted(int(x[2:]) for x in os.listdir(args_cli.episodes) if x.startswith("ep"))
    variants = [(r, L) for r in args_cli.radii for L in (args_cli.lengths or [None])]
    rig = PoseRig(p, args_cli.device, args_cli.num_envs, [v[0] for v in variants], [v[1] for v in variants])
    gen = torch.Generator().manual_seed(0)
    key = lambda v: str(v[0]) if v[1] is None else f"{v[0]}_L{v[1]}"  # noqa: E731
    results = {key(v): {} for v in variants}
    with torch.inference_mode():
        for ep in eps:
            d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
            views, images, times, t_close = episode_views(d, args_cli.frames, p.close_rise, args_cli.device)
            o = old[str(ep)]
            line = []
            for k, (r, L) in enumerate(variants):
                if args_cli.head_grid_dz is not None:
                    init = head_grid(rig, k, views, args_cli.head_grid_dz).tolist()
                else:
                    init = [o["x"], o["y"], o["yaw_deg"], o.get("dz", 0.0)]
                best, s, per_cam = fit(rig, k, views, init, gen)
                x, y, yaw, dz = best.tolist()
                results[key((r, L))][str(ep)] = dict(x=round(x, 4), y=round(y, 4), z=round(rod_rest_z(r, p.table_raise) + dz, 4),
                                                 dz=round(dz, 4), yaw_deg=round(yaw, 2), iou=round(s, 4),
                                                 iou_per_cam=[round(v, 3) for v in per_cam])
                line.append(f"r {r * 100:.1f} cm" + (f" L {L * 100:.0f} cm" if L else "") + f": IoU {s:.3f} (head/L/R {per_cam[0]:.2f}/{per_cam[1]:.2f}/{per_cam[2]:.2f})"
                            f" x {x:.3f} y {y:+.3f} yaw {yaw:+.1f} dz {dz * 100:+.1f} cm")
                save_overlay(os.path.join(args_cli.out, f"ep{ep}_r{r * 100:.1f}" + (f"_L{L * 100:.0f}" if L else "") + ".jpg"),
                             rig, k, best, views, images)
            print(f"[FIT] ep {ep} (frames at {np.round(times, 2).tolist()} s, close {t_close:.2f} s)\n  " + "\n  ".join(line),
                  flush=True)
            json.dump(results, open(os.path.join(args_cli.out, "fit.json"), "w"), indent=1)
    mean_iou = {r: float(np.mean([v["iou"] for v in res.values()])) for r, res in results.items()}
    best_r = max(mean_iou, key=mean_iou.get)
    print("[FIT] mean IoU per variant (radius[_Llength], m): " + ", ".join(f"{r} {v:.3f}" for r, v in mean_iou.items()),
          flush=True)
    print(f"[FIT] best {best_r}; median dz {np.median([v['dz'] for v in results[best_r].values()]) * 100:+.1f} cm", flush=True)
    br = best_r.split("_L")
    json.dump({e: {**v, "radius": float(br[0]), **({"length": float(br[1])} if len(br) > 1 else {})}
               for e, v in results[best_r].items()},
              open(os.path.join(args_cli.out, "rod_alignment.json"), "w"), indent=1)
    print("[FIT] done", flush=True)
    rig.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
