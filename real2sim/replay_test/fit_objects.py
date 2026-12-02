"""Fit where the task's objects stood on the table in each real episode (block_pick: the lime block; cup_basket: the blue
cup and the upturned basket), from the real camera frames: the rod fit (fit_rod.py) for any object.

For --frames moments between the start and the first left-gripper close (nothing has been touched yet), the sim robot is
set to the real measured joints of that moment and every object's sim silhouette (semantic segmentation) is compared with
its colour mask in the real frame (lime / blue / beige, real_masks below) in all three cameras. Score = pooled IoU per
object: all intersections over all unions across frames and cameras, so the large close-up views just before the grasp
count most and a frame where the object is a few pixels at an image edge hardly counts. Each object rests on the 29.25 in table (sim_scene.object_rest), so only x, y and yaw are
searched (the cup is round: x, y only): a coarse grid on the head camera's first frame, then cross-entropy refinement
with all frames and cameras. The objects of one task are searched together (one candidate of each per env; their
masks are separate). Size variants: --block_sizes (block footprints, m), --cup_scales / --basket_scales (footprint
scale of the cup / basket, height kept); one kinematic asset per variant, the i-th of every list is tried together and
each object keeps its own best variant (chosen.json says which, for SimParams.block_size / object_scale).

Usage (container, repo root):
    real2sim/run.sh --gpu 4 --name fit_block real2sim/replay_test/fit_objects.py --task block_pick \
        --episodes data_local/replay_test/block_pick --params data_local/replay_test/params/table29_head.json \
        --block_sizes 0.045 0.05 --out data_local/replay_test/object_fit/block_pick
Writes <out>/fit.json ({variant: {episode: {object: {x, y, yaw_deg, iou, iou_per_cam}}}}), <out>/object_poses.json (each
object from its best variant, the format SimParams.object_poses reads), <out>/chosen.json and <out>/ep<i>[_<variant>].jpg (rows = frames; head | left wrist |
right wrist; real mask outline yellow, sim outline magenta).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Fit object poses to real frames (see module docstring).")
parser.add_argument("--task", choices=("block_pick", "cup_basket"), required=True)
parser.add_argument("--episodes", required=True)
parser.add_argument("--ep", type=int, nargs="*", default=None)
parser.add_argument("--out", required=True)
parser.add_argument("--params", default=None, help="SimParams overrides (scene).")
parser.add_argument("--block_sizes", type=float, nargs="*", default=None,
                    help="block_pick: candidate block footprints (m, square; height stays SimParams.block_size[2]).")
parser.add_argument("--cup_scales", type=float, nargs="*", default=None, help="cup_basket: cup footprint scales.")
parser.add_argument("--basket_scales", type=float, nargs="*", default=None, help="cup_basket: basket footprint scales.")
parser.add_argument("--num_envs", type=int, default=12, help="32 runs the RTX renderer out of descriptor sets (3 cameras).")
parser.add_argument("--frames", type=int, default=4)
parser.add_argument("--iters", type=int, default=10)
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
import gymnasium as gym
import numpy as np
import torch

from fit_common import CAMS, REAL_MASKS, ObjectRig, frame_at, outline
from sim_scene import load_params
# coarse head-camera grid per object: x range, y range, step (m), yaw values (deg)
GRID = {"block": ((0.25, 0.66), (-0.10, 0.46), 0.05, np.arange(-45.0, 45.0, 22.5)),
        "cup": ((0.35, 0.71), (-0.05, 0.41), 0.04, np.array([0.0])),
        "basket": ((0.30, 0.71), (-0.65, -0.19), 0.06, np.arange(-10.0, 10.1, 5.0))}
LOCAL = (np.arange(-0.03, 0.0301, 0.015), np.arange(-45.0, 45.0, 9.0))  # local x/y offsets (m), block yaw sweep (deg)
SEARCH_YAW = {"block": True, "cup": False, "basket": True}
HEAD_ROW0 = 60   # head-camera rows above this show the lab behind the board, never the table objects before the grasp


def episode_views(d, names, n_frames, close_rise, device):
    """n_frames moments before the first left close: [(q19, {cam: {object: real mask (H, W) on device}})], images, times."""
    meta = json.loads(str(d["meta"]))
    g = d["cmd_q"][:, 7]
    closing = g > np.minimum.accumulate(g) + close_rise
    t_close = float(d["cmd_t"][np.argmax(closing)]) if closing.any() else float(d["js_t"][-1])
    times = np.linspace(0.05, max(0.1, t_close - 0.15), n_frames)
    views, images = [], []
    for t in times:
        q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
        real, imgs = {}, {}
        for cam in CAMS:
            f = frame_at(meta["videos"][cam], int(np.argmin(np.abs(d[f"{cam}_t"] - t))))
            imgs[cam] = f
            masks = {n: REAL_MASKS[n](f) for n in names}
            if cam == "cam_left_head":       # the lab behind the board (yellow / blue things) is above row 60
                for m in masks.values():
                    m[:HEAD_ROW0] = False
            real[cam] = {n: torch.from_numpy(m).to(device) for n, m in masks.items()}
        views.append((q19, real))
        images.append(imgs)
    return views, images, times, t_close


# ------------------------------------------------------------------------------------------------ search
def score(rig, cands, views, variant, cams=tuple(CAMS)):
    """Per object: pooled IoU over views and the given cameras (n,), and pooled per camera (n, 3; 1 where the object
    is in neither the real nor the sim image of that camera)."""
    inter_c = {o: torch.zeros(rig.n, len(CAMS), device=rig.device) for o in cands}
    union_c = {o: torch.zeros(rig.n, len(CAMS), device=rig.device) for o in cands}
    for q19, real in views:
        rig.set_robot(q19)
        rig.place(cands, variant)
        sim = rig.render(variant)
        for c, cam in enumerate(CAMS):
            if cam not in cams:
                continue
            for o in cands:
                m, r = sim[cam][o], real[cam][o]
                inter_c[o][:, c] += (m & r).flatten(1).sum(-1).float()
                union_c[o][:, c] += (m | r).flatten(1).sum(-1).float()
    idx = [k for k, c in enumerate(CAMS) if c in cams]
    out = {}
    for o in cands:
        i, u = inter_c[o], union_c[o]
        per_cam = torch.where(u > 0, i / u.clamp(min=1), torch.ones_like(u))
        out[o] = (i[:, idx].sum(1) / u[:, idx].sum(1).clamp(min=1), per_cam)
    return out


def grid_init(rig, names, views, variant):
    """Best head-camera grid point per object on the first view; objects share renders (one candidate each per env)."""
    grids = {}
    for o in names:
        (x0, x1), (y0, y1), step, yaws = GRID[o]
        gx, gy, ga = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step), yaws)
        grids[o] = torch.tensor(np.stack([gx.ravel(), gy.ravel(), ga.ravel()], 1), dtype=torch.float32)
    best = {o: (None, -1.0) for o in names}
    total = max(len(g) for g in grids.values())
    for i in range(0, total, rig.n):
        cands = {}
        for o, g in grids.items():
            chunk = g[i:i + rig.n] if i < len(g) else g[-1:]
            cands[o] = torch.cat([chunk, chunk[-1:].expand(rig.n - len(chunk), -1)]) if len(chunk) < rig.n else chunk
        s = score(rig, {o: c.to(rig.device) for o, c in cands.items()}, views[:1], variant, cams=("cam_left_head",))
        for o in names:
            if i >= len(grids[o]):
                continue
            n_valid = min(rig.n, len(grids[o]) - i)
            so = s[o][0][:n_valid].cpu()
            if so.max().item() > best[o][1]:
                best[o] = (cands[o][so.argmax()].clone(), so.max().item())
    return {o: b[0] for o, b in best.items()}


def local_grid(rig, names, views, init, variant):
    """All frames and cameras: a 5 x 5 grid of x, y offsets (+-3 cm) around the head-camera start, then (block) a yaw
    sweep at the best x, y. The coarse head grid only finds the area; this picks the right basin before the search."""
    off = torch.tensor([[dx, dy] for dx in LOCAL[0] for dy in LOCAL[0]], dtype=torch.float32)
    cands = {}
    for o in names:
        c = init[o][None].repeat(len(off), 1)
        c[:, :2] += off
        cands[o] = c
    out = {}
    for i in range(0, len(off), rig.n):
        chunk = {o: c[i:i + rig.n] for o, c in cands.items()}
        k = len(next(iter(chunk.values())))
        padded = {o: torch.cat([c, c[-1:].expand(rig.n - k, -1)]) for o, c in chunk.items()}
        s = score(rig, {o: c.to(rig.device) for o, c in padded.items()}, views, variant)
        for o in names:
            so = s[o][0][:k].cpu()
            if o not in out or so.max().item() > out[o][1]:
                out[o] = (chunk[o][so.argmax()].clone(), so.max().item())
    best = {o: out[o][0] for o in names}
    if "block" in names:
        yaws = torch.tensor(LOCAL[1], dtype=torch.float32)
        c = best["block"][None].repeat(rig.n, 1)
        c[:len(yaws), 2] = yaws[:rig.n]
        others = {o: best[o][None].expand(rig.n, -1) for o in names if o != "block"}
        s = score(rig, {**{o: v.to(rig.device) for o, v in others.items()}, "block": c.to(rig.device)}, views, variant)
        so = s["block"][0].cpu()
        best["block"] = c[so.argmax()].clone()
    return best


def refine(rig, names, views, init, variant, gen):
    """Cross-entropy over x, y (, yaw) per object, all objects in the same renders."""
    init = local_grid(rig, names, views, init, variant)
    best = {o: init[o].clone() for o in names}
    best_s = {o: -1.0 for o in names}
    mean = {o: init[o].clone() for o in names}
    std = {o: torch.tensor([0.008, 0.008, (6.0 if o == "block" else 4.0) if SEARCH_YAW[o] else 0.0]) for o in names}
    floor = {o: torch.tensor([0.001, 0.001, 0.3 if SEARCH_YAW[o] else 0.0]) for o in names}
    for _ in range(args_cli.iters):
        cands = {o: torch.cat([best[o][None], mean[o] + std[o] * torch.randn(rig.n - 1, 3, generator=gen)])
                 for o in names}
        if "block" in cands:                 # the block looks the same every 90 deg: keep yaw in [-45, 45)
            cands["block"][:, 2] = (cands["block"][:, 2] + 45.0) % 90.0 - 45.0
        s = score(rig, {o: c.to(rig.device) for o, c in cands.items()}, views, variant)
        for o in names:
            so = s[o][0].cpu()
            if so.max().item() >= best_s[o]:
                best_s[o], best[o] = so.max().item(), cands[o][so.argmax()].clone()
            elite = cands[o][so.topk(6).indices]
            mean[o] = elite.mean(0)
            spread = elite.std(0)
            if o == "block":                 # yaw has a 90 deg period: circular mean and spread about it
                a = torch.deg2rad(elite[:, 2] * 4.0)
                mean[o][2] = torch.rad2deg(torch.atan2(a.sin().mean(), a.cos().mean())) / 4.0
                spread[2] = ((elite[:, 2] - mean[o][2] + 45.0) % 90.0 - 45.0).pow(2).mean().sqrt()
            std[o] = (spread + floor[o]).minimum(std[o])
    s = score(rig, {o: best[o][None].expand(rig.n, -1).to(rig.device) for o in names}, views, variant)
    return {o: (best[o], s[o][0][0].item(), s[o][1][0].tolist()) for o in names}


def save_overlay(path, rig, names, best, views, images, variant):
    rows = []
    for (q19, real), imgs in zip(views, images):
        rig.set_robot(q19)
        rig.place({o: best[o][None].expand(rig.n, -1).to(rig.device) for o in names}, variant)
        sim = rig.render(variant)
        cells = []
        for cam in CAMS:
            im = imgs[cam].copy()
            for o in names:
                im[outline(real[cam][o].cpu().numpy())] = (0, 255, 255)
                im[outline(sim[cam][o][0].cpu().numpy())] = (255, 0, 255)
            cells.append(cv2.resize(im, (758, 424)) if cam == "cam_left_head" else im)
        rows.append(np.concatenate(cells, axis=1))
    cv2.imwrite(path, np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    p = load_params(args_cli.params)
    os.makedirs(args_cli.out, exist_ok=True)
    options = {"block": args_cli.block_sizes, "cup": args_cli.cup_scales, "basket": args_cli.basket_scales}
    rig = ObjectRig(p, args_cli.task, args_cli.device, args_cli.num_envs, options)
    names = rig.names
    eps = args_cli.ep or sorted(int(x[2:]) for x in os.listdir(args_cli.episodes) if x.startswith("ep"))
    gen = torch.Generator().manual_seed(0)
    vkey = rig.variant_label
    results = {vkey(v): {} for v in range(rig.n_var)}
    with torch.inference_mode():
        for ep in eps:
            d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
            views, images, times, t_close = episode_views(d, names, args_cli.frames, p.close_rise, rig.device)
            lines = []
            for v in range(rig.n_var):
                init = grid_init(rig, names, views, v)
                fit = refine(rig, names, views, init, v, gen)
                res = {}
                for o, (b, s, per_cam) in fit.items():
                    x, y, yaw = b.tolist()
                    res[o] = dict(x=round(x, 4), y=round(y, 4), yaw_deg=round(yaw, 2), iou=round(s, 4),
                                  iou_per_cam=[round(c, 3) for c in per_cam])
                    lines.append(f"{vkey(v)} {o}: IoU {s:.3f} (head/L/R " + "/".join(f"{c:.2f}" for c in per_cam)
                                 + f") x {x:.3f} y {y:+.3f} yaw {yaw:+.1f}")
                results[vkey(v)][str(ep)] = res
                tag = "" if rig.n_var == 1 else f"_{vkey(v)}"
                save_overlay(os.path.join(args_cli.out, f"ep{ep}{tag}.jpg"), rig, names,
                             {o: fit[o][0] for o in names}, views, images, v)
            print(f"[FIT] ep {ep} (frames {np.round(times, 2).tolist()} s, close {t_close:.2f} s)\n  " + "\n  ".join(lines),
                  flush=True)
            json.dump(results, open(os.path.join(args_cli.out, "fit.json"), "w"), indent=1)
    # each object keeps the variant with its best mean IoU over the episodes
    chosen, poses = {}, {str(e): {} for e in eps}
    for o in names:
        mean_iou = {v: float(np.mean([results[vkey(v)][str(e)][o]["iou"] for e in eps])) for v in range(rig.n_var)}
        best = max(mean_iou, key=mean_iou.get)
        chosen[o] = {"option": rig.options[o][best if len(rig.options[o]) > 1 else 0],
                     "mean_iou": {vkey(v): round(m, 4) for v, m in mean_iou.items()}}
        for e in eps:
            poses[str(e)][o] = results[vkey(best)][str(e)][o]
        print(f"[FIT] {o}: mean IoU per variant " + ", ".join(f"{vkey(v)} {m:.3f}" for v, m in mean_iou.items())
              + f"; best {chosen[o]['option']}", flush=True)
    json.dump(chosen, open(os.path.join(args_cli.out, "chosen.json"), "w"), indent=1)
    json.dump(poses, open(os.path.join(args_cli.out, "object_poses.json"), "w"), indent=1)
    print("[FIT] done", flush=True)
    rig.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
