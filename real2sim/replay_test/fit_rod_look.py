"""Fit the rod's colour and roughness so the sim rod's pixels look like the real rod's pixels.

With the rod at its fitted pose (fit_rod.py; pass it as rod_poses/rod_radius in --params) and the robot at the real
measured joints, the pixels that are rod in BOTH the real frame and the sim render are compared: score = mean |real -
sim| over those pixels (0-255), over --frames moments per episode and all three cameras. Each env renders one candidate
material (diffuse RGB, roughness), written to that env's own rod shader; cross-entropy search over the four numbers.

Usage (container, repo root):
    real2sim/run.sh --gpu 5 --name fit_rod_look real2sim/replay_test/fit_rod_look.py --episodes data_local/replay_test/rod_pick \
        --params data_local/replay_test/params/rodfit.json --ep 0 1 4 5 --out data_local/replay_test/rod_fit/look
Writes <out>/look.json {diffuse_color, roughness, mean_abs_diff, start_mean_abs_diff, real/sim mean rod RGB per camera}
and <out>/look.jpg (per camera: real | sim with the start material | sim with the fitted material).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", required=True)
parser.add_argument("--ep", type=int, nargs="+", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--params", default=None, help="SimParams overrides; rod_poses/rod_radius = the geometry fit.")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--frames", type=int, default=3)
parser.add_argument("--iters", type=int, default=8)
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
import omni.usd
import torch
from pxr import Gf, Sdf, Usd

from fit_common import CAMS, PoseRig, episode_views
from sim_scene import REPO, load_params

LO = torch.tensor([0.0, 0.0, 0.0, 0.2])   # diffuse r, g, b, roughness
HI = torch.tensor([0.3, 0.3, 0.6, 1.0])


def rod_shaders(rig):
    """The rod's UsdPreviewSurface shader prim in every env (one material per env)."""
    stage = omni.usd.get_context().get_stage()
    shaders = []
    for env_path in rig.scene.env_prim_paths:
        root = stage.GetPrimAtPath(f"{env_path}/Rod")
        shader = next((p for p in Usd.PrimRange(root) if p.HasAttribute("inputs:diffuseColor")), None)
        assert shader is not None, f"no rod shader under {env_path}/Rod"
        shaders.append(shader)
    return shaders


def set_materials(shaders, cands):
    for shader, (r, g, b, rough) in zip(shaders, cands.tolist()):
        shader.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(r, g, b))
        attr = shader.GetAttribute("inputs:roughness")
        if not attr.IsValid():
            attr = shader.CreateAttribute("inputs:roughness", Sdf.ValueTypeNames.Float)
        attr.Set(float(rough))


def main():
    p = load_params(args_cli.params)
    os.makedirs(args_cli.out, exist_ok=True)
    poses = json.load(open(REPO / p.rod_poses))
    radius = p.rod_radius if p.rod_radius is not None else 0.045
    rig = PoseRig(p, args_cli.device, args_cli.num_envs, [radius])
    shaders = rod_shaders(rig)
    rough_attr = shaders[0].GetAttribute("inputs:roughness")
    start = torch.tensor([*shaders[0].GetAttribute("inputs:diffuseColor").Get(),
                          rough_attr.Get() if rough_attr.IsValid() and rough_attr.Get() is not None else 0.5])
    print(f"[LOOK] {len(shaders)} rod shaders, start material {start.numpy().round(3).tolist()}", flush=True)
    views = []  # (q19, real masks, real BGR frames, rod pose)
    with torch.inference_mode():
        for ep in args_cli.ep:
            d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
            v, images, _, _ = episode_views(d, args_cli.frames, p.close_rise, args_cli.device)
            o = poses[str(ep)]
            pose = torch.tensor([[o["x"], o["y"], o["yaw_deg"], o.get("dz", 0.0)]], device=args_cli.device)
            for (q19, real), imgs in zip(v, images):
                views.append((q19, real, {c: torch.from_numpy(imgs[c][..., ::-1].copy()).to(args_cli.device) for c in CAMS},
                              pose))

        def score(cands):
            """Mean |real - sim| over pixels that are rod in both, per candidate (n,)."""
            set_materials(shaders, cands)
            tot = torch.zeros(rig.n, device=rig.device)
            cnt = torch.zeros(rig.n, device=rig.device)
            for q19, real, real_rgb, pose in views:
                rig.set_robot(q19)
                rig.place(0, pose.expand(rig.n, -1))
                sim = rig.render()
                for c in CAMS:
                    m, rgb = sim[c]
                    both = m & real[c]
                    diff = (rgb.float() - real_rgb[c][None].float()).abs().mean(-1)
                    tot += (diff * both).flatten(1).sum(-1)
                    cnt += both.flatten(1).sum(-1)
            return tot / cnt.clamp(min=1)

        gen = torch.Generator().manual_seed(0)
        start_score = score(start[None].expand(rig.n, -1)).mean().item()
        best, best_score = start.clone(), start_score
        mean, std = start.clone(), torch.tensor([0.05, 0.05, 0.1, 0.25])
        for it in range(args_cli.iters):
            samples = torch.minimum(torch.maximum(mean + std * torch.randn(rig.n - 1, 4, generator=gen), LO), HI)
            cands = torch.cat([best[None], samples])
            s = score(cands).cpu()
            if s.min().item() <= best_score:
                best_score, best = s.min().item(), cands[s.argmin()].clone()
            elite = cands[(-s).topk(6).indices]
            mean, std = elite.mean(0), (elite.std(0) + 0.003).minimum(std)
            print(f"[LOOK] iter {it}: best mean |diff| {best_score:.1f} (start {start_score:.1f}) "
                  f"rgb {best[:3].numpy().round(3).tolist()} roughness {best[3]:.2f}", flush=True)

        # pictures and per-camera colour stats, start vs fitted
        rows, stats = [], {}
        for tag, mat in (("start", start), ("fitted", best)):
            set_materials(shaders, mat[None].expand(rig.n, -1))
            q19, real, real_rgb, pose = views[len(views) // 2]
            rig.set_robot(q19)
            rig.place(0, pose.expand(rig.n, -1))
            sim = rig.render()
            row = []
            for c in CAMS:
                m, rgb = sim[c]
                im = rgb[0].cpu().numpy()[..., ::-1]
                stats.setdefault(c, {})[f"sim_{tag}_rgb"] = rgb[0][m[0]].float().mean(0).round().tolist()
                stats[c]["real_rgb"] = real_rgb[c][real[c][0]].float().mean(0).round().tolist()
                row.append(cv2.resize(np.ascontiguousarray(im), (758, 424)) if c == "cam_left_head" else im)
            rows.append(np.concatenate(row, axis=1))
        real_row = np.concatenate([cv2.resize(views[len(views) // 2][2][c].cpu().numpy()[..., ::-1], (758, 424))
                                   if c == "cam_left_head" else views[len(views) // 2][2][c].cpu().numpy()[..., ::-1]
                                   for c in CAMS], axis=1)
        cv2.imwrite(os.path.join(args_cli.out, "look.jpg"), np.concatenate([real_row] + rows, axis=0),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        out = {"diffuse_color": [round(v, 4) for v in best[:3].tolist()], "roughness": round(float(best[3]), 3),
               "mean_abs_diff": round(best_score, 2), "start_mean_abs_diff": round(start_score, 2),
               "start": start.tolist(), "per_camera": stats}
        json.dump(out, open(os.path.join(args_cli.out, "look.json"), "w"), indent=1)
        print(f"[LOOK] {json.dumps(out)}", flush=True)
        print("[LOOK] done", flush=True)
    rig.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
