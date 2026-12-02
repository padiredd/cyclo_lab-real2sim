"""Preview the cup-to-basket scene: random real-like layouts, settle, report the tray/cup poses, save camera tiles.

Usage (inside the container, from the repo root):
    CUDA_VISIBLE_DEVICES=4 /isaac-sim/python.sh real2sim/tasks/cup_basket/preview_scene.py --num_envs 8 \
        --robot sg2 --cad_gripper --wrist_calib real2sim/assets/real_gripper/wrist_calib --table_in 29.25 --board
Writes data_local/outputs/real2sim/tasks/cup_basket/preview_<name>.png (head | left wrist | right wrist per env) and prints the
settled tray top height, tray tilt and cup pose per env (the tray must rest on its rim at TRAY_HEIGHT, not wobble).
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
from real2sim.common.cli import add_preset_args, apply_real_sim_args, expand_presets
import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="layouts")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--nominal", action="store_true", help="Every env at the real median layout.")
parser.add_argument("--robot", choices=("bg2", "sg2"), default="sg2")
parser.add_argument("--cad_gripper", action="store_true")
parser.add_argument("--wrist_calib", default=None)
parser.add_argument("--table_in", type=float, default=29.25)
parser.add_argument("--board", action="store_true")
AppLauncher.add_app_launcher_args(parser)
add_preset_args(parser)
args = parser.parse_args(expand_presets())
args.enable_cameras = True
args.headless = True
simulation_app = AppLauncher(args).app

import numpy as np   # noqa: E402
import torch         # noqa: E402
import imageio.v3 as iio   # noqa: E402

from real2sim.common.collect_config import BoardConfig, SceneConfig, table_raise_for_inches   # noqa: E402
from real2sim.tasks.cup_basket.cup_basket_config import CupBasketConfig, TRAY_HEIGHT   # noqa: E402
from real2sim.tasks.cup_basket.scene_cup_basket import CupBasketScene   # noqa: E402


def sample_layout(n, cfg, gen, device):
    """(cup_xy_yaw, tray_xy_yaw) from LayoutConfig, resampling pairs closer than min_gap (rim to tray edge)."""
    L = cfg.layout
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=device, generator=gen)
    for _ in range(100):
        cup = torch.stack([u(*L.cup_x), u(*L.cup_y), u(*L.cup_yaw)], -1)
        tray = torch.stack([u(*L.tray_x), u(*L.tray_y), u(*L.tray_yaw)], -1)
        d = (cup[:, :2] - tray[:, :2]).abs().amax(-1) - 0.140 - 0.045    # half tray top + cup rim radius
        if (d >= L.min_gap).all():
            break
    return cup, tray


def main():
    cfg = CupBasketConfig()
    sc = SceneConfig(robot=args.robot, cad_gripper=args.cad_gripper, wrist_calib=os.path.abspath(args.wrist_calib) if args.wrist_calib else None,
                     table_raise=table_raise_for_inches(args.table_in), board=BoardConfig() if args.board else None)
    apply_real_sim_args(args, sc)
    device = "cuda:0"
    scene = CupBasketScene(args.num_envs, device, sc)
    n = scene.num_envs
    gen = torch.Generator(device=device).manual_seed(args.seed)
    cup, tray = sample_layout(n, cfg, gen, device)
    if args.nominal:
        cup[:, 0], cup[:, 1], cup[:, 2] = 0.52, 0.20, 0.0
        tray[:, 0], tray[:, 1], tray[:, 2] = 0.47, -0.44, 0.0
    with torch.no_grad():
        scene.reset(cup, tray, gen)
        for _ in range(3 * sc.settle_ticks):
            scene.step()
        top = scene.tray_top_z()
        import isaaclab.utils.math as mu
        tq = scene.tray.data.root_quat_w
        down = mu.quat_apply(tq, torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(n, 3))   # the tray's own +z, should point down
        tray_tilt = torch.rad2deg(torch.acos((-down[:, 2]).clamp(-1, 1)))
        local, tilt, bottom, speed = scene.cup_state(cfg.cup.height)
        cup_p = scene.pose_env(scene.obj)[:, :3]; tray_p = scene.pose_env(scene.tray)[:, :3]
        print(f"[PREVIEW] table_top_z {scene.table_top_z:.4f} (expected {scene.table_z - 0.001:.4f}); tray top should be {TRAY_HEIGHT:.3f} above it")
        for i in range(n):
            print(f"[PREVIEW] env {i}: cup ({cup_p[i,0]:.3f},{cup_p[i,1]:.3f}) bottom {bottom[i]:.3f} tilt {tilt[i]:.1f} | "
                  f"tray ({tray_p[i,0]:.3f},{tray_p[i,1]:.3f}) top {top[i]:.3f} tilt {tray_tilt[i]:.1f} deg", flush=True)
        head = scene.head_image().cpu().numpy(); wr = {k: v.cpu().numpy() for k, v in scene.wrist_images().items()}
    rows = []
    for i in range(n):
        h = head[i]
        tiles = [h]
        for k in sorted(wr):                       # wrist images are portrait (424x240): crop/pad to the head's height
            w = wr[k][i]
            w = w[: h.shape[0]] if w.shape[0] >= h.shape[0] else np.pad(w, ((0, h.shape[0] - w.shape[0]), (0, 0), (0, 0)))
            tiles.append(w)
        rows.append(np.concatenate(tiles, 1))
    out = os.path.join(HERE, "..", "..", "..", "data_local/outputs/real2sim", "tasks", "cup_basket", f"preview_{args.name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    iio.imwrite(out, np.concatenate(rows, 0))
    print(f"[PREVIEW] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
