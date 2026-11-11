"""Kit-less Isaac Lab 3.0 smoke test: build a camera task on Newton physics + the Newton Warp renderer,
step it with zero (hold) actions, save camera frames as PNG and report throughput.

Run from the Isaac Lab 3.0 checkout (uv env), e.g.

    uv run --no-sync python smoke_newton.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel-Visuomotor \
        --num_envs 16 --max_steps 200 --out /scratch/.../smoke_out \
        physics=newton_mjwarp renderer=newton_renderer

Everything after the known flags is passed to Isaac Lab's preset/Hydra CLI (same as the zero agent).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.utils import validate  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides  # noqa: E402
from isaaclab_rl.entrypoints.simple_agents import create_zero_action_policy  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--save_every", type=int, default=50, help="save camera frames every N steps")
    p.add_argument("--save_envs", type=int, default=4, help="envs per saved frame")
    p.add_argument("--out", required=True)
    p.add_argument("--disable_fabric", action="store_true", default=False)
    add_launcher_args(p)
    p.set_defaults(device=None, visualizer=["none"])
    args, hydra_args = setup_preset_cli(p, sys.argv[1:])
    sys.argv = [sys.argv[0]] + hydra_args
    return args


def to_uint8(img: torch.Tensor) -> np.ndarray:
    img = img.detach().float()
    if img.max() > 1.5:  # already 0-255
        img = img / 255.0
    return (img.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


def save_frames(env, out_dir: str, step: int, n_envs: int) -> list[str]:
    saved = []
    for name, sensor in env.unwrapped.scene.sensors.items():
        outputs = getattr(getattr(sensor, "data", None), "output", None)
        if not isinstance(outputs, dict):
            continue
        for dtype, tensor in outputs.items():
            if tensor is None or dtype not in ("rgb", "rgba"):
                continue
            t = tensor if isinstance(tensor, torch.Tensor) else tensor.torch
            t = t[:n_envs, ..., :3]  # (N, H, W, 3)
            row = np.concatenate([to_uint8(t[i]) for i in range(t.shape[0])], axis=1)
            path = os.path.join(out_dir, f"{name}_{dtype}_step{step:05d}.png")
            Image.fromarray(row).save(path)
            saved.append(path)
    return saved


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    env_cfg, _ = resolve_task_config(args.task, "")
    apply_env_overrides(args, env_cfg)
    args.device = env_cfg.sim.device
    validate(env_cfg)

    report = {"task": args.task, "num_envs": args.num_envs, "argv": sys.argv[1:],
              "physics": type(env_cfg.sim.physics).__name__ if hasattr(env_cfg.sim, "physics") else None,
              "gpu": torch.cuda.get_device_name(0)}
    t0 = time.time()
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(env.close)
        env.reset()
        report["build_s"] = round(time.time() - t0, 1)
        policy = create_zero_action_policy(env)
        cams = {k: tuple(getattr(v.data, "image_shape", ())) for k, v in env.unwrapped.scene.sensors.items()
                if hasattr(getattr(v, "data", None), "output")}
        report["cameras"] = cams
        print("[smoke] cameras:", cams, flush=True)
        saved = save_frames(env, args.out, 0, args.save_envs)
        torch.cuda.synchronize()
        t1 = time.time()
        for step in range(1, args.max_steps + 1):
            with torch.inference_mode():
                env.step(policy())
            if step % args.save_every == 0:
                saved += save_frames(env, args.out, step, args.save_envs)
        torch.cuda.synchronize()
        dt = time.time() - t1
        report["steps"] = args.max_steps
        report["env_steps_per_s"] = round(args.max_steps * args.num_envs / dt, 1)
        report["loop_s"] = round(dt, 1)
        report["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        report["frames"] = saved
    print("[smoke] REPORT", json.dumps(report), flush=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
