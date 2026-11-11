"""Place the sim rod so it shows up in the sim wrist cameras where it is in a real demo's first wrist frames.

The robot holds the env's start pose (the tabletop yaml pose, as in rollout_diffusion_policy.py), so the sim wrist
cameras are where the policy's first observation is taken. For every real episode, the rod's (x, y, yaw) on the table
is searched so the rod's silhouette in the sim left and right wrist images overlaps the blue rod in the real episode's
first left/right wrist frames as well as possible (mean IoU of the two cameras): a coarse grid, then a few rounds of
cross-entropy refinement. Many candidate poses are rendered at once, one per env; the rod is kinematic here.

Writes <out_dir>/rod_alignment.json ({episode: {x, y, z, yaw_deg, iou_left, iou_right}}) and per episode
<out_dir>/ep<i>_alignment.png (real | sim | sim with the real rod outline, left wrist then right wrist) and
<out_dir>/ep<i>_real_outline.png (the real rod outlines, left|right, as laid out in rollout wrist_cameras.mp4).

Usage (inside the container, from the repo root):
    /isaac-sim/python.sh real2sim/tasks/rod_pick/real_demos/align_rod_to_real.py --dataset data_local/blue-cylinder-handover \
        --out_dir rollouts/rod_alignment/blue-cylinder-handover --device cuda:1
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))  # repo root, so `import real2sim...` works

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys


from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Fit the sim rod pose to real first wrist frames.")
parser.add_argument("--task", type=str, default="Cyclo-Reach-FFW-BG2-v0", help="Name of the task.")
parser.add_argument("--dataset", type=str, required=True, help="Real dataset dir: <i>/videos/<i>_0/cam_*_wrist.mp4.")
parser.add_argument("--episodes", type=int, nargs="*", default=None, help="Episode indices (default: all).")
parser.add_argument("--out_dir", type=str, required=True, help="Output directory.")
parser.add_argument("--num_envs", type=int, default=32, help="Candidate rod poses rendered per step.")
parser.add_argument("--wrist_rot90", type=int, default=1, help="As in rollout_diffusion_policy.py.")
parser.add_argument("--wrist_yaw_deg", type=float, default=0.0, help="As in rollout_diffusion_policy.py.")
parser.add_argument(
    "--real_start_pose", action="store_true",
    help="Diagnostic only: hold each episode's recorded first joint state (<i>/joint_states.npz) instead of the yaml"
    " start pose, to check that the sim wrist cameras reproduce the real views when the arms are where they really were.",
)
parser.add_argument(
    "--no_head", action="store_true",
    help="Fit to the wrist cameras only. By default the head camera is fitted too: the wrist cameras see only the middle"
    " of the rod, so its position along its own axis (world y) is set by where the head camera sees the rod's ends.",
)
parser.add_argument(
    "--fit_cams", type=str, nargs="+", default=None, choices=["left_wrist", "right_wrist", "head"],
    help="Cameras whose IoU is maximized (default: all rendered ones). The others are still rendered and reported.",
)
parser.add_argument("--rod_z", type=float, default=0.770, help="Rod center height resting on the table (m).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab_tasks.utils import parse_env_cfg

import cyclo_lab  # noqa: F401

from real2sim.common.cameras import HEAD_CAMERA, WRIST_CAMERAS, add_head_camera, add_wrist_cameras, rod_rot_with_yaw

IMG_H, IMG_W = 424, 240  # policy / real wrist image size (portrait)
# search box (env frame): covers the rod spread seen in the demos with margin
X_RANGE, Y_RANGE, YAW_RANGE = (0.30, 0.70), (-0.30, 0.30), (-20.0, 20.0)


def real_rod_mask(frame):
    """Blue rod pixels in a real wrist frame (H, W, 3 uint8): blue clearly above red and green, not too dark."""
    f = frame[..., :3].astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (b > 1.5 * r) & (b > 1.25 * g) & (b > 45)


def first_frame(path):
    return next(iter(iio.imiter(path)))[..., :3]


def outline(mask, width=2):
    m = torch.from_numpy(mask)[None, None].float()
    eroded = -torch.nn.functional.max_pool2d(-m, 2 * width + 1, stride=1, padding=width)
    return (m - eroded)[0, 0].numpy() > 0.5


def main():
    episodes = args_cli.episodes
    if episodes is None:
        episodes = sorted(int(d) for d in os.listdir(args_cli.dataset) if d.isdigit())
    out_dir = os.path.abspath(args_cli.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    n = args_cli.num_envs
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=n)
    env_cfg.scene.env_spacing = 8.0  # keep other envs' rods out of each wrist camera
    # same control rate and hold as the rollout, so the arms settle to the same pose
    env_cfg.decimation = round(1.0 / (15.0 * env_cfg.sim.dt))
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.episode_length_s = 1e6
    env_cfg.actions.lift_action = None
    for side in ("l", "r"):
        setattr(env_cfg.actions, f"arm_{side}_action", JointPositionActionCfg(
            asset_name="robot", joint_names=[f"arm_{side}_joint[1-7]"], scale=1.0, use_default_offset=False))
        setattr(env_cfg.actions, f"gripper_{side}_action", JointPositionActionCfg(
            asset_name="robot", joint_names=[f"gripper_{side}_joint[1-4]"], scale=1.0, use_default_offset=False))
    rod_spawn = env_cfg.scene.rod.spawn.replace(
        semantic_tags=[("class", "rod")],
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
    )
    env_cfg.scene.rod = env_cfg.scene.rod.replace(spawn=rod_spawn)
    rod_rot0 = env_cfg.scene.rod.init_state.rot
    render_h, render_w = (IMG_W, IMG_H) if args_cli.wrist_rot90 % 2 else (IMG_H, IMG_W)
    add_wrist_cameras(env_cfg.scene, render_h, render_w, args_cli.wrist_yaw_deg,
                      data_types=("rgb", "semantic_segmentation"))
    cam_names = [c["name"] for c in WRIST_CAMERAS.values()]
    real_videos = ["cam_left_wrist", "cam_right_wrist"]
    if not args_cli.no_head:
        add_head_camera(env_cfg.scene)
        head = getattr(env_cfg.scene, HEAD_CAMERA["name"])
        head.data_types = ["rgb", "semantic_segmentation"]
        head.colorize_semantic_segmentation = False
        cam_names.append(HEAD_CAMERA["name"])
        real_videos.append("cam_left_head")
    for term in vars(env_cfg.commands).values():
        if hasattr(term, "debug_vis"):
            term.debug_vis = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped
    robot, rod = unwrapped.scene["robot"], unwrapped.scene["rod"]
    am = unwrapped.action_manager
    origins = unwrapped.scene.env_origins
    cams = [unwrapped.scene[name] for name in cam_names]
    rot90 = [args_cli.wrist_rot90] * 2 + [0] * (len(cams) - 2)  # wrist renders are turned to portrait
    cam_keys = ["left_wrist", "right_wrist", "head"][:len(cams)]
    fit_ids = [cam_keys.index(c) for c in args_cli.fit_cams] if args_cli.fit_cams else list(range(len(cams)))

    with torch.inference_mode():
        env.reset()
        hold = torch.cat([robot.data.default_joint_pos[:, am.get_term(t)._joint_ids] for t in am.active_terms], dim=-1)
        for _ in range(10):
            env.step(hold)

        def hold_real_start(ep):
            """Put the arms and grippers at the episode's first recorded joint state and hold them there."""
            d = np.load(os.path.join(args_cli.dataset, str(ep), "joint_states.npz"))
            names, q0 = list(d["js_names"]), d["js_q"][0]
            pos = robot.data.default_joint_pos.clone()
            for j, name in enumerate(robot.joint_names):
                src = name[:-1] + "1" if name.startswith("gripper_") else name  # fingers follow joint1
                if src in names and not name.startswith(("head", "lift")):
                    pos[:, j] = float(q0[names.index(src)])
            robot.write_joint_state_to_sim(pos, torch.zeros_like(pos))
            target = torch.cat([pos[:, am.get_term(t)._joint_ids] for t in am.active_terms], dim=-1)
            for _ in range(10):
                env.step(target)
            return target

        def render(poses):
            """poses (n, 3): x, y, yaw_deg per env -> per camera: sim rod masks (n, H, W) bool, RGB of env 0."""
            pose = torch.zeros(n, 7, device=unwrapped.device)
            pose[:, 0] = poses[:, 0]
            pose[:, 1] = poses[:, 1]
            pose[:, 2] = args_cli.rod_z
            pose[:, :3] += origins
            pose[:, 3:] = torch.tensor([rod_rot_with_yaw(rod_rot0, float(a)) for a in poses[:, 2]], device=unwrapped.device)
            rod.write_root_pose_to_sim(pose)
            env.step(hold_now)
            masks, rgbs = [], []
            for cam, k in zip(cams, rot90):
                seg = cam.data.output["semantic_segmentation"][..., 0]
                ids = [int(k) for k, v in cam.data.info[0]["semantic_segmentation"]["idToLabels"].items()
                       if v.get("class") == "rod"]
                m = torch.zeros_like(seg, dtype=torch.bool)
                for i in ids:
                    m |= seg == i
                masks.append(torch.rot90(m, k=k, dims=(1, 2)))
                rgbs.append(torch.rot90(cam.data.output["rgb"][..., :3], k=k, dims=(1, 2)))
            return masks, [r[0].cpu().numpy() for r in rgbs]

        def score(sim_masks, real_masks):
            """Mean IoU over the fitted cameras (n,) and per camera IoU (n, cams)."""
            ious = []
            for sim, real in zip(sim_masks, real_masks):
                inter = (sim & real).flatten(1).sum(-1).float()
                union = (sim | real).flatten(1).sum(-1).float()
                ious.append(torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)))
            iou = torch.stack(ious, 1)
            return iou[:, fit_ids].mean(1), iou

        def evaluate(cands, real_masks):
            cands = torch.as_tensor(cands, dtype=torch.float32, device=unwrapped.device)
            scores = []
            for i in range(0, len(cands), n):
                chunk = cands[i:i + n]
                padded = torch.cat([chunk, chunk[-1:].expand(n - len(chunk), -1)]) if len(chunk) < n else chunk
                s, _ = score(render(padded)[0], real_masks)
                scores.append(s[:len(chunk)])
            return cands, torch.cat(scores)

        hold_now = hold
        results = {}
        gen = torch.Generator(device="cpu").manual_seed(0)
        for ep in episodes:
            vdir = os.path.join(args_cli.dataset, str(ep), "videos", f"{ep}_0")
            real = [first_frame(os.path.join(vdir, f"{c}.mp4")) for c in real_videos]
            assert real[0].shape[:2] == (IMG_H, IMG_W), real[0].shape
            assert len(real) < 3 or real[2].shape[:2] == (HEAD_CAMERA["height"], HEAD_CAMERA["width"]), real[2].shape
            real_masks_np = [real_rod_mask(f) for f in real]
            real_masks = [torch.from_numpy(m)[None].to(unwrapped.device) for m in real_masks_np]
            if args_cli.real_start_pose:
                hold_now = hold_real_start(ep)

            # coarse grid
            gx, gy, ga = np.meshgrid(np.linspace(*X_RANGE, 11), np.linspace(*Y_RANGE, 11), [-10.0, 0.0, 10.0])
            cands, scores = evaluate(np.stack([gx.ravel(), gy.ravel(), ga.ravel()], 1), real_masks)
            best = cands[scores.argmax()].cpu()
            best_score = scores.max().item()
            # cross-entropy refinement around the best poses
            mean, std = best.clone(), torch.tensor([0.03, 0.03, 6.0])
            for _ in range(8):
                samples = mean + std * torch.randn(n - 1, 3, generator=gen)
                samples[:, 0].clamp_(*X_RANGE)
                samples[:, 1].clamp_(*Y_RANGE)
                samples[:, 2].clamp_(*YAW_RANGE)
                cands, scores = evaluate(torch.cat([best[None], samples]), real_masks)
                if scores.max().item() >= best_score:
                    best_score, best = scores.max().item(), cands[scores.argmax()].cpu()
                elite = cands[scores.topk(6).indices].cpu()
                mean, std = elite.mean(0), (elite.std(0) + torch.tensor([0.002, 0.002, 0.3])).minimum(std)

            sim_masks, sim_rgb = render(best[None].expand(n, -1))
            _, ious = score(sim_masks, real_masks)
            ious = ious[0].tolist()
            x, y, yaw = best.tolist()
            results[str(ep)] = dict(x=round(x, 4), y=round(y, 4), z=args_cli.rod_z, yaw_deg=round(yaw, 2),
                                    iou_left=round(ious[0], 3), iou_right=round(ious[1], 3),
                                    **({"iou_head": round(ious[2], 3)} if len(ious) > 2 else {}))
            print(f"[INFO]: episode {ep}: rod x={x:.3f} y={y:.3f} yaw={yaw:+.1f} deg,"
                  f" IoU left {ious[0]:.2f} right {ious[1]:.2f}"
                  + (f" head {ious[2]:.2f}" if len(ious) > 2 else ""), flush=True)

            # pictures: real | sim | sim + real rod outline (yellow) + sim rod outline (magenta), per camera
            # (wrist cameras in the top row; the head camera, if fitted, below)
            panels, outlines = [], []
            for c in range(len(cams)):
                real_line = outline(real_masks_np[c])
                sim_line = outline(sim_masks[c][0].cpu().numpy())
                over = sim_rgb[c].copy()
                over[sim_line] = (255, 0, 255)
                over[real_line] = (255, 230, 0)
                panels.append(np.concatenate([real[c], sim_rgb[c], over], 1))
                if c < 2:
                    rgba = np.zeros((IMG_H, IMG_W, 4), np.uint8)
                    rgba[real_line] = (255, 230, 0, 255)
                    outlines.append(rgba)
            rows = [np.concatenate(panels[:2], 1)] + panels[2:]
            width = max(r.shape[1] for r in rows)
            picture = np.concatenate([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows], 0)
            iio.imwrite(os.path.join(out_dir, f"ep{ep}_alignment.png"), picture)
            iio.imwrite(os.path.join(out_dir, f"ep{ep}_real_outline.png"), np.concatenate(outlines, 1))
            with open(os.path.join(out_dir, "rod_alignment.json"), "w") as f:
                json.dump(results, f, indent=2)

    print(f"[INFO]: Wrote {os.path.join(out_dir, 'rod_alignment.json')}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
