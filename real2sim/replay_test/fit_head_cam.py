"""Calibrate the sim head camera's mount from the real head frames, using the robot's own arms as the target.

The arms are at known joint angles in every real frame (the recorded joint states), so with a correct camera mount the
sim robot's silhouette in the head image must cover the real (black) arms. Score = IoU between the sim robot
silhouette (semantic segmentation, class "robot") and the real dark pixels (max RGB < --dark, rows >= --row0, to skip
the lab behind the board), averaged over frames from several episodes (different arm poses). A 6-dof correction of the
camera pose (rotation about the camera's own axes, translation in the head_link2 frame) is found by cross-entropy search;
candidates are rendered in parallel, one camera mount per env (the camera prim's own translate/orient ops). The lens is the real ZED one
(SimParams.head_lens_real, forced on here).

Usage (container, repo root):
    real2sim/run.sh --gpu 4 --name fit_head_cam real2sim/replay_test/fit_head_cam.py --episodes data_local/replay_test/rod_pick \
        --ep 0 3 6 9 12 15 18 21 --out data_local/replay_test/head_calib
Writes <out>/head_calib.json ({offset_pos, offset_rot, rotvec_deg, translation_mm, iou_before, iou_after}) for
SimParams.head_calib, and <out>/overlay.jpg (real frames; real dark mask outline yellow, sim robot outline magenta
before (top half) / after).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", required=True)
parser.add_argument("--ep", type=int, nargs="+", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--params", default=None)
parser.add_argument("--num_envs", type=int, default=12)
parser.add_argument("--frames", type=int, default=3, help="Frames per episode (spread over the whole episode).")
parser.add_argument("--iters", type=int, default=14)
parser.add_argument("--dark", type=int, default=50)
parser.add_argument("--row0", type=int, default=60)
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
import omni.usd
from pxr import Gf

from fit_common import frame_at, outline
from sim_scene import build_scene, load_params

from real2sim.common.policy.sampler import STATE_JOINTS


def main():
    p = load_params(args_cli.params, head_lens_real=True, robot_semantic=True)
    os.makedirs(args_cli.out, exist_ok=True)
    cfg = build_scene(p, args_cli.device, num_envs=args_cli.num_envs, camera_types=("rgb", "semantic_segmentation"))
    cfg.scene.rod = None
    env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
    uw = env.unwrapped
    env.reset()
    sim, scene, robot, cam = uw.sim, uw.scene, uw.scene["robot"], uw.scene["head_cam"]
    n, dev = args_cli.num_envs, uw.device
    arm_ids = robot.find_joints([j for j in STATE_JOINTS if j.startswith("arm_")], preserve_order=True)[0]
    arm_cols = [i for i, j in enumerate(STATE_JOINTS) if j.startswith("arm_")]
    fingers = {s: robot.find_joints([f"gripper_{s}_joint{i + 1}" for i in range(4)], preserve_order=True)[0] for s in "lr"}
    hl_ids = robot.find_joints(STATE_JOINTS[16:], preserve_order=True)[0]

    # real views: (q19, real dark mask (H, W) on device, real BGR frame)
    views = []
    for ep in args_cli.ep:
        d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
        meta = json.loads(str(d["meta"]))
        for t in np.linspace(0.5, d["js_t"][-1] - 0.5, args_cli.frames):
            q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
            f = frame_at(meta["videos"]["cam_left_head"], int(np.argmin(np.abs(d["cam_left_head_t"] - t))))
            m = f.max(-1) < args_cli.dark
            m[:args_cli.row0] = False
            views.append((q19, torch.from_numpy(m).to(dev), f))
    print(f"[HEAD] {len(views)} frames from episodes {args_cli.ep}", flush=True)

    def step_render():
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=uw.physics_dt)
        sim.render()
        cam.update(dt=0.0, force_recompute=True)
        seg = cam.data.output["semantic_segmentation"][..., 0]
        ids = [int(i) for i, v in cam.data.info[0]["semantic_segmentation"]["idToLabels"].items()
               if v.get("class") == "robot"]
        m = torch.zeros_like(seg, dtype=torch.bool)
        for i in ids:
            m |= seg == i
        m[:, :args_cli.row0] = False
        return m

    def set_robot(q19):
        q = robot.data.default_joint_pos.clone()
        q19 = torch.as_tensor(q19, dtype=torch.float32, device=dev)
        q[:, arm_ids] = q19[arm_cols]
        q[:, fingers["l"]] = float(q19[7])
        q[:, fingers["r"]] = float(q19[15])
        q[:, hl_ids] = q19[16:]
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)

    # the camera prims' own translate/orient ops (they ride on head_link2); moving them per env is how the DR camera
    # jitter works (common/randomization/scene_rand.py). Camera.set_world_poses misplaces it (stale parent transform).
    stage = omni.usd.get_context().get_stage()
    cam_path = cfg.scene.head_cam.prim_path
    ops = []
    for env_path in scene.env_prim_paths:
        prim = stage.GetPrimAtPath(cam_path.replace("{ENV_REGEX_NS}", env_path).replace("/World/envs/env_.*", env_path))
        assert prim.IsValid(), cam_path
        ops.append((prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")))
    t0, q0 = ops[0][0].Get(), ops[0][1].Get()

    def corrected(c):
        """c (6,): rotation vector (deg, about the camera's own axes), translation (m, head_link2 frame) ->
        (translate, orient) values of the camera prim."""
        c = [float(v) for v in c]
        rv = Gf.Vec3d(*c[:3])
        dq = Gf.Rotation(rv.GetNormalized(), rv.GetLength()).GetQuat() if rv.GetLength() > 1e-9 else Gf.Quatd(1.0)
        q = Gf.Quatd(q0.GetReal(), Gf.Vec3d(q0.GetImaginary())) * dq
        return (type(t0)(*(float(a + b) for a, b in zip(t0, c[3:]))),
                type(q0)(q.GetReal(), type(q0.GetImaginary())(*q.GetImaginary())))

    def place_cameras(cands):
        for (t_attr, q_attr), c in zip(ops, cands.tolist()):
            t, q = corrected(c)
            t_attr.Set(t)
            q_attr.Set(q)

    def score(cands):
        tot = torch.zeros(n, device=dev)
        for q19, real, _ in views:
            set_robot(q19)
            place_cameras(cands)
            m = step_render()
            inter = (m & real).flatten(1).sum(-1).float()
            union = (m | real).flatten(1).sum(-1).float()
            tot += inter / union.clamp(min=1)
        return tot / len(views)

    gen = torch.Generator().manual_seed(0)
    lo = torch.tensor([-4.0, -4.0, -4.0, -0.04, -0.04, -0.04])
    hi = -lo
    with torch.inference_mode():
        iou_before = score(torch.zeros(n, 6))[0].item()
        best, best_s = torch.zeros(6), iou_before
        mean, std = torch.zeros(6), torch.tensor([1.2, 1.2, 1.2, 0.015, 0.015, 0.015])
        for it in range(args_cli.iters):
            samples = torch.minimum(torch.maximum(mean + std * torch.randn(n - 1, 6, generator=gen), lo), hi)
            cands = torch.cat([best[None], samples])
            s = score(cands).cpu()
            if s.max().item() >= best_s:
                best_s, best = s.max().item(), cands[s.argmax()].clone()
            elite = cands[s.topk(4).indices]
            mean, std = elite.mean(0), (elite.std(0) + 1e-4).minimum(std)
            print(f"[HEAD] iter {it}: IoU {best_s:.4f} (before {iou_before:.4f}) rot "
                  f"{best[:3].numpy().round(2).tolist()} deg, trans {(best[3:] * 1000).numpy().round(1).tolist()} mm", flush=True)
        # export: the camera mount in the head_link2 frame (opengl rotation), as SimParams.head_calib reads it
        t, q = corrected(best)
        out = {"offset_pos": [round(float(v), 6) for v in t],
               "offset_rot": [round(float(q.GetReal()), 7)] + [round(float(v), 7) for v in q.GetImaginary()],
               "rotvec_deg": best[:3].numpy().round(3).tolist(), "translation_mm": (best[3:] * 1000).numpy().round(2).tolist(),
               "iou_before": round(iou_before, 4), "iou_after": round(best_s, 4), "frames": len(views),
               "lens": "real ZED camera_info"}
        json.dump(out, open(os.path.join(args_cli.out, "head_calib.json"), "w"), indent=1)
        # overlay: a few frames, before (zero correction) and after
        rows = []
        for q19, real, f in views[::max(1, len(views) // 4)][:4]:
            cells = []
            for c in (torch.zeros(6), best):
                set_robot(q19)
                place_cameras(c[None].expand(n, -1))
                m = step_render()[0].cpu().numpy()
                im = f.copy()
                im[outline(real.cpu().numpy())] = (0, 255, 255)
                im[outline(m)] = (255, 0, 255)
                cells.append(im)
            rows.append(np.concatenate(cells, axis=1))
        cv2.imwrite(os.path.join(args_cli.out, "overlay.jpg"), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"[HEAD] {json.dumps(out)}", flush=True)
        print("[HEAD] done", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
