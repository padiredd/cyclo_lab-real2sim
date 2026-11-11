"""Collect object-in-tray demonstrations (the blue cup, or --object can) with the scripted planner (left arm, block grasp).

Each batch: robot at the yaml start, the object at the old block spot (+- jitter, any yaw), the tray to the right of it
(+- jitter, +- 5 deg yaw, fully inside the head camera view); place_planner.CanPlacePlanner grasps, lifts, carries,
lowers, releases, retreats and returns home. Every tick is recorded at 15 Hz in the real datasets' layout
(observation.state 22, action 16, wrist cameras 424x240, head camera 672x376), plus object/tray poses in obs.npz.
Success: the planner finished, the object stands upright on the tray floor inside its walls (SuccessConfig). Only
successes are kept unless
--keep_failed. Output: data_local/sim_demos/<name>/episode_XXXX/ + index.json (same layout as the pick-cube sets, so
../to_lerobot.py and ../make_preview.sh work on it).

Usage (inside the container, from the repo root):
    real2sim/run.sh --gpu 5 real2sim/tasks/can_tray/collect_can_tray.py --name can_tray_preview --episodes 8 --num_envs 8 --keep_failed
"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repo root, so `import real2sim...` works
import argparse
import dataclasses
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True)
parser.add_argument("--episodes", type=int, default=100, help="Successful episodes to collect.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--keep_failed", action="store_true")
parser.add_argument("--max_batches", type=int, default=0)
parser.add_argument("--max_ticks", type=int, default=450)
parser.add_argument("--out_root", default="data_local/sim_demos")
parser.add_argument("--tilt", type=float, nargs=2, help="Override the grasp tilt range (deg).")
parser.add_argument("--azimuth", type=float, nargs=2, help="Override the grasp approach azimuth range (deg).")
parser.add_argument("--no_straighten", action="store_true",
                    help="Keep the grasp orientation to the end (the rock in the grip is still measured).")
parser.add_argument("--object", choices=("cup", "can", "bottle"), default="cup")
parser.add_argument("--pad_tip_height", type=float, help="Override (m above the object's bottom).")
parser.add_argument("--release_height", type=float, help="Override (m, object bottom above the table).")
parser.add_argument("--gripper_open", type=float, help="Override the open command (0 = widest, 105 mm pad gap).")
parser.add_argument("--pos_tol", type=float, help="Override the motion-phase convergence tolerance (m).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True
simulation_app = AppLauncher(args).app

import torch

import isaaclab.utils.math as mu

from real2sim.common.arm_ik import ArmIK
from real2sim.assets.objects.object_specs import BOTTLE, CAN, CUP
from real2sim.tasks.can_tray.can_tray_config import CanTrayConfig
from real2sim.tasks.can_tray.place_planner import DONE, LIFT, PHASES, CanPlacePlanner
from real2sim.common.recorder import EpisodeRecorder
from real2sim.common.object_scene import ObjectTrayScene

CAMERAS = {"cam_left_wrist": "cam_left_wrist.mp4", "cam_right_wrist": "cam_right_wrist.mp4",
           "cam_left_head": "cam_left_head.mp4"}
WRIST_KEYS = {"observation.images.rgb.cam_left_wrist": "cam_left_wrist", "observation.images.rgb.cam_right_wrist": "cam_right_wrist"}
ARRAYS = ("state", "action", "obj_pose", "tray_pose", "tcp_pose", "tcp_target", "phase")


def uniform(n, lo, hi, gen, device):
    return lo + (hi - lo) * torch.rand(n, device=device, generator=gen)


def sample(n, cfg, gen, device):
    """(obj_xy_yaw, tray_xy_yaw, drop_xy) in the env frame."""
    p = cfg.placement
    obj = torch.stack([p.obj_centre[0] + uniform(n, -p.obj_jitter, p.obj_jitter, gen, device),
                       p.obj_centre[1] + uniform(n, -p.obj_jitter, p.obj_jitter, gen, device),
                       uniform(n, 0.0, 360.0, gen, device)], -1)
    tray = torch.stack([p.tray_centre[0] + uniform(n, -p.tray_jitter, p.tray_jitter, gen, device),
                        p.tray_centre[1] + uniform(n, -p.tray_jitter, p.tray_jitter, gen, device),
                        uniform(n, -p.tray_yaw_deg, p.tray_yaw_deg, gen, device)], -1)
    drop = torch.stack([tray[:, 0] + p.drop_offset[0] + uniform(n, -p.drop_jitter, p.drop_jitter, gen, device),
                        tray[:, 1] + p.drop_offset[1] + uniform(n, -p.drop_jitter, p.drop_jitter, gen, device)], -1)
    return obj, tray, drop


def outcome(scene, cfg):
    """Per env: object centre in the tray frame (N, 2), its tilt (deg), its bottom height above the table (m)."""
    obj_p, obj_q = scene.obj.data.root_pos_w, scene.obj.data.root_quat_w
    tray_p, tray_q = scene.tray.data.root_pos_w, scene.tray.data.root_quat_w
    up = mu.quat_apply(obj_q, torch.tensor([[0.0, 0.0, 1.0]], device=obj_p.device).expand(len(obj_p), 3))
    tilt = torch.rad2deg(torch.acos(up[:, 2].clamp(-1, 1)))
    centre = obj_p + up * cfg.obj.height / 2
    local = mu.quat_apply(mu.quat_inv(tray_q), centre - tray_p)
    bottom = obj_p[:, 2] - scene.origins[:, 2] - scene.table_top_z
    return local[:, :2], tilt, bottom


def main():
    cfg = CanTrayConfig(obj=dataclasses.replace({"cup": CUP, "can": CAN, "bottle": BOTTLE}[args.object]))
    for k in ("pad_tip_height", "release_height", "gripper_open"):
        if getattr(args, k) is not None:
            setattr(cfg.obj, k, getattr(args, k))
    if args.pos_tol is not None:
        cfg.grasp.pos_tol = args.pos_tol
    if args.tilt:
        cfg.grasp.tilt_deg = tuple(args.tilt)
    if args.azimuth:
        cfg.grasp.azimuth_deg = tuple(args.azimuth)
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda:0"
    scene = ObjectTrayScene(args.num_envs, device, cfg.scene, obj_kind=cfg.obj.kind)
    n, side = scene.num_envs, cfg.arm
    ik = ArmIK(scene.robot, side, device, locked_joints=cfg.ik.locked_joints, max_joint_step=cfg.ik.max_joint_step,
               damping=cfg.ik.damping, posture_gain=cfg.ik.posture_gain)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    planner = CanPlacePlanner(ik, cfg.grasp, cfg.obj, cfg.scene.fps, device, gen)
    rec = EpisodeRecorder(n, CAMERAS, cfg.scene.fps, arrays=ARRAYS)
    index = {"config": dataclasses.asdict(cfg), "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
             "episodes": []}
    n_ok = n_fail = ep_id = n_batches = 0
    t0 = time.time()
    print(f"[COLLECT] {n} envs, object {cfg.obj.kind}, arm {side}, fingertip gap {ik.tip_gap:.3f} m", flush=True)
    while n_ok < args.episodes and (not args.max_batches or n_batches < args.max_batches):
        n_batches += 1
        obj_xy_yaw, tray_xy_yaw, drop_xy = sample(n, cfg, gen, device)
        with torch.no_grad():
            (obj_pos, _), _ = scene.reset(obj_xy_yaw, tray_xy_yaw, gen)
            if n_batches == 1:   # the renderer's ghosts of the objects at their spawn poses fade slowest after startup
                for _ in range(3 * cfg.scene.settle_ticks):
                    scene.step()
                obj_pos = scene.obj.data.root_pos_w.clone()
            drop_w = drop_xy + scene.origins[:, :2]
            table_w = scene.table_top_z + scene.origins[:, 2]
            planner.plan(obj_pos, drop_w)
            rec.clear()
            active = torch.ones(n, dtype=torch.bool, device=device)
            for _ in range(args.max_ticks):
                pos, quat, grip = planner.targets()
                scene.set_arm_targets(side, ik.step(pos, quat))
                scene.set_gripper_targets(side, grip)
                tcp_pos, tcp_quat = ik.tcp_pose_w()
                ids = active.nonzero().squeeze(-1).tolist()
                arrays = {"state": scene.state22(), "action": scene.action16(), "obj_pose": scene.pose_env(scene.obj),
                          "tray_pose": scene.pose_env(scene.tray), "tcp_pose": torch.cat([tcp_pos - scene.origins, tcp_quat], -1),
                          "tcp_target": torch.cat([pos - scene.origins, quat], -1), "phase": planner.phase}
                arrays = {k: v[ids].cpu().numpy() for k, v in arrays.items()}
                images = {WRIST_KEYS[k]: v[ids].cpu().numpy() for k, v in scene.wrist_images().items()}
                images["cam_left_head"] = scene.head_image()[ids].cpu().numpy()
                rec.add(ids, arrays, images)
                scene.step()
                planner.advance()
                lifting = (planner.phase == LIFT) & (planner.t == 0)       # just let go of the table: plan the place
                if lifting.any():
                    planner.straighten(lifting, scene.obj.data.root_pos_w, scene.obj.data.root_quat_w, drop_w, table_w,
                                       apply=not args.no_straighten)
                active &= planner.phase < DONE
                if not active.any():
                    break
            local, tilt, bottom = outcome(scene, cfg)
            s = cfg.success
            inside = (local.abs() < s.inside_margin(cfg.obj)).all(-1)
            success = (planner.phase == DONE) & inside & (tilt < s.max_tilt_deg) & (bottom < s.max_bottom_z)
        for i in range(n):
            ok = bool(success[i])
            n_ok += ok; n_fail += not ok
            if (ok and n_ok > args.episodes) or (not ok and not args.keep_failed):
                continue
            meta = {"episode": ep_id, "success": ok, "arm": side, "object": cfg.obj.kind, "obj_init_xy_yaw": obj_xy_yaw[i].tolist(),
                    "tray_xy_yaw": tray_xy_yaw[i].tolist(), "drop_xy": drop_xy[i].tolist(),
                    "grasp_tilt_deg": float(planner.tilt_deg[i]), "grasp_azimuth_deg": float(planner.azimuth_deg[i]),
                    "obj_tilt_in_grip_deg": float(planner.grip_tilt_deg[i]), "obj_in_tray_xy": local[i].tolist(),
                    "obj_tilt_deg": float(tilt[i]), "obj_bottom_z": float(bottom[i]),
                    "final_phase": PHASES[int(planner.phase[i])], "table_top_z": scene.table_top_z}
            rec.save(i, os.path.join(out_dir, f"episode_{ep_id:04d}"), meta)
            index["episodes"].append({**meta, "length": rec.length(i)})
            ep_id += 1
        with open(os.path.join(out_dir, "index.json"), "w") as f:
            json.dump(index, f, indent=1)
        print(f"[COLLECT] batch {n_batches}: {n_ok} ok / {n_fail} failed so far, {ep_id} saved, {time.time() - t0:.0f} s"
              + "".join(f"\n[COLLECT]   env {i}: {'ok  ' if success[i] else 'FAIL'} phase {PHASES[int(planner.phase[i])]:8s}"
                        f" in tray ({local[i, 0]:+.3f}, {local[i, 1]:+.3f}) tilt {tilt[i]:5.1f} bottom {bottom[i]:+.3f}"
                        f" grasp tilt {planner.tilt_deg[i]:.0f} az {planner.azimuth_deg[i]:.0f}, leaned {planner.grip_tilt_deg[i]:4.1f} in the grip"
                        for i in range(n)), flush=True)
    print(f"[COLLECT] done: {ep_id} episodes in {out_dir} ({n_ok} successes, {n_fail} failures)", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
