"""Measure the REAL rod's pose while it is being lifted, from the real camera frames: the object trajectory the sim's
must match ("the way the object is picked has to be the same").

For --frames moments between the first gripper close and the end of an episode, the sim robot is set to the real
measured joints of that moment and the rod's full pose (x, y, z, yaw, tilt) is found so its silhouette matches the
real blue pixels in all three (calibrated) cameras: cross-entropy search, one candidate per env, started from the sim
replay's rod pose at that moment (--sim_run) so the search starts close. tilt = rotation about world x (the rod lies
along world y); reported as "right end up" degrees, the same sign as compare.py / the sim replays.

Usage (container, repo root):
    real2sim/run.sh --gpu 5 --name rod_track real2sim/replay_test/fit_rod_track.py --episodes data_local/replay_test/rod_pick \
        --params data_local/replay_test/params/table29_head.json --sim_run data_local/replay_test/rod_pick_runs/aligned_v1 \
        --ep 0 1 5 --out data_local/replay_test/rod_track
Writes <out>/track.json {episode: [{t, x, y, z, yaw_deg, tilt_right_up_deg, iou, sim: {...same for the sim replay}}]}
and <out>/ep<i>_track.jpg (rows = moments; real frames with the real rod outline yellow, fitted rod magenta).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", required=True)
parser.add_argument("--ep", type=int, nargs="+", required=True)
parser.add_argument("--sim_run", required=True, help="Replay run dir whose drive pass gives the start of each search.")
parser.add_argument("--out", required=True)
parser.add_argument("--params", default=None)
parser.add_argument("--radius", type=float, default=0.0375)
parser.add_argument("--num_envs", type=int, default=12)
parser.add_argument("--frames", type=int, default=4)
parser.add_argument("--iters", type=int, default=14)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import math
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz, quat_inv, quat_mul

from fit_common import CAMS, PoseRig, frame_at, outline, real_rod_mask
from sim_scene import load_params


def axis_tilt_yaw(quat, rot0):
    """(right-end-up tilt deg, yaw deg) of a rod orientation, measured like compare.py: the rod's long axis = its
    local z; tilt = elevation of the axis' -y-pointing direction, yaw = its heading change from the start pose."""
    w, x, y, z = quat
    a = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    a = a if a[1] < 0 else -a
    tilt = math.degrees(math.asin(np.clip(a[2], -1, 1)))
    yaw = math.degrees(math.atan2(-a[0], -a[1]))
    return tilt, yaw


def main():
    p = load_params(args_cli.params)
    os.makedirs(args_cli.out, exist_ok=True)
    rig = PoseRig(p, args_cli.device, args_cli.num_envs, [args_cli.radius])
    rot0 = torch.tensor(rig.rot0, device=rig.device)
    n, dev = rig.n, rig.device
    gen = torch.Generator().manual_seed(0)

    def place(cands):
        """cands (n, 5): x, y, z (env frame), yaw_deg (about world z), roll_deg (about world x) -> rod 0."""
        pose = torch.zeros(n, 7, device=dev)
        pose[:, :3] = cands[:, :3] + rig.origins
        rx = quat_from_euler_xyz(torch.deg2rad(cands[:, 4]), torch.zeros(n, device=dev), torch.zeros(n, device=dev))
        rz = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.deg2rad(cands[:, 3]))
        pose[:, 3:] = quat_mul(rz, quat_mul(rx, rot0.expand(n, -1)))
        rig.rods[0].write_root_pose_to_sim(pose)

    def score(cands, q19, real):
        rig.set_robot(q19)
        place(cands)
        sim = rig.render()
        ious = []
        for c in CAMS:
            m = sim[c][0]
            inter = (m & real[c]).flatten(1).sum(-1).float()
            union = (m | real[c]).flatten(1).sum(-1).float()
            ious.append(torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)))
        ious = torch.stack(ious, 1)
        return ious.mean(1), ious

    def to_cands(rod_pose):
        """Sim rod pose (x, y, z, qw, qx, qy, qz) -> (x, y, z, yaw, roll) with rot = Rz(yaw) Rx(roll) rot0."""
        q = torch.tensor(rod_pose[3:], dtype=torch.float32, device=dev)
        # relative rotation to rot0, then its xyz Euler angles (pitch should be ~0 for a rod lying along y)
        rel = quat_mul(q[None], quat_inv(rot0[None]))
        r, _, yw = euler_xyz_from_quat(rel)
        return torch.tensor([*rod_pose[:3], math.degrees(float(yw)), math.degrees(float(r))])

    out = {}
    with torch.inference_mode():
        for ep in args_cli.ep:
            d = np.load(os.path.join(args_cli.episodes, f"ep{ep}", "episode.npz"))
            meta = json.loads(str(d["meta"]))
            drive = np.load(os.path.join(args_cli.sim_run, f"ep{ep}", "sim_drive.npz"))
            g = d["cmd_q"][:, 7]
            closing = g > np.minimum.accumulate(g) + p.close_rise
            t_close = float(d["cmd_t"][np.argmax(closing)])
            times = np.linspace(t_close + 0.8, d["js_t"][-1] - 0.2, args_cli.frames)
            track, rows = [], []
            for t in times:
                q19 = np.array([np.interp(t, d["js_t"], d["js_q"][:, k]) for k in range(19)])
                real, imgs = {}, {}
                for c in CAMS:
                    f = frame_at(meta["videos"][c], int(np.argmin(np.abs(d[f"{c}_t"] - t))))
                    imgs[c] = f
                    real[c] = torch.from_numpy(real_rod_mask(f))[None].to(dev)
                sim_pose = drive["rod"][int(np.argmin(np.abs(drive["t"] - t)))]
                best = to_cands(sim_pose)
                s0, _ = score(best[None].expand(n, -1).to(dev), q19, real)
                best_s = s0[0].item()
                mean, std = best.clone(), torch.tensor([0.02, 0.03, 0.03, 4.0, 6.0])
                for _ in range(args_cli.iters):
                    cands = torch.cat([best[None], mean + std * torch.randn(n - 1, 5, generator=gen)])
                    s, _ = score(cands.to(dev), q19, real)
                    s = s.cpu()
                    if s.max().item() >= best_s:
                        best_s, best = s.max().item(), cands[s.argmax()].clone()
                    elite = cands[s.topk(4).indices]
                    mean, std = elite.mean(0), (elite.std(0) + torch.tensor([0.001, 0.001, 0.001, 0.2, 0.2])).minimum(std)
                # report both in the same terms (right-end-up tilt from the rod's axis)
                place(best[None].expand(n, -1).to(dev))
                q_fit = rig.rods[0].data.root_quat_w[0].tolist()
                sim_out = rig.render()
                tilt, yaw = axis_tilt_yaw(q_fit, rig.rot0)
                stilt, syaw = axis_tilt_yaw(sim_pose[3:], rig.rot0)
                x, y, z = best[:3].tolist()
                track.append({"t": round(float(t), 2), "x": round(x, 4), "y": round(y, 4), "z": round(z, 4),
                              "yaw_deg": round(yaw, 2), "tilt_right_up_deg": round(tilt, 2), "iou": round(best_s, 3),
                              "sim": {"x": round(float(sim_pose[0]), 4), "y": round(float(sim_pose[1]), 4),
                                      "z": round(float(sim_pose[2]), 4), "yaw_deg": round(syaw, 2),
                                      "tilt_right_up_deg": round(stilt, 2), "iou_at_sim_pose": round(s0[0].item(), 3)}})
                print(f"[TRACK] ep {ep} t={t:.2f}: real rod z {z:.3f} tilt {tilt:+.1f} deg (IoU {best_s:.2f}) | "
                      f"sim rod z {sim_pose[2]:.3f} tilt {stilt:+.1f} deg (IoU of the sim pose {s0[0].item():.2f})", flush=True)
                cells = []
                for c in CAMS:
                    im = imgs[c].copy()
                    im[outline(real[c][0].cpu().numpy())] = (0, 255, 255)
                    im[outline(sim_out[c][0][0].cpu().numpy())] = (255, 0, 255)
                    cells.append(cv2.resize(im, (758, 424)) if c == "cam_left_head" else im)
                rows.append(np.concatenate(cells, axis=1))
            out[str(ep)] = track
            cv2.imwrite(os.path.join(args_cli.out, f"ep{ep}_track.jpg"), np.concatenate(rows, axis=0),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            json.dump(out, open(os.path.join(args_cli.out, "track.json"), "w"), indent=1)
    print("[TRACK] done", flush=True)
    rig.env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
